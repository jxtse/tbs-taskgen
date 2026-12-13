"""Pipeline orchestrator: resumable stepping over item state machines, budget stops, daily report.

    P = Pipeline(cfg, clients={"teacher": FakeClient(...)})   # or real clients from cfg
    P.ingest(candidates)          # S1: one item dir per paper (dedup by item id)
    P.run(max_steps=...)          # advance every active item until it is terminal / waiting / paused
A BudgetStop during a stage pauses the item (status "paused", reason budget:<why>) and stops the run for
that model (other items needing the same model are not attempted in this run).  `resume` reactivates
paused items (e.g. next day / after raising a budget / after resetting a breaker).
ModelError from a stage counts as a stage failure: up to 2 tries per stage per run, then the item is parked.
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

from . import blocklist, intake, official, prereview_flow, retry, screen_jev, stages_a as A, stages_b as B, taskimage
from . import stages as registry
from .budget import EXCLUDE_UNSTARTED_JOBS, BudgetStop, Ledger, harden_scope, today, variant_scope
from .calib import migrate_manual_commands, pending_launcher
from .config import resolve_role
from .models import ModelError, get_client
from .state import STAGES, Store, read_json, write_json

HANDLERS = {"S1": A.s1, "S2a": A.s2a, "S3b": A.s3b, "S3c": A.s3c, "S4c": A.s4c, "S5G": A.s5g, "S2": A.s2, "S3": A.s3, "S4": A.s4, "S5": A.s5, "S6I": A.s6i, "S6A": A.s6a, "S6A_run": A.s6a_run, "S6M": A.s6m,
            "S6B": A.s6b, "S6C": B.s6c, "S7": B.s7, "S8": B.s8, "PKG": B.pkg, "S9": B.s9, "S9R": B.s9r, "S10": B.s10}
DEFAULT_RESUME_REASONS = ("budget:", "model:", "parked:probe_unreviewed", "s5g_no_model_retry_limit", *B.FORMAL_REVIEW_REASONS)
AGENT_STAGES = ("S4c", "S5G")     # code-grounded Harbor agent jobs: the item waits while its job runs
MODEL_STAGES = {"S5": "spec", "S6A": "gen", "S6M": "gen", "S6C": "tests", "S8": "repair"}
# sub-stages that are not in state.STAGES (for `run --until`): S6A_run is part of S6A; S6M (a model call) comes
# after S6B, so `--until S6B` does not start it
_SUBSTAGE = {"S6A_run": ("S6A", 0.0), "S6M": ("S6B", 0.5)}
_STOP = {"a", "an", "the", "of", "for", "and", "in", "on", "with", "by", "to", "from", "using", "via", "based",
         "new", "novel", "fast", "efficient", "method", "methods", "approach", "algorithm", "data", "analysis"}


STAGE_GROUPS = {
    "intake": {"S1", "S2a", "S2", "S3", "S4"},
    "code": {"S3b", "S3c"},
    "agent": set(AGENT_STAGES),
    "build": {"S6I"},
    "sandbox": {"S5", "S6A", "S6M", "S6A_run", "S6B", "S6C", "S7", "S8", "PKG"},
    "calib": {"S9", "S9R", "S10"},
    "harden": {"harden"},
}


def parse_stages(value: str) -> set[str]:
    """A `--stages` list: worker group names, internal ids, and (since the stage registry) module and phase
    names.

    A worker group name always wins, because the production drivers pass the same words with the group meaning:
    `--stages intake,code` is the supply + code worker (S1..S4 and S3b/S3c), not modules 01-04.  Module and phase
    names are looked up only when the word is not a group name, so `--stages screen` is `S2a,S2` and
    `--stages verify` is S6A_run..S8.  Legacy ids (module 07's S5 and S6A) are included: a worker given
    `--stages author` also picks up items an earlier run left at S5 or S6A.
    """
    selected = set()
    for name in map(str.strip, value.split(",")):
        if name in STAGE_GROUPS:
            selected.update(STAGE_GROUPS[name])
        elif name in HANDLERS:
            selected.add(name)
        elif _known(name):
            selected.update(registry.ids_of(name))
        else:
            raise ValueError(f"unknown worker stage, group or module: {name!r}")
    return selected


def _known(name: str) -> bool:
    try:
        registry.ids_of(name)
    except ValueError:
        return False
    return True


def until_stage(value: str) -> str:
    """`run --until`: an internal id or a module/phase name, mapped to the last internal id it covers."""
    if value in STAGES:
        return value
    if not _known(value):
        raise ValueError(f"unknown stage or module: {value!r}")
    return registry.until_id(value)


def stage_name_ids(value: str) -> list[str]:
    """A `resume --stage` list: internal ids and module/phase names expanded to their ids."""
    out: list[str] = []
    for name in map(str.strip, value.split(",")):
        if not name:
            continue
        if not _known(name):
            raise ValueError(f"unknown stage or module: {name!r}")
        out.extend(sorted(registry.ids_of(name), key=registry.order_key))
    if not out:
        raise ValueError("empty stage filter")
    return out


def _stage_pos(stage: str) -> float:
    s, off = _SUBSTAGE.get(stage, (stage, 0.0))
    return STAGES.index(s) + off if s in STAGES else float(len(STAGES))


def _title_words(title: str) -> frozenset:
    import re
    return frozenset(w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) > 2 and w not in _STOP)


def _read_json_safe(path: Path):
    try:
        return read_json(path, None)
    except (OSError, UnicodeDecodeError, ValueError, TypeError, RecursionError):
        return None


def _to_finite_float(v) -> float | None:
    import math

    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except (OverflowError, ValueError, TypeError):
        return None
    return fv if math.isfinite(fv) else None


def _load_easy_priors(cfg: dict) -> tuple[float | None, dict[str, float], dict[str, float], dict[str, str]]:
    """Optional schedule.easy_priors_path: returns (base_easy, by_target, by_group, target_group).
    Missing, unreadable or malformed files return (None, {}, {}, {}) so scheduling falls back to score order."""
    sc = cfg.get("schedule") or {}
    path_s = sc.get("easy_priors_path")
    if not isinstance(path_s, str) or not path_s:
        return None, {}, {}, {}
    try:
        p = Path(path_s)
        if not p.is_absolute() and isinstance(cfg.get("config_path"), str) and cfg.get("config_path"):
            p = Path(cfg["config_path"]).parent / p
    except (OSError, TypeError, ValueError):
        return None, {}, {}, {}
    raw = _read_json_safe(p)
    if not isinstance(raw, dict):
        return None, {}, {}, {}
    base_f = _to_finite_float(raw.get("base_easy"))
    if base_f is None:
        base_f = 0.5
    by_target: dict[str, float] = {}
    by_group: dict[str, float] = {}

    def _val(v):
        fv = _to_finite_float(v)
        if fv is not None:
            return fv
        if isinstance(v, dict):
            return _to_finite_float(v.get("easy_shrunk"))
        return None

    raw_by_target = raw.get("by_target")
    if isinstance(raw_by_target, dict):
        for k, v in raw_by_target.items():
            fv = _val(v)
            if fv is not None:
                by_target[str(k)] = fv
    raw_by_group = raw.get("by_group")
    if isinstance(raw_by_group, dict):
        for k, v in raw_by_group.items():
            fv = _val(v)
            if fv is not None:
                by_group[str(k)] = fv
    if not by_target and not by_group and raw_by_target is None and raw_by_group is None:
        for k, v in raw.items():
            if k in ("base_easy", "shrink_k"):
                continue
            fv = _val(v)
            if fv is not None:
                by_target[str(k)] = fv
    target_group: dict[str, str] = {}
    inv_s = (cfg.get("diversity") or {}).get("o70_inventory")
    if isinstance(inv_s, str) and inv_s and by_group:
        try:
            ip = Path(inv_s)
            if not ip.is_absolute() and isinstance(cfg.get("config_path"), str) and cfg.get("config_path"):
                ip = Path(cfg["config_path"]).parent / ip
        except (OSError, TypeError, ValueError):
            ip = None
        inv = _read_json_safe(ip) if ip is not None else None
        if isinstance(inv, dict) and isinstance(inv.get("target_group"), dict):
            target_group = {str(k): str(v) for k, v in inv["target_group"].items()}
    return base_f, by_target, by_group, target_group


class Pipeline:
    def __init__(self, cfg: dict, clients: dict | None = None, fetcher=None, *, init_deadline=None):
        root = cfg["run"]["root"]
        if not root:
            raise ValueError("cfg.run.root is required")
        self.cfg = cfg
        self.store = Store(root, pool_index=cfg["run"].get("pool_index", False))
        self.ledger = Ledger(Path(root) / "ledger.sqlite", cfg, init_deadline=init_deadline)
        migrate_manual_commands(self.store, cfg.get("config_path"), deadline=init_deadline)
        self._clients = dict(clients or {})
        self.fetcher = fetcher
        self._tbs = None
        self._jev = None
        self.jev_transport = None           # tests inject a fake HTTP transport here
        self.stopped_models: set[str] = set()
        self.live_caps = None               # livecaps.LiveCaps of a --loop worker: re-checked before every step

    # ------------------------------------------------------------------ helpers
    def client(self, role: str):
        if role in self._clients:
            return self._clients[role]
        alias = resolve_role(self.cfg, role)
        if alias in self._clients:
            return self._clients[alias]
        c = get_client(alias, self.cfg, self.ledger)
        if c is None:
            raise ModelError("config", f"role {role} has no model (alias {alias})")
        self._clients[role] = c
        return c

    def fulltext_fetcher(self, *, deadline=None):
        """The S3 Fetcher (one per pipeline: one ledger connection, one egress check).  A test-injected
        fulltext.Fetcher takes precedence."""
        from .fulltext import Fetcher
        if self.fetcher is None:
            self.fetcher = Fetcher(self.cfg, init_deadline=deadline)
        return self.fetcher

    def jev_client(self) -> screen_jev.JevClient:
        if self._jev is None:
            self._jev = screen_jev.JevClient(self.ledger, self.cfg, transport=self.jev_transport)
        return self._jev

    def prefetch_screen(self, only: list[str] | None = None) -> int:
        """roles.screen = jev: ask Jev about every active S2 item with an abstract, `screen.jev.concurrency`
        requests at a time; S2 then reads the cached answers.  Failures are left for S2's fallback."""
        if resolve_role(self.cfg, "screen") != "jev":
            return 0
        its = [i for i in self.store.items() if i.state["status"] == "active" and i.state["stage"] == "S2"
               and (not only or i.item_id in only)]
        rules = self.cfg["screen"].get("blocklist")
        if rules:                           # blocked papers are dropped by S2 without a screen call (a rule the
            lifted = blocklist.lifted_rules(blocklist.load_state(self.store))     # recheck lifted blocks nothing;
            its = [i for i in its                                                # trial papers are screened by S2)
                   if blocklist.match(read_json(i.p("S1_candidate.json")) or {}, rules, lifted) is None]
        if not its:
            return 0
        try:
            self.jev_client().key()
        except ModelError:
            return 0                        # no key: S2 falls back per item (and records why)
        return screen_jev.prefetch(self.jev_client(), its, self.cfg)

    def tbs_index(self):
        if self._tbs is None:
            root = self.cfg["probe"].get("tbs_tasks_root")
            self._tbs = intake.TBSIndex(Path(root)) if root and Path(root).exists() else None
        return self._tbs

    def item_cost(self, item_id: str) -> dict:
        with self.ledger._db() as db:
            r = db.execute("SELECT count(*), SUM(COALESCE(usd,0)), SUM(in_tok), SUM(out_tok) FROM calls "
                           f"WHERE item=? AND {EXCLUDE_UNSTARTED_JOBS}",
                           (item_id,)).fetchone()
        return dict(calls=r[0], usd=round(r[1] or 0, 4), in_tok=r[2] or 0, out_tok=r[3] or 0)

    # ------------------------------------------------------------------ intake
    def ingest(self, candidates: list[dict]) -> list[str]:
        ids = []
        existing = {}
        if any(c.get("doi") for c in candidates):
            for path in sorted((self.store.root / "items").glob("*/S1_candidate.json")):
                candidate = read_json(path, {})
                if candidate.get("doi"):
                    canonical = intake.item_id_for(candidate)
                    if canonical not in existing or path.parent.name == canonical:
                        existing[canonical] = path.parent.name
        for c in candidates:
            canonical = intake.item_id_for(c)
            iid = existing.get(canonical, canonical) if c.get("doi") else canonical
            it = self.store.item(iid)
            if not it.p("S1_candidate.json").exists() or not it.p("state.json").exists():
                with it.operator_lock():
                    if not it.p("S1_candidate.json").exists():
                        write_json(it.p("S1_candidate.json"), c)
                    if not it.p("state.json").exists():
                        it.load().save()
                        self.store.event("ingest", item=iid, doi=c.get("doi"))
            ids.append(iid)
        return ids

    # ------------------------------------------------------------------ run loop
    def step(self, it) -> str:
        expected = it.state
        with it.step_lock() as held:
            if not held or it.load().state != expected:
                return "skipped"
            if B.legacy_report_id(it):
                return self._step_with_budget(it)
            if B.paused_jobs(self, it) or (B._remote_parked(it) and B.job_stage(it) in ("S9", "S9R")):
                action = B.poll_calibration(self, it)
                return "ok" if action and action["action"] != "ingest_error" else "skipped"
            if it.state["status"] not in ("active", "waiting") and not B.harden_needs_step(it, self.cfg):
                return "skipped"
            if (it.state["status"] == "waiting" and B.job_stage(it) in ("S9", "S9R")
                    and not B.harden_needs_step(it, self.cfg)):
                action = B.poll_calibration(self, it)
                if action:
                    return "skipped" if action["action"] == "ingest_error" else "ok"
                if not B.rewake(self.cfg, it, self):
                    return "skipped"
            return self._step_with_budget(it)

    def _step_with_budget(self, it) -> str:
        # a hardening round's reservations are tagged with the round (budget.item_harden_usd_cap); evaluated at each
        # reservation from it.state, which handlers re-load under the item lock (another run / watch may have moved it)
        def hk():
            s = it.state
            if not s.get("harden_active") or s.get("harden_kind") == "variant":
                return 0
            return int(s.get("harden_round", 0) or 0)

        def vk():
            s = it.state
            if not s.get("harden_active") or s.get("harden_kind") != "variant":
                return 0
            return int(s.get("harden_round", 0) or 0)
        with harden_scope(hk), variant_scope(vk):
            return self._step(it)

    def _finish_failed_stage(self, it, stage, status, reason, **info):
        if stage in ("S4c", "S5G", "S9", "S9R"):
            previous_status = it.state["status"]
            with B.item_lock(it):
                it.load()
                if it.state["stage"] == stage and it.state["status"] == previous_status:
                    B.finish_job_stage(self, it, status, reason, **info)
        else:
            it.finish(status, reason, **info)

    def _migrate_probe_report(self, it):
        try:
            result = B.migrate_probe_report(self, it)
            if result == "skipped":
                return "skipped"
            return "ok" if result else None
        except Exception as exc:
            with B.item_lock(it):
                it.load()
                stage = it.state["stage"]
                self.store.event("stage_crash", item=it.item_id, stage=stage, err=f"{type(exc).__name__}: {exc}",
                                 tb=traceback.format_exc()[-1500:])
                if B.legacy_report_id(it):
                    it.finish("paused", f"probe migration: {exc}", paused_stage=stage)
            return "paused"

    def _restore_task_image(self, it, stage):
        if stage in ("S5G", "S6I") or not taskimage.is_task(it.state):
            return False
        if stage in ("S9", "S9R") and any(pending_launcher(run, self.ledger)
                                          for run in B._job_runs(self.cfg, it, stage)):
            # The submitted job owns its reservation and stage until reconciliation.
            return False
        if taskimage.needs_restore(self.cfg, it.dir, it.state):
            it.state["image_resume_stage"] = stage
            it.goto("S6I", "restore or reverify task image before " + stage)
            return True
        if stage not in ("S9", "S9R", "S10"):
            return False
        prov = read_json(official.provenance_path(it.p("pkg")), {})
        if (not prov.get("image_manifest") and prov.get("image_digest") == it.state["image_digest"]
                and prov.get("image_tag") == it.state["image_tag"]):
            # Pre-OCI calibration builds did not attest the dependency layers used by the teacher/student.
            if any(r.get("outcome") is None for role_dir in ("calib", "review")
                   for r in read_json(it.p(role_dir, "runs.json"), [])):
                raise taskimage.ImageUnavailable("pre-OCI package has outstanding jobs; reconcile before regate")
            # Pipeline.step already holds the outer step lock.
            with B.item_lock(it):
                B._regate(self, it, "migrate package to verified S6I base", recalibrate=True)
            return True
        if not taskimage.package_matches(it.dir):
            raise taskimage.ImageUnavailable("package Dockerfile differs from verified S6I recipe")
        return False

    def _step(self, it) -> str:
        migrated = self._migrate_probe_report(it)
        if migrated:
            return migrated
        st = it.state["stage"]
        replay_repair = st == "S8" and it.state.get("environment_repair_pending")
        role = None if replay_repair else MODEL_STAGES.get(st)
        alias = resolve_role(self.cfg, role) if role else None
        advisory = bool(it.state.get("prereview_pending")) and st in {"S7", "S8", "PKG"}
        stopped = False
        if role:
            name = getattr(self._clients.get(role) or self._clients.get(alias), "name", alias)
            stopped = name in self.stopped_models or alias in self.stopped_models
            if stopped and not advisory:
                return "skipped"
        self.store.event("stage_start", item=it.item_id, stage=st)
        t0 = time.time()
        try:
            if advisory and prereview_flow.resume_edit(it, self.ledger):
                return "ok"
            if stopped:
                prereview_flow.reject(it, "S8 repair model unavailable")
            elif B.harden_needs_step(it, self.cfg):
                B.harden_step(self, it)         # finish an interrupted hardening start / revert first
            elif replay_repair or not self._restore_task_image(it, st):
                if advisory:
                    try:
                        HANDLERS[st](self, it)
                    except Exception as exc:
                        prereview_flow.reject(it, f"{st}: {type(exc).__name__}")
                else:
                    HANDLERS[st](self, it)
                if B.harden_needs_step(it, self.cfg):
                    B.harden_step(self, it)     # a hardened version that failed to build: back to the old one
        except taskimage.ImageUnavailable as e:
            it.finish("paused", f"task image unavailable: {e}", paused_stage=st)
            return "paused"
        except BudgetStop as e:
            if e.reason == "item_review_usd" or (st != "S6I" and not e.cancelled_unstarted and e.reason in
                                                ("item_usd", "item_harden_usd", "item_variant_usd")):
                # this paper's authoring allowance (budget.item_usd_cap, item_harden_usd_cap in a hardening round,
                # item_variant_usd_cap in an S9b variant round) is used up: final for the paper / the round, and
                # the model stays available for the others
                self._finish_failed_stage(it, st, "dropped", e.reason + "_cap", detail=e.detail)
                if B.harden_needs_step(it, self.cfg):
                    B.harden_step(self, it)     # a hardened version: back to the previous one
                self.store.event("budget_stop", item=it.item_id, stage=st, reason=e.reason, detail=e.detail)
                return "ok"
            it.finish("paused", f"budget:{e.reason}", detail=e.detail, paused_stage=st, **e.reservation)
            self.stopped_models.add(alias if role else st)
            self.store.event("budget_stop", item=it.item_id, stage=st, reason=e.reason, detail=e.detail)
            return "paused"
        except ModelError as e:
            n = it.bump(f"err:{st}")
            self.store.event("stage_error", item=it.item_id, stage=st, cls=e.cls, err=str(e)[:300])
            if e.cls in ("quota", "auth", "model_mismatch", "config"):
                it.finish("paused", f"model:{e.cls}", paused_stage=st)
                self.stopped_models.add(alias if role else st)
                return "paused"
            if n >= 2:
                self._finish_failed_stage(it, st, "parked", f"model_error:{st}:{e.cls}")
            return "error"
        except Exception as e:  # noqa: BLE001  (bug or unexpected data: park the item, keep the run going)
            self.store.event("stage_crash", item=it.item_id, stage=st, err=f"{type(e).__name__}: {e}",
                             tb=traceback.format_exc()[-1500:])
            n = it.bump(f"crash:{st}")
            if n >= 2:
                self._finish_failed_stage(it, st, "parked", f"crash:{st}:{type(e).__name__}")
            return "crash"
        self.store.event("stage_end", item=it.item_id, stage=st, to=it.state["stage"], status=it.state["status"],
                         sec=round(time.time() - t0, 2))
        return "ok"

    def order(self, items: list) -> list:
        """Items in stepping order (schedule.order): with a daily model-call cap only the first papers in this order
        reach S5 on a given day.  round_robin: targets take turns (target with the best paper first), within a
        target the S4 Jev feasibility score first when there is one (roles.probe=jev), else the S2 score;
        near-duplicate titles (schedule.similar_title_jaccard) move to the end."""
        sc = self.cfg.get("schedule") or {}
        mode = sc.get("order", "round_robin")
        if mode == "id":
            return list(items)
        info = {}
        for it in items:
            c = read_json(it.p("S1_candidate.json"), {}) or {}
            s4 = (read_json(it.p("S4_probe.json"), {}) or {}).get("jev", {}).get("score")
            s = (read_json(it.p("S2_screen.json"), {}) or {}).get("score")
            # (has an S4 score, S4 score, S2 score): S4 and S2 scores are on different scales, so a paper with an
            # S4 Jev score ranks above every paper that only has an S2 score; ties / no S4 fall back to S2
            s2 = float(s) if isinstance(s, (int, float)) else float("-inf")
            key = (1.0, float(s4), s2) if isinstance(s4, (int, float)) else (0.0, float("-inf"), s2)
            info[it.item_id] = (c.get("_target") or "", key, c.get("title") or "")
        base_easy, by_target, by_group, target_group = _load_easy_priors(self.cfg)

        def _target_easy(target: str) -> float:
            if base_easy is None:
                return 0.0
            if target in by_target:
                return by_target[target]
            grp = target_group.get(target)
            if grp and grp in by_group:
                return by_group[grp]
            return base_easy

        by_score = sorted(
            items,
            key=lambda i: (round(_target_easy(info[i.item_id][0]), 6), tuple(-x for x in info[i.item_id][1]), i.item_id),
        )
        if mode == "score":
            return by_score
        groups: dict[str, list] = {}
        for it in by_score:
            groups.setdefault(info[it.item_id][0], []).append(it)
        jac = float(sc.get("similar_title_jaccard", 0.5) or 0)
        for t, g in groups.items():
            if jac > 0:
                placed, later, words = [], [], []
                for it in g:
                    w = _title_words(info[it.item_id][2])
                    if w and any(len(w & p) / len(w | p) >= jac for p in words):
                        later.append(it)
                    else:
                        placed.append(it)
                        words.append(w)
                groups[t] = placed + later
        out, k = [], 0
        rows = sorted(
            groups.values(),
            key=lambda g: (
                round(_target_easy(info[g[0].item_id][0]), 6),
                tuple(-x for x in info[g[0].item_id][1]),
                info[g[0].item_id][0],
            ),
        )
        while any(k < len(g) for g in rows):
            out += [g[k] for g in rows if k < len(g)]
            k += 1
        return out

    def run(self, max_steps: int = 10000, only: list[str] | None = None, until: str | None = None,
            stages: set[str] | None = None, stopping=None, poll_calib=False, *, summary: bool = True) -> dict:
        """until: last stage to run (e.g. "S4"); items that reach a later stage are left active there, untouched."""
        if until is not None and until not in registry.ORDER:
            raise ValueError(f"unknown stage {until!r}")
        poll_calib = poll_calib or stages is not None
        last = _stage_pos(until) if until else None

        def in_scope(it):
            stage = it.state["stage"]
            return ((not only or it.item_id in only) and (last is None or _stage_pos(stage) <= last)
                    and (stages is None or stage in stages or ("harden" in stages and B._in_hardening(it))))

        retry.sweep(self, only=only, stages=stages, selected=in_scope, until=until)
        steps = 0
        progress = True
        made_progress = False
        screen_worker = (stages is None or "S2" in stages) and (last is None or last >= _stage_pos("S2"))
        if screen_worker:    # the S2 Jev prefetch is S2 work
            if self.cfg["screen"].get("blocklist"):
                # trial papers the fetch queue delivered since S3 parked them count as successes now; then this
                # week's trial quota picks papers an earlier week's S2 dropped by a rule
                blocklist.reevaluate(self.store, self.cfg, self.store.event)
                if not only:
                    made_progress |= bool(blocklist.revive_for_trials(self.store, self.cfg, self.store.event))
            made_progress |= bool(self.prefetch_screen(only))

        skipped: set[str] = set()
        rewoken: set[str] = set()
        polled: set[str] = set()

        # A remote_unknown agent item is parked, so the loop would never look at it again.  Reconcile the ones
        # whose launcher has demonstrably ended before filtering (failclass / calib.remote_end_evidence).
        for it in self.store.items():
            if not in_scope(it):
                continue
            if not (it.state.get("status") == "parked" and it.state.get("stage") in AGENT_STAGES
                    and str(it.state.get("reason") or "").startswith("remote_unknown: ")):
                continue
            try:
                made_progress |= bool(A.reconcile_parked_agent(self, it, in_scope))
            except Exception as exc:  # noqa: BLE001 - a bad job dir must not stop the run
                self.store.event("remote_unknown_reconcile_error", item=it.item_id,
                                 err=f"{type(exc).__name__}: {exc}")

        def runnable(it) -> bool:
            if it.item_id in skipped:
                return False
            if not in_scope(it):
                return False
            if it.state["status"] == "active" or B.legacy_report_id(it):
                return True
            if B.harden_needs_step(it, self.cfg):         # an interrupted hardening transaction (any status)
                return it.item_id not in polled
            if A.image_retry_due(it):
                return True
            # code-grounded agent job (S4c / S5G) running on the build host: poll it once per run (not while it
            # waits out a relay refusal: calib.preflight_retry_s)
            if it.state["status"] == "waiting" and it.state["stage"] in AGENT_STAGES:
                return it.item_id not in polled and not A.relay_waiting(self.cfg, it)
            # S9 waiting with nothing running (prepared while allow_submit was off, or blocked): once per run
            return it.item_id not in rewoken and (B.paused_jobs(self, it) or B.reschedulable(self.cfg, it, self) or
                    (poll_calib and B.job_stage(it) in ("S9", "S9R") and (it.state["status"] == "waiting" or B._remote_parked(it))))

        def _is_queued_waiting(it) -> bool:
            """True when an item is waiting purely for a concurrency slot (not polling a running job)."""
            if it.state.get("status") != "waiting":
                return False
            reason = str(it.state.get("reason") or "")
            return "queued: pool " in reason or "queued: agent slots full" in reason

        def _is_live_job_poll(it) -> bool:
            """True when stepping `it` polls an already-running Harbor job (poll these first to free slots)."""
            st = it.state.get("stage")
            status = it.state.get("status")
            reason = str(it.state.get("reason") or "")
            if st in AGENT_STAGES and status == "waiting":
                return not _is_queued_waiting(it)
            if st in ("S9", "S9R") and status == "waiting":
                return "queued:" not in reason
            return False

        def _full_route_key(stage: str, status: str, reason: str | None) -> str | None:
            """When a step ended waiting on a full pool/slot cap for an agent stage, return the route key to
            short-circuit remaining queued items of the same stage in this pass."""
            if status != "waiting" or stage not in AGENT_STAGES:
                return None
            r = str(reason or "")
            if "queued: pool " in r or "queued: agent slots full" in r:
                return stage
            return None

        # Short-circuit queued S4c/S5G launches once their pool/cap is observed full in this pass (cleared if a
        # running job finishes or live_caps changes the cap).  Already-running jobs are always polled first.
        full_routes: set[str] = set()

        while progress and steps < max_steps:
            progress = False
            # filter first, then order: skipped items must not take a round-robin slot (review)
            ordered = self.order([i for i in self.store.items() if runnable(i)])
            if stopping and not steps:
                # A bounded loop must eventually poll past the first N waiting jobs.
                cursor = getattr(self, "_loop_cursor", None)
                offset = next((i + 1 for i, it in enumerate(ordered) if it.item_id == cursor), 0)
                ordered = ordered[offset:] + ordered[:offset]
            # Poll live running jobs before queued/new launches so finished jobs free pool slots immediately.
            prioritize = self.cfg["run"].get("prioritize_live_polls", False)
            if prioritize and len(ordered) <= max_steps - steps:
                ordered.sort(key=lambda it: not _is_live_job_poll(it))
            for it in ordered:
                if stopping and stopping():
                    break
                if not runnable(it):            # its status may have changed since the snapshot
                    continue
                if self.live_caps is not None and self.live_caps.apply() is not None:
                    full_routes.clear()         # a stat per step: a raised cap admits waiting items immediately
                # Skip remaining queued items for an agent stage whose pool is already full this pass.
                if prioritize and _is_queued_waiting(it) and it.state.get("stage") in full_routes:
                    polled.add(it.item_id)
                    continue
                if B.harden_needs_step(it, self.cfg):
                    polled.add(it.item_id)
                elif it.state["status"] == "waiting" and it.state["stage"] in AGENT_STAGES:
                    polled.add(it.item_id)
                elif (it.state["status"] in ("waiting", "paused") or B._remote_parked(it)) and not B.legacy_report_id(it):
                    rewoken.add(it.item_id)
                before = (it.state["stage"], it.state["status"], it.state.get("reason"))
                was_live_poll = _is_live_job_poll(it)
                r = self.step(it)
                if r == "skipped":
                    skipped.add(it.item_id)
                    continue
                after = (it.state["stage"], it.state["status"], it.state.get("reason"))
                if was_live_poll and before != after:
                    full_routes.clear()         # a running job transitioned and may have freed a pool slot
                fk = _full_route_key(after[0], after[1], after[2])
                if fk is not None and not _is_live_job_poll(it):
                    full_routes.add(fk)
                made_progress |= before != after or it.state["status"] == "active"
                steps += 1
                progress |= r in ("ok", "error", "crash")
                if steps >= max_steps:
                    if stopping:
                        self._loop_cursor = it.item_id
                    break
        if screen_worker and steps and self.cfg["screen"].get("blocklist"):
            blocklist.reevaluate(self.store, self.cfg, self.store.event)
        out = self.status() if summary else dict(progress=made_progress, steps=steps)
        out["progress"] = made_progress
        if until:
            out["until"] = until
        return out

    def requeue_image(self, item_id: str) -> bool:
        it = next((i for i in self.store.items() if i.item_id == item_id), None)
        if it is None:
            return False
        with it.operator_lock():
            result = read_json(it.p("S6I_image.json"), {})
            if (it.state["stage"] != "S6I" or not isinstance(result, dict) or
                    result.get("ok") is not False or not taskimage.infra_failure(result)):
                return False
            why = f"image_build_failed:{result['failed_gate']}"
            if it.state["status"] == "dropped" and it.state.get("reason") == "s5g_jobs_exhausted:" + why:
                it.state.pop("image_retry_used", None)
                feedback = read_json(it.p("S6_failure.json"), {})
                if isinstance(feedback, dict) and feedback.get("why") == why and feedback.get("finding") == result["error"]:
                    it.p("S6_failure.json").unlink()
            elif (it.state["status"], it.state.get("reason")) != ("parked", "parked:infra"):
                return False
            it.goto("S6I", "operator requeued image infrastructure failure")
            return True

    def resume(self, reasons_prefix: tuple[str, ...] = DEFAULT_RESUME_REASONS, only: list[str] | None = None,
               stages: list[str] | None = None) -> list[str]:
        """Re-activate paused items whose reason starts with one of reasons_prefix; only: just these item ids;
        stages: just items paused at these stages."""
        out = []
        for it in self.store.items():
            if only and it.item_id not in only:
                continue
            if it.state["status"] not in ("paused", "parked") and not B.legacy_report_id(it):
                continue
            with it.step_lock(timeout=60):
                it.load()
                hist = it.state.get("history") or [{}]
                if stages and hist[-1].get("paused_stage", it.state["stage"]) not in stages:
                    continue
                migrated = self._migrate_probe_report(it)
                if migrated:
                    if migrated == "ok":
                        out.append(it.item_id)
                    continue
                if (str(it.state.get("reason", "")).startswith(reasons_prefix)
                        and B.resume_formal_review(self.cfg, it)):
                    out.append(it.item_id)
                    continue
                probe_park = (it.state["status"] == "parked" and it.state.get("reason") == "parked:probe_unreviewed"
                              and (self.cfg.get("review") or {}).get("enabled"))
                # an item the retry sweep gave up on: a human re-activates it at its stage (the class starts over)
                probe_park = probe_park or (it.state["status"] == "parked"
                                            and str(it.state.get("reason", "")).startswith("auto_retry_exhausted:"))
                no_model_park = it.state["status"] == "parked" and it.state.get("reason") == "s5g_no_model_retry_limit"
                if (it.state["status"] == "paused" or probe_park or no_model_park) and str(it.state.get("reason", "")).startswith(reasons_prefix):
                    if not self.ledger.window_allows(hist[-1]):
                        continue
                    if no_model_park:
                        it.state["S5G_rerun"] = True
                        it.state["s5g_no_model_offset"] = len(A._nostart(it, "S5G"))
                    it.state["stage"] = hist[-1].get("paused_stage", it.state["stage"])
                    it.state.setdefault("history", []).append(dict(stage=it.state["stage"], result="resume", ts=time.time()))
                    it.state.pop("reason", None)
                    it.state["status"] = "active"
                    it.save()
                    out.append(it.item_id)
        self.stopped_models.clear()
        return out

    def status(self) -> dict:
        from collections import Counter
        from . import pools
        items = self.store.items()
        by_stage = Counter((i.state["stage"], i.state["status"]) for i in items)
        ordered_stage = sorted(by_stage.items(), key=lambda kv: (registry.order_key(kv[0][0]), kv[0][1]))
        active_ids = pools.active_item_ids(self)
        active = set(active_ids) if active_ids is not None else None
        ru_items = [it for it in items if active is None or it.item_id in active]
        out = dict(n=len(items), by_status=dict(Counter(i.state["status"] for i in items)),
                   by_stage={f"{registry.display(stage)}/{status}": n for (stage, status), n in ordered_stage},
                   reasons=dict(Counter(i.state.get("reason") for i in items if i.state.get("reason"))),
                   remote_unknown=sum(r.get("state") == "remote_unknown" and r.get("outcome") is None
                                      for i in ru_items for directory in ("calib", "review")
                                      for r in read_json(i.p(directory, "runs.json"), []))
                                  + sum(read_json(i.p(stage, "run.json"), {}).get("state") == "remote_unknown"
                                        for i in ru_items for stage in AGENT_STAGES),
                   ledger_today=self.ledger.summary(today()), window_caps=self.ledger.window_usage(),
                   retry=retry.summary(self))
        # [concurrency]: per-pool used / cap, used by role and the items queued on it (only when configured)
        if pools.enabled(self.cfg):
            out["pools"] = pools.usage(self, items=items)
        return out
