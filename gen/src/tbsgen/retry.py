"""Automatic retry of transient stage failures.

A stage failure that may clear on its own (a model endpoint 5xx, a dropped stream, a launch that never started,
a code download error, an environment-preparation hook that ran while the build host was misconfigured, a review
job that produced no verdict) used to need an operator: the production driver only re-activates ``budget:``
pauses once a day, so every other transient reason waited for a human.

This module holds one declarative policy table: every retry class matches a status set, a stage set and a reason
pattern, and says what to do, how long to wait before each attempt, how many attempts it may use and whether an
attempt can spend model money.

Actions
    ``reactivate``  status -> active at the same stage, stage files kept (a stage that can simply run again)
    ``reprepare``   a failed calibration environment copy: move the failed ``calib/prepare*.json`` receipt aside
                    so ``calib.ensure_prepared`` runs the hook again, then reactivate
    ``resume``      the ``tbsgen resume`` semantics for one item: a paused item goes back to the stage it paused
                    at, a parked item becomes active where it is (a class with ``reopen="review_infra"`` also marks
                    the round's infra review runs as reopened, so the review runs again instead of re-parking)
    ``none``        known, but owned by another path (the S3 full-text queue, ``remote_unknown`` reconciliation)

Counters live in ``state.json`` under ``auto_retry[<class>]`` as
``{n, first_at, last_at, next_at, last_reason, last_norm, same, stage}``.  A class's counter resets when the item
reaches another stage.  After ``max_attempts`` attempts, or when the same normalised reason (digits, ids and paths
stripped, tracked as ``same``) comes back ``max_attempts`` times, the item is parked once with
``auto_retry_exhausted:<class>: <original reason>``, so a human sees it exactly once.  Re-activating such an item by
hand (``tbsgen resume --reason auto_retry_exhausted:``) and a new failure of the class start it over.

Config keys (``config.DEFAULTS["retry"]``):
    ``enabled``            global switch (default true)
    ``sweep_interval_s``   how often ``Pipeline.run`` sweeps (default 300); ``tbsgen retry`` forces a sweep
    ``max_paid_per_day``   upper bound on attempts that spend model money per UTC+8 day (default 50)
    ``classes``            per-class overrides, e.g. ``{model_error = {max_attempts = 2, backoff = [600]}}``
"""
from __future__ import annotations

import contextlib
import fcntl
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path

from . import calib
from .budget import today
from .failclass import normalize_message
from .state import read_json, write_json

REACTIVATE = "reactivate"
REPREPARE = "reprepare"
RESUME = "resume"
NONE = "none"
FREE = "free"
PAID = "paid"

# statuses an item can be retried from
STATUSES = ("paused", "parked", "waiting")
EXHAUSTED = "auto_retry_exhausted"
NEVER = "never:"
MODEL_STAGES = frozenset({"S5", "S5G", "S6I", "S6A", "S6M", "S6C", "S8"})


@dataclass(frozen=True)
class Policy:
    """One retry class."""

    name: str
    statuses: frozenset[str]
    stages: frozenset[str] | None      # None: any stage
    pattern: re.Pattern
    action: str
    backoff: tuple[float, ...]
    max_attempts: int
    cost: str
    reopen: str | None = None          # "review_infra": reopen the round's infra review runs
    note: str = ""

    def delay(self, attempt: int) -> float:
        """Seconds to wait before attempt number ``attempt`` (0-based)."""
        if not self.backoff:
            return 0.0
        return float(self.backoff[min(max(attempt, 0), len(self.backoff) - 1)])


def _p(name, statuses, stages, pattern, action, backoff, max_attempts, cost, **kwargs) -> Policy:
    return Policy(name=name, statuses=frozenset(statuses), stages=None if stages is None else frozenset(stages),
                  pattern=re.compile(pattern), action=action, backoff=tuple(float(x) for x in backoff),
                  max_attempts=int(max_attempts), cost=cost, **kwargs)


# ---------------------------------------------------------------------------------------------- the policy table
POLICIES: tuple[Policy, ...] = (
    # a calibration environment hook failed (e.g. the build host was unreachable or misnamed).  ensure_prepared
    # caches the failure for the same package, so the receipt has to move out of the way: the operator fix is
    # `tbsgen calib prepare --item ID` for every item, which this does automatically.
    _p("calib_prepare", ("waiting",), ("S9",), r"^calib blocked: prepare_command failed",
       REPREPARE, (600, 1800, 7200), 3, FREE),
    # review jobs that produced no verdict at all (review.infra_retries used up): infrastructure, not a judgment
    _p("review_infra", ("parked",), ("S9R",), r"^review:infra \(",
       RESUME, (1800, 7200, 21600), 2, PAID, reopen="review_infra"),
    # model endpoint failures at a single-call stage (server / gateway / dropped stream / empty answer)
    _p("model_error", ("parked",), MODEL_STAGES,
       r"^model_error:(?:S5|S5G|S6I|S6A|S6M|S6C|S8):(?:server|stream|network|overload|rate|empty)$",
       REACTIVATE, (600, 1800, 7200, 21600), 4, PAID),
    _p("model_error", ("paused",), ("S5G", "S6I"),
       r"^model_error:(?:S5G|S6I):(?:server|stream|network|overload|rate|empty|other)$",
       REACTIVATE, (600, 1800, 7200, 21600), 4, PAID),
    _p("repair_uncertain", ("paused",), ("S5G", "S6I"), r"^repair_uncertain:",
       RESUME, (600,), 1, FREE),
    # an agent job (S4c runnability / S5G authoring) whose launch failed: nothing ran, a fresh launch is safe
    _p("code_launch", ("paused",), ("S4c", "S5G"), r"^code:(?:S4c|S5G):launch_failed$",
       RESUME, (600, 1800, 7200), 3, PAID),
    # the authors' code download on the build host failed (network, git host hiccup)
    _p("code_fetch", ("paused",), ("S3c",), r"^code:fetch:",
       RESUME, (1800, 7200, 21600), 2, FREE),
    # the code host (GitHub / ...) could not answer during S3b (rate limit, 5xx, network)
    _p("code_host", ("paused",), ("S3b",), r"^code:code_host_unavailable$",
       RESUME, (600, 3600, 21600), 3, FREE),
    # known, but not retried here: the S3 queue/delivery owns full-text parkings, S4c/S5G remote_unknown items
    # are reconciled in Pipeline.run and S9/S9R ones by `tbsgen calib watch` / `calib resolve-remote`
    _p("fulltext", ("parked",), ("S3",), r"^fulltext_unavailable$", NONE, (), 0, FREE,
       note="waits for `tbsgen fetch` (external downloader)"),
    _p("remote_unknown", ("parked",), None, r"^remote_unknown: ", NONE, (), 0, FREE,
       note="reconciled by run() for S4c/S5G, by calib watch for S9/S9R"),
)

# Deterministic failures and operator decisions: never retried, whatever stage they appear at.  Classification
# still names them, so `tbsgen status` shows them apart from reasons nobody has classified yet.
NEVER_POLICIES: tuple[tuple[str, re.Pattern], ...] = (
    ("budget", re.compile(r"^budget:")),
    ("diversity", re.compile(r"^diversity:")),
    ("label", re.compile(r"^label:")),
    ("gates", re.compile(r"^gates:")),
    ("repair_limit", re.compile(r"^(?:exploit_)?repair_limit")),
    ("review_verdict", re.compile(r"^review:(?:drop|human|invalid)\b")),
    ("spec_invalid", re.compile(r"^spec_invalid")),
    ("item_usd_cap", re.compile(r"^item_(?:harden_|variant_)?usd_cap")),
    ("budget_exhausted", re.compile(r"^(?:s5g_budget_exhausted|s5g_jobs_exhausted)")),
    ("parked", re.compile(r"^parked:")),
    ("blocklist", re.compile(r"^blocklist:")),
    ("code_config", re.compile(r"^code:(?:config|needs_|too_|not_)")),
)


def policies(cfg: dict | None = None) -> tuple[Policy, ...]:
    """The policy table with the run's per-class overrides applied (enabled / max_attempts / backoff)."""
    overrides = ((cfg or {}).get("retry") or {}).get("classes") or {}
    out = []
    for p in POLICIES:
        ov = overrides.get(p.name) or {}
        if ov.get("enabled") is False:
            continue
        p = replace(p,
                    max_attempts=int(ov.get("max_attempts", p.max_attempts)),
                    backoff=tuple(float(x) for x in ov.get("backoff", p.backoff)))
        out.append(p)
    return tuple(out)


def policy_for(stage: str | None, status: str | None, reason: str | None, cfg: dict | None = None) -> Policy | None:
    reason = str(reason or "")
    repair_switch = {"S5G": "spec_repair", "S6I": "dockerfile_lint_repair"}.get(stage)
    if repair_switch and reason.startswith(("model_error:", "repair_uncertain:")) and not ((cfg or {}).get("code") or {}).get(repair_switch, False):
        return None
    for p in policies(cfg):
        if (status in p.statuses and (p.stages is None or stage in p.stages)
                and p.pattern.match(reason)):
            return p
    return None


def classify(stage: str | None, status: str | None, reason: str | None, cfg: dict | None = None) -> str | None:
    """Class name of a state's reason: a retry class, ``never:<why>`` for a known deterministic reason, else None."""
    p = policy_for(stage, status, reason, cfg)
    if p is not None:
        return p.name
    reason = str(reason or "")
    for name, pat in NEVER_POLICIES:
        if pat.match(reason):
            return NEVER + name
    return None


def retryable(name: str | None, cfg: dict | None = None) -> bool:
    """Does this class act (and may it be retried)?"""
    if not name or name.startswith(NEVER):
        return False
    return any(p.name == name and p.action != NONE and p.max_attempts > 0 for p in policies(cfg))


def classify_item(it, cfg: dict | None = None) -> str | None:
    return classify(it.state.get("stage"), it.state.get("status"), it.state.get("reason"), cfg)


# ---------------------------------------------------------------------------------------------- bookkeeping
def _book_path(root) -> Path:
    return Path(root) / "retry.json"


def _book(root) -> dict:
    b = read_json(_book_path(root), {})
    return b if isinstance(b, dict) else {}


@contextlib.contextmanager
def _sweep_lock(root):
    """One sweep at a time per run (several workers may sweep concurrently).  Yields False when another sweep
    holds it: its pass will pick up whatever is due."""
    p = Path(root) / ".retry.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _paid_used(book: dict, day: str) -> int:
    return int(book.get("paid_count") or 0) if book.get("paid_day") == day else 0


def summary(P) -> dict:
    """What is waiting for an automatic retry, per class, and what gave up (for `tbsgen status` / the report)."""
    cfg = P.cfg
    rc = cfg.get("retry") or {}
    waiting: dict[str, int] = {}
    exhausted: dict[str, int] = {}
    for it in P.store.items():
        reason = str(it.state.get("reason") or "")
        if reason.startswith(EXHAUSTED + ":"):
            name = reason.split(":", 2)[1].strip()
            exhausted[name] = exhausted.get(name, 0) + 1
            continue
        if it.state.get("status") not in STATUSES:
            continue
        name = classify_item(it, cfg)
        if name and retryable(name, cfg):
            waiting[name] = waiting.get(name, 0) + 1
    book = _book(P.store.root)
    return dict(enabled=bool(rc.get("enabled", True)), waiting=waiting, exhausted=exhausted,
                paid_today=_paid_used(book, today()))


# ---------------------------------------------------------------------------------------------- actions
def _move_failed_prepare(item_dir: Path, now: float) -> list[str]:
    """Move the failed environment-preparation receipts aside so the hook runs again."""
    directory = Path(item_dir) / "calib"
    moved = []
    if not directory.is_dir():
        return moved
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now))
    for p in sorted(directory.glob("prepare*.json")):
        if p.name.startswith("prepare-failed"):
            continue
        dst = directory / f"prepare-failed-{stamp}.json"
        k = 1
        while dst.exists():
            dst = directory / f"prepare-failed-{stamp}-{k}.json"
            k += 1
        p.rename(dst)
        moved.append(dst.name)
    return moved


def _reopen_review(it, round_no: int | None) -> int:
    """Mark the current review round's infra runs as reopened (they no longer use up review.infra_retries)."""
    path = it.p("review", "runs.json")
    runs = read_json(path, []) or []
    changed = 0
    for rec in runs:
        if rec.get("outcome") != "infra" or rec.get("retry_reopened"):
            continue
        if round_no and int(rec.get("n") or 0) != round_no:
            continue
        rec["retry_reopened"] = True
        changed += 1
    if changed:
        write_json(path, runs, pool_index=it.pool_index)
    return changed


def _job_running(P, it) -> bool:
    """A live job owns the item: a retry must not start a second one."""
    st = it.state
    if st.get("pending_job_finish") or st.get("probe_migration_job_stage"):
        return True
    stage = st.get("stage")
    if stage in ("S4c", "S5G"):
        rec = read_json(it.p(stage, "run.json"), {}) or {}
        return rec.get("outcome") is None and rec.get("state") in ("intent", "reserved", "launched", "remote_unknown")
    if stage in ("S9", "S9R"):
        runs = read_json(it.p("review" if stage == "S9R" else "calib", "runs.json"), []) or []
        return any(calib.pending_launcher(rec) for rec in runs if isinstance(rec, dict))
    return False


def _counter(it, policy: Policy, stage: str | None) -> dict:
    c = (it.state.get("auto_retry") or {}).get(policy.name) or {}
    if c.get("stage") and c.get("stage") != stage:
        return {}                       # the item reached another stage: this class starts over
    if _progressed_since(it.state.get("history") or [], c.get("hist_len")):
        return {}                       # it left the stage and came back (e.g. a re-measure loop): a new cycle
    return c


def _progressed_since(hist: list, mark) -> bool:
    """Did the item complete or leave a stage after history entry `mark` (recorded at the last retry)?  Active
    states are not swept, so a stage that finished and was re-entered later looks unchanged by stage alone."""
    if not isinstance(mark, int):
        return False
    return any(h.get("result") in ("ok", "goto") for h in hist[mark:] if isinstance(h, dict))


def _entry(policy: Policy, counter: dict, attempt: int, now: float, reason: str, norm: str, same: int,
           stage: str | None, hist_len: int | None = None) -> dict:
    return dict(n=attempt, first_at=counter.get("first_at") or now, last_at=now if attempt else None,
                next_at=now + policy.delay(attempt) if attempt < policy.max_attempts else counter.get("next_at"),
                last_reason=reason, last_norm=norm, same=same, stage=stage, hist_len=hist_len)


def _park_exhausted(P, it, policy: Policy, reason: str, attempt: int, now: float, dry_run: bool) -> dict:
    entry = dict(item=it.item_id, cls=policy.name, action="exhausted", attempt=attempt, reason=reason,
                 applied=not dry_run, now=now)
    if dry_run:
        return entry
    st = it.state
    orig = reason
    st.setdefault("history", []).append(dict(stage=st.get("stage"), result="auto_retry_exhausted", cls=policy.name,
                                             reason=orig, attempts=attempt, ts=now))
    st["status"] = "parked"
    st["reason"] = f"{EXHAUSTED}:{policy.name}: {orig}"
    counter = st.setdefault("auto_retry", {}).setdefault(policy.name, {})
    counter.update(exhausted=True, n=attempt, last_at=now, last_reason=orig, next_at=None)
    it.save()
    P.store.event("auto_retry_exhausted", item=it.item_id, **{"class": policy.name, "attempt": attempt},
                  reason=orig[:300])
    return entry


def _apply(P, it, policy: Policy, now: float, reason: str, attempt: int, norm: str, same: int,
           counter: dict) -> dict:
    st = it.state
    stage = st.get("stage")
    hist = st.get("history") or []
    moved = []
    if policy.action == RESUME and st.get("status") == "paused" and hist:
        st["stage"] = hist[-1].get("paused_stage", stage)
        stage = st["stage"]
    if policy.action == REPREPARE:
        moved = _move_failed_prepare(it.dir, now)
    if policy.reopen == "review_infra":
        _reopen_review(it, int(st.get("review_round") or 0) or None)
    if policy.action == REACTIVATE:
        # a reactivated stage gets its per-run try budget back (pipeline parks after 2 ModelErrors in one run)
        (st.get("attempts") or {}).pop(f"err:{stage}", None)
    st["status"] = "active"
    st.pop("reason", None)
    st.setdefault("history", []).append(dict(stage=stage, result="auto_retry", cls=policy.name,
                                             action=policy.action, reason=reason, ts=now))
    st.setdefault("auto_retry", {})[policy.name] = _entry(
        policy, counter, attempt, now, reason, norm, same, stage, len(st["history"]))
    it.save()
    P.store.event("auto_retry", item=it.item_id, **{"class": policy.name, "attempt": attempt,
                  "action": policy.action, "reason": reason[:300]}, moved=moved)
    return dict(item=it.item_id, cls=policy.name, action=policy.action, attempt=attempt, reason=reason,
                applied=True, stage=stage, next_at=st["auto_retry"][policy.name].get("next_at"), moved=moved)


def _maybe(P, it, now: float, cfg: dict, book: dict, dry_run: bool) -> dict | None:
    st = it.state
    reason = str(st.get("reason") or "")
    if reason.startswith(EXHAUSTED + ":"):
        return None                     # a human owns it now
    if st.get("status") not in STATUSES:
        return None
    policy = policy_for(st.get("stage"), st.get("status"), reason, cfg)
    if policy is None or policy.action == NONE or policy.max_attempts <= 0:
        return None
    stage = st.get("stage")
    if _job_running(P, it):
        return None                     # a live job owns the item: never schedule, un-park or park it away
                                        # (a dry run previews exactly what an applying sweep would do)
    counter = _counter(it, policy, stage)
    if policy.name == "repair_uncertain":
        # A sweep may revisit the ledger once per key. Continued ambiguity stays paused.
        if any(h.get("result") == "auto_retry" and h.get("reason") == reason for h in st.get("history", [])):
            return None
        if counter.get("last_reason") != reason:
            counter = {}
    if counter.get("exhausted"):
        # the item has moved on since the park (a human re-activated it, or the stage failed anew): start over
        counter = {}
    n = int(counter.get("n") or 0)
    norm = normalize_message(reason, limit=120)
    # attempts that already ended with this very normalised reason again (a counter reset by a stage change
    # starts over): the same failure coming back max_attempts times is deterministic, not worth the rest of the budget
    same = int(counter.get("same") or 0) + 1 if counter.get("last_norm") == norm else 0
    if n >= policy.max_attempts:
        return _park_exhausted(P, it, policy, reason, n, now, dry_run)
    next_at = float(counter.get("next_at") or 0)
    if not next_at:                     # first sight: record it and wait the first backoff
        entry = dict(item=it.item_id, cls=policy.name, action="scheduled", attempt=0, reason=reason,
                     applied=False, next_at=now + policy.delay(0))
        if not dry_run:
            st.setdefault("auto_retry", {})[policy.name] = _entry(policy, {}, 0, now, reason, norm, 0, stage,
                                                                  len(st.get("history") or []))
            it.save()
        return entry
    if now < next_at:
        return None
    admission = dict(stage=stage, cls=policy.name, attempt=n + 1, reason=reason,
                     history=len(st.get("history") or []), next_at=next_at)
    already_debited = book.get("pending_debits", {}).get(it.item_id) == admission
    if policy.cost == PAID and not already_debited:
        cap = int((cfg.get("retry") or {}).get("max_paid_per_day", 50))
        if _paid_used(book, today(now)) >= cap:
            return dict(item=it.item_id, cls=policy.name, action="paid_cap", attempt=n + 1, reason=reason,
                        applied=False, next_at=next_at)
    if dry_run:
        return dict(item=it.item_id, cls=policy.name, action=policy.action, attempt=n + 1, reason=reason,
                    applied=False, stage=stage, next_at=now)
    if _job_running(P, it):
        return None
    if policy.cost == PAID and not already_debited:
        day = today(now)
        debited = dict(book, paid_day=day, paid_count=_paid_used(book, day) + 1,
                       pending_debits={**book.get("pending_debits", {}), it.item_id: admission})
        write_json(_book_path(P.store.root), debited)
        book.update(debited)
    out = _apply(P, it, policy, now, reason, n + 1, norm, same, counter)
    if policy.cost == PAID:
        book["pending_debits"].pop(it.item_id)
    return out


def sweep(P, now: float | None = None, dry_run: bool = False, only: list[str] | None = None,
          force: bool = False, stages: set[str] | None = None, selected=None, until=None) -> list[dict]:
    """One pass over the items: retry whatever class is due.

    Called by Pipeline.run at most once per ``retry.sweep_interval_s`` (``force`` bypasses that, as
    ``tbsgen retry`` does).  Each item's step lock is taken and its state reloaded before anything changes; an
    item whose job is still running is skipped.  ``stages`` limits the sweep to a worker's own scope (a
    ``--stages calib`` worker must not re-activate a code item).  Returns the actions (and the schedule / cap
    notes) taken.
    """
    now = time.time() if now is None else float(now)
    cfg = P.cfg
    rc = cfg.get("retry") or {}
    if not rc.get("enabled", True):
        return []
    with _sweep_lock(P.store.root) as held:
        if not held:
            return []                   # another worker is sweeping; the next pass sees the same items
        book = _book(P.store.root)
        key = ",".join(sorted(stages)) if stages else "*"
        if until:
            key += f":until={until}"
        last = (book.get("sweeps") or {}).get(key)
        interval = float(rc.get("sweep_interval_s", 300) or 0)
        # the interval paces full passes; an --only pass looks at a few named items and neither waits for nor
        # advances the scope's marker
        if not force and not dry_run and not only and last and now - float(last) < interval:
            return []

        def in_scope(it) -> bool:
            if selected is not None:
                return selected(it)
            if stages is None:
                return True
            return it.state.get("stage") in stages or (
                "harden" in stages and (it.state.get("harden_active") or it.state.get("probe_migration_job_stage")))

        wanted = set(only) if only else None
        out: list[dict] = []
        for it in P.store.items():
            if wanted is not None and it.item_id not in wanted:
                continue
            if not in_scope(it):
                continue
            with it.step_lock() as step_held:
                if not step_held:
                    continue
                it.load()
                if not in_scope(it):
                    continue
                try:
                    action = _maybe(P, it, now, cfg, book, dry_run)
                except Exception as exc:  # noqa: BLE001 - one bad item must not stop the sweep
                    P.store.event("auto_retry_error", item=it.item_id, err=f"{type(exc).__name__}: {exc}")
                    continue
                if action:
                    out.append(action)
        if not dry_run:
            # the book was loaded and updated under the sweep lock: the paid-retry count never races another sweep;
            # only a pass over the whole scope counts as the scope's sweep (an --only pass saw a subset)
            if wanted is None:
                book.setdefault("sweeps", {})[key] = now
            write_json(_book_path(P.store.root), book)
        return out
