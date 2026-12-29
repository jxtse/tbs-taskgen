"""S9 difficulty calibration: sequential GLM-5.3 (Claude Code 2.1.280) runs + Opus teacher branch.
Only scheduling + result collection.  Submitting is gated by cfg.calib.allow_submit (default False): the
pipeline writes a Harbor job config and a single-use manual submission command and the item waits in "S9/waiting".

Decision rule:
    GLM#1 fail  -> teacher#1; pass -> "hard" (keep); fail -> teacher#2 (teacher_runs_max) ; fail ->
                   "frontier" (calib.frontier on and every decisive teacher run a non-timeout fail: a task no model
                   solved; released only after S9R confirms it is correct, see review.py) else "parked:teacher_failed"
    GLM#1 pass  -> (quick_pass_minutes set and duration below it -> "easy") else GLM#2
    GLM#k fail  -> "unstable" (keep: the student solves it sometimes, e.g. GLM 1/2 or 2/3; the training library
                   tiers it medium);  all calib.student_runs_on_first_pass (default 2) decisive student runs pass ->
                   "easy" (S9b: with calib.variant_depth > 0 the item gets a harder variant round and is recalibrated
                   instead of being finished, see stages_b.s9)
Infra outcomes (API quota/auth/stream errors with reward 0, sandbox start/setup timeouts, cancelled) are not
attempts; they are retried up to calib.infra_retries, then the item is parked "infra".
A trial with reward 1 counts as a pass even if Claude Code later raised an API error (this happens: the task
can be solved before the error).

Every collected run also gets a result type (RESULT_TYPES): pass / fail_delivered / fail_no_output /
timeout_with_output / timeout_no_output / infra.  The label rule above uses outcome only, except that
calib.timeout_no_output (default "fail" = unchanged) can make a student run that timed out without writing its
deliverable non-decisive ("retry": rerun the student up to calib.timeout_no_output_retries times) or park the item
("park").
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
import time
import tomllib

from . import failclass
from collections.abc import Callable
import uuid
from pathlib import Path

from . import official, taskimage
from .package import agent_hours, task_cpus, task_memory_mb
from .runner import public_digests
from .state import item_lock, read_json, write_json
from .taskhash import context_sha256, pkg_sha

INFRA_EXC = {
    "NetworkConnectionError", "EnvironmentStartTimeoutError", "AgentSetupTimeoutError", "CancelledError",
    "UnknownApiError", "RateLimitError", "AgentInstallError",
    # Harbor BaseInstalledAgent / AntigravityCli provider, auth & unsupported-parameter exceptions
    "ApiError", "ApiRateLimitError", "ApiUsageLimitError", "ApiOverloadedError",
    "ApiInternalServerError", "ApiResponseStalledError", "ApiConnectionClosedError",
    "ApiProviderResourceNotFoundError", "AgentAuthenticationError", "ModelNotFoundError",
    "UnsupportedModelParametersError",
}
AGENT_ENV = {
    "API_FORCE_IDLE_TIMEOUT": "0", "API_TIMEOUT_MS": "3600000", "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "1000000", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_EAGER_FLUSH": "1", "CLAUDE_ENABLE_STREAM_WATCHDOG": "0", "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "3600000",
    "IS_SANDBOX": "1", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "128000", "ENABLE_TOOL_SEARCH": "true"}


DEFAULT_ENTRY = "/app/output/solution_cli.py"        # _metrics.ENTRY default (TBSGEN_ENTRY)
RESULT_TYPES = ("pass", "fail_delivered", "fail_no_output", "timeout_with_output", "timeout_no_output", "infra")
TIMEOUT_EXC = {"AgentTimeoutError"}
TNO_POLICIES = ("fail", "retry", "park")


def role(c: dict, who: str, key: str):
    """Per-role calib setting: `<role>_<key>` when set (not None), else the shared `<key>`.  Lets the teacher or
    neon verifier run with its own launcher root / environment / allowed hosts / prepared tasks (e.g. a different
    model route) while the student keeps the shared ones."""
    if who == "neon":
        v = c.get(f"neon_{key}")
        if v is not None:
            return v
        if key in ("environment", "harbor_root"):
            tv = c.get(f"teacher_{key}")
            if tv is not None:
                return tv
    elif who != "glm":
        v = c.get(f"teacher_{key}")
        if v is not None:
            return v
    return c.get(key)


def role_launcher(c: dict, who: str):
    if who == "glm":
        return c.get("student_launcher")
    if who == "neon":
        return c.get("neon_launcher")
    return c.get("teacher_launcher")


def role_model(c: dict, who: str) -> str:
    if who == "glm":
        return c["student_model"]
    if who == "neon":
        return c["neon_model"]
    return c["teacher_model"]


def decisive_runs(runs: list[dict], cfg: dict) -> list[dict]:
    """The runs that count as attempts (infra runs and retried student timeouts without output removed).  Raises
    _Park(<label>) when the timeout_no_output policy parks the item."""
    c = cfg["calib"]
    pol = c.get("timeout_no_output") or "fail"
    if pol not in TNO_POLICIES:
        raise ValueError(f"calib.timeout_no_output must be one of {TNO_POLICIES}, got {pol!r}")
    real, skipped = [], 0
    for r in runs:
        if r["outcome"] == "infra":
            continue
        if r["who"] == "glm" and r["outcome"] == "fail" and r.get("result_type") == "timeout_no_output":
            if pol == "park":
                raise _Park("parked:timeout_no_output")
            if pol == "retry" and skipped < int(c.get("timeout_no_output_retries", 1)):
                skipped += 1                # not decisive: the student is run again
                continue
        real.append(r)
    return real


class _Park(Exception):
    pass


def is_timeout(r: dict) -> bool:
    """A run that ended on the agent time limit (a frontier label needs real failures, not slow ones)."""
    return str(r.get("result_type") or "").startswith("timeout") or \
        (r.get("trial") or {}).get("exception") in TIMEOUT_EXC


FRONTIER_CHECKS = ("a_consistency", "b_missing_conditions", "e_shortcuts_leaks", "j_genuine_difficulty")


def frontier_evidence(runs: list[dict], cfg: dict) -> dict:
    """Release record of a frontier task: decisive / infra / timeout counts of the teacher (and neon, under
    calib.policy = 'frontier') runs of this epoch."""
    tea = [r for r in runs if r.get("who") == "teacher" and r.get("outcome") is not None and
           not r.get("preflight_refused") and not r.get("obsolete_probe_job")]
    dec = [r for r in tea if r["outcome"] != "infra"]
    out = dict(teacher_runs=len(tea), teacher_decisive=len(dec), teacher_infra=len(tea) - len(dec),
               teacher_timeouts=sum(1 for r in dec if is_timeout(r)),
               teacher_result_types=[r.get("result_type") for r in dec])
    if policy(cfg) == "frontier":
        neon = [r for r in runs if r.get("who") == "neon" and r.get("outcome") is not None and
                not r.get("preflight_refused") and not r.get("obsolete_probe_job")]
        ndec = [r for r in neon if r["outcome"] != "infra"]
        out.update(neon_runs=len(neon), neon_decisive=len(ndec), neon_infra=len(neon) - len(ndec),
                   neon_timeouts=sum(1 for r in ndec if is_timeout(r)),
                   neon_result_types=[r.get("result_type") for r in ndec])
    return out


def next_action(runs: list[dict], cfg: dict, hardened: bool = False) -> tuple[str, str | None]:
    """runs: [{"who": "glm"|"teacher", "outcome": "pass"|"fail"|"infra", "minutes": float,
    "result_type": optional}] in order.
    Returns ("run", "glm"|"teacher") or ("label", "hard"|"unstable"|"easy"|"frontier"|"parked:<why>").
    (The hardening loop -- difficulty.should_harden -- is checked by S9 before this rule.)
    hardened: the current version was built by a hardening / S9b round.  Its first student failure is not enough
    evidence (it may come from a defect the re-authoring introduced): the student runs again
    (calib.hardened_min_student_runs decisive runs) before the teacher; a pass among them labels it unstable."""
    c = cfg["calib"]
    try:
        real = decisive_runs(runs, cfg)
    except _Park as e:
        return "label", str(e)
    park = infra_park(runs, cfg)
    if park:
        return "label", park
    glm = [r for r in real if r["who"] == "glm"]
    tea = [r for r in real if r["who"] == "teacher"]
    return _sequential_rule(glm, tea, c, hardened)


def infra_park(runs: list[dict], cfg: dict) -> str | None:
    """parked:infra (more consecutive infra runs than calib.infra_retries) or parked:infra_repeat:<sig> (the same
    deterministic error signature calib.infra_repeat_park times in a row), else None.

    Under calib.policy = "ds4" the runs of one launch wave go out together, so a wave is one infra attempt (see
    ds4_infra_park); this sequential rule stays for the sequential policy / S9R."""
    c = cfg["calib"]
    trailing, streak = [], []
    for r in reversed(_by_ingest(runs)):
        if r.get("preflight_refused") or r.get("obsolete_probe_job"):
            continue                    # no attempt was made
        if r["outcome"] != "infra":
            break
        streak.append(r)                # every consecutive infra run, for the repeated-signature rule
        if not r.get("no_model_call"):
            trailing.append(r)          # a run proven to make no model call is not an infra attempt
    trailing_infra = len(trailing)
    if trailing_infra > c["infra_retries"]:
        return "parked:infra"
    repeat = failclass.repeat_limit(streak[0].get("error_signature") if streak else None, c)
    window = streak[:repeat]
    if len(window) >= repeat:
        sigs = [r.get("error_signature") for r in window]
        if sigs[0] and len(set(sigs)) == 1 and all(r.get("deterministic", True) for r in window):
            short = window[0].get("error_signature_short") or "sig"
            return f"parked:infra_repeat:{short}"
    return None


def _ingest_key(r: dict) -> float:
    v = r.get("ingested_ts")
    if v is None:
        v = r.get("ts")
    try:
        return float(v or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _by_ingest(runs: list[dict]) -> list[dict]:
    """Runs in ingest order.  A wave finishes its jobs in any order, so 'in a row' must follow when the results
    arrived, not the order the runs were written."""
    return sorted(runs, key=_ingest_key)


def _attempted(r: dict) -> bool:
    return not (r.get("preflight_refused") or r.get("obsolete_probe_job") or r.get("no_model_call"))


def stop_job(cfg: dict, rec: dict) -> bool:
    """Stop a launched run's launcher so an abandoned run does not keep running (and spending) after its item is
    dropped or parked.  True when a live launcher was stopped (tmux session killed, wrapper signalled)."""
    import signal
    import subprocess
    stopped = False
    if pid := rec.get("manual_launcher_pid"):
        try:
            os.kill(int(pid), signal.SIGTERM)
            stopped = True
        except (ProcessLookupError, OSError, ValueError):
            pass
    if name := rec.get("tmux"):
        try:
            r = subprocess.run([cfg["calib"].get("tmux_bin", "tmux"), "kill-session", "-t", f"={name}"],
                               capture_output=True, text=True, timeout=20)
            stopped = stopped or r.returncode == 0
        except Exception:  # noqa: BLE001  (no tmux server, permission ...)
            pass
    return stopped


def ds4_infra_park(runs: list[dict], cfg: dict) -> str | None:
    """ds4 rule: a launch wave counts as one infra attempt when every run of it failed infrastructure, so four
    parallel sandbox failures are not four attempts.  The repeated-signature rule needs the same signature in
    infra_retries-calib.infra_repeat_park *different* waves (a concurrent batch cannot repeat itself into a park)."""
    c = cfg["calib"]
    waves: dict[int, list[dict]] = {}
    for r in _by_ingest(runs):
        waves.setdefault(int(r.get("wave") or 1), []).append(r)
    streak_waves: list[list[dict]] = []
    for w in sorted(waves, reverse=True):
        group = [r for r in waves[w] if _attempted(r)]
        if not group or any(r.get("outcome") is None for r in group):
            continue
        if any(r["outcome"] != "infra" for r in group):
            break                       # not an all-infra wave: the streak of failed launches ends here
        streak_waves.append(group)
    if len(streak_waves) > c["infra_retries"]:
        return "parked:infra"
    sigs = [g[0].get("error_signature") for g in streak_waves]
    if sigs and sigs[0]:
        repeat = failclass.repeat_limit(sigs[0], c)
        window = sigs[:repeat]
        deterministic = all(r.get("deterministic", True) for g in streak_waves[:repeat] for r in g)
        if len(window) >= repeat and len(set(window)) == 1 and deterministic:
            short = next(r.get("error_signature_short") for r in streak_waves[0] if r.get("error_signature_short"))
            return f"parked:infra_repeat:{short or 'sig'}"
    return None



# ------------------------------------------------------------------ calib.policy = "ds4" (Richard 2026-12-10)
# The student (DeepSeek) runs calib.ds4_student_runs (4) times in parallel, then:
#   all pass                         -> "easy"  (not kept: dropped)
#   >= calib.ds4_medium_min (2) pass -> teacher (Opus) calib.ds4_teacher_runs (2) times -> "medium"
#   fewer passes                     -> teacher 2 times -> any teacher pass "hard", none "frontier"
# Infra runs are not attempts (relaunched up to the infra_park limits); every run's job dir is kept.
POLICIES = ("sequential", "ds4", "frontier")


def policy(cfg: dict) -> str:
    p = cfg["calib"].get("policy") or "sequential"
    if p not in POLICIES:
        raise ValueError(f"calib.policy must be one of {POLICIES}, got {p!r}")
    return p


def is_wave_policy(cfg: dict) -> bool:
    """True for wave-based multi-run policies ("ds4" and "frontier") that share S9 wave scheduling & summary."""
    return policy(cfg) in ("ds4", "frontier")


DS4_KEEP = ("hard", "medium", "frontier")
DS4_KEEP_HARD_ONLY = ("hard", "frontier")
FRONTIER_KEEP = ("hard", "frontier")
DS4_LEGACY = {"unstable": "medium"}     # an older rule's label has no ds4 meaning


def keep_labels(cfg: dict) -> set[str]:
    """The labels an item is kept for (reviewed at S9R, then S10).  calib.policy = "ds4" and "frontier" have their
    own scales so their keep sets do not depend on calib.keep_labels (the sequential policy's setting)."""
    pol = policy(cfg)
    if pol == "ds4":
        return set(DS4_KEEP if cfg["calib"].get("ds4_keep_medium", True) else DS4_KEEP_HARD_ONLY)
    if pol == "frontier":
        return set(FRONTIER_KEEP)
    return set(cfg["calib"].get("keep_labels") or ())


def migrate_label(cfg: dict, state: dict) -> str | None:
    """A label recorded under an older rule that has no constant here: under ds4 a legacy "unstable" (the
    sequential GLM 1/2 label; the library tiers it medium) is read as "medium", so a passing review still keeps the
    item.  Records the migration in state["calib_label"]; returns the effective label."""
    label = state.get("calib_label")
    if policy(cfg) != "ds4" or label not in DS4_LEGACY:
        return label
    state["calib_label"] = DS4_LEGACY[label]
    return state["calib_label"]


def effective_label(cfg: dict, state: dict) -> str | None:
    """The item's label under the configured policy, migrating a legacy label without writing state."""
    label = state.get("calib_label")
    if policy(cfg) == "ds4" and label in DS4_LEGACY:
        return DS4_LEGACY[label]
    return label


def policy_tag(cfg: dict) -> str:
    """Recorded on every run: the policy and the task limits it ran under (a run under another tag is stale)."""
    return (f"{policy(cfg)}:{agent_hours(cfg):g}h:{task_cpus(cfg)}c:{task_memory_mb(cfg)}m")


def task_limits(pkg: Path) -> dict | None:
    """Agent time limit and resources of a packaged task (task.toml), None if unreadable."""
    try:
        t = tomllib.loads((Path(pkg) / "task.toml").read_text())
        return dict(agent_sec=float(t["agent"]["timeout_sec"]), cpus=int(t["environment"]["cpus"]),
                    memory_mb=int(t["environment"].get("memory_mb") or 0))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def wanted_limits(cfg: dict) -> dict:
    """The agent time limit and resources the next package will carry (package.task_* / the official standard)."""
    return dict(agent_sec=float(agent_hours(cfg) * 3600), cpus=task_cpus(cfg), memory_mb=task_memory_mb(cfg))


def frontier_role_identity(cfg: dict, who: str) -> dict:
    """Verifier identity bound to every frontier calibration run (model, agent harness, effort)."""
    c = cfg["calib"]
    agent = (c.get("neon_agent") or "antigravity-cli") if who == "neon" else (c.get("teacher_agent") or c["harness"])
    return dict(model=role_model(c, who), agent=agent, effort=agent_effort(cfg, who))


def identity_runs(runs: list[dict], sha: str | None, epoch: int | None) -> list[dict]:
    """Runs bound to one exact (pkg_sha, epoch) calibration identity (shared across S9, S9R, and S10)."""
    if not sha or epoch is None:
        return []
    return [r for r in runs if (r.get("pkg_sha"), r.get("epoch")) == (sha, epoch)
            or (r.get("rescored_pkg_sha"), r.get("rescored_epoch")) == (sha, epoch)]


def current_runs(runs: list[dict], cfg: dict) -> list[dict]:
    """The runs the wave policy counts: launched under the active policy on a package with the configured limits
    (and, under calib.policy = 'frontier', matching the configured verifier model / agent / effort identity).
    Earlier runs (another rule, a 2 h / 2-CPU package, another verifier) stay in runs.json and their job dirs are
    kept, but do not count."""
    want = wanted_limits(cfg)
    pol = policy(cfg)
    base = [r for r in runs if r.get("policy") == pol and r.get("limits") == want
            and not r.get("obsolete_probe_job")]
    if pol != "frontier":
        return base
    ident = {w: frontier_role_identity(cfg, w) for w in ("neon", "teacher")}
    out = []
    for r in base:
        who = r.get("who")
        if who not in ident:
            continue
        want_id = ident[who]
        if r.get("model") != want_id["model"]:
            continue
        if r.get("verifier_identity") != want_id:
            continue
        out.append(r)
    return out


def ds4_counts(runs: list[dict], cfg: dict) -> dict:
    """Decisive student / teacher runs of the ds4 rule (the first N of each role), with pass counts."""
    c = cfg["calib"]
    real = [r for r in decisive_runs(current_runs(runs, cfg), cfg) if r.get("outcome") is not None]
    n_s, n_t = int(c.get("ds4_student_runs", 4)), int(c.get("ds4_teacher_runs", 2))
    glm = [r for r in real if r["who"] == "glm"][:n_s]
    tea = [r for r in real if r["who"] == "teacher"][:n_t]
    return dict(n_s=n_s, n_t=n_t, glm=glm, tea=tea, ds_pass=sum(r["outcome"] == "pass" for r in glm),
                opus_pass=sum(r["outcome"] == "pass" for r in tea),
                opus_timeouts=sum(1 for r in tea if is_timeout(r)))


def prior_easy_unchanged(state: dict, all_runs: list[dict], pkg_runs: list[dict], cfg: dict) -> bool:
    """True under ds4 (when calib.ds4_skip_prior_easy is enabled) if the item's latest S9 label was label:easy
    under the same student model and no task-modifying or operator-reset step (S5G, S8, hardening, manual_reset)
    happened since, and no decisive ds4 run has already completed on the current package."""
    c = cfg["calib"]
    if policy(cfg) != "ds4" or not c.get("ds4_skip_prior_easy", False):
        return False
    if state.get("harden_active") or state.get("harden_pending"):
        return False
    # Never override real ds4 evidence that already landed on the current package
    if any(r.get("outcome") is not None for r in decisive_runs(current_runs(pkg_runs, cfg), cfg)):
        return False
    # If student runs are recorded, require the latest completed student run to match the configured student model
    want_model = c.get("student_model")
    glm_done = [r for r in _by_ingest(all_runs) if r.get("who") == "glm" and r.get("outcome") in ("pass", "fail")]
    if want_model and glm_done and glm_done[-1].get("model") and glm_done[-1].get("model") != want_model:
        return False
    hist = state.get("history") or []
    last_label_idx, last_label = None, None
    for idx, h in enumerate(hist):
        rsn = str(h.get("reason") or "")
        if h.get("stage") == "S9" and h.get("result") in ("goto", "dropped", "done", "ok") and rsn.startswith("label:"):
            last_label_idx, last_label = idx, rsn
    if last_label_idx is None or not last_label.startswith("label:easy"):
        return False
    for h in hist[last_label_idx + 1:]:
        if h.get("stage") in ("S5G", "S8", "S9b") or h.get("to") in ("S5G", "S8", "S9b"):
            return False
        if h.get("result") in ("harden", "variant", "manual_reset") or "hardening" in str(h.get("reason") or "").lower():
            return False
    return True


def ds4_plan(runs: list[dict], cfg: dict) -> tuple[str, str | None, int]:
    """("run", who, k): launch k more runs of who (k counts runs already pending); ("wait", None, 0): the needed
    runs are pending; ("label", label, 0)."""
    c = cfg["calib"]
    try:
        cnt = ds4_counts(runs, cfg)
    except _Park as e:
        return "label", str(e), 0
    runs = current_runs(runs, cfg)
    pend = [r for r in runs if r.get("outcome") is None]
    ready = _ds4_ready(cnt, c)
    # An infra park of the current wave decides nothing when the decisive runs already fix the label: a passing
    # student among four failed launches still makes the item easy, and one live run may still change the count.
    park = None if ready else ds4_infra_park(runs, cfg)
    if park:
        return ("wait", None, 0) if pend else ("label", park, 0)
    if ready:
        return "label", _ds4_label(cnt, c), 0
    if len(cnt["glm"]) < cnt["n_s"]:
        done_s = len(cnt["glm"])
        pend_s = sum(1 for r in pend if r.get("who") == "glm")
        batch = c.get("ds4_student_batch_size")
        if batch is not None:
            b = int(batch)
            # Staged batch boundary: keep the current logical batch (of size `b`) closed until all its
            # students settle, so early-stop on 2/2 passes never prematurely launches student #3/#4.
            target = min(cnt["n_s"], ((done_s // b) + 1) * b)
            k = target - done_s - pend_s
        else:
            k = cnt["n_s"] - done_s - pend_s
        return ("run", "glm", k) if k > 0 else ("wait", None, 0)
    if cnt["ds_pass"] >= cnt["n_s"]:
        return "label", "easy", 0
    if len(cnt["tea"]) < cnt["n_t"]:
        if not c.get("teacher_available", True):
            return "label", "parked:teacher_unavailable", 0
        pend_t = sum(1 for r in pend if r.get("who") == "teacher")
        if cnt["ds_pass"] < int(c.get("ds4_medium_min", 2)) and c.get("ds4_teacher_early_stop", False):
            # Launch one teacher run at a time; a single pass immediately fixes the label to "hard".
            k = max(0, 1 - pend_t)
        else:
            k = cnt["n_t"] - len(cnt["tea"]) - pend_t
        return ("run", "teacher", k) if k > 0 else ("wait", None, 0)
    return "label", _ds4_label(cnt, c), 0


def _ds4_early_medium(cnt: dict, c: dict) -> bool:
    return (not c.get("ds4_keep_medium", True)
            and bool(c.get("ds4_student_early_stop", False))
            and cnt["ds_pass"] >= int(c.get("ds4_medium_min", 2)))


def _ds4_ready(cnt: dict, c: dict | None = None) -> bool:
    """The decisive runs already fix the label (no further run can change it): every needed student and (unless
    skipped on medium or early-stopped on a passing teacher) every needed teacher run has an outcome."""
    c = c or {}
    if _ds4_early_medium(cnt, c):
        return True
    if len(cnt["glm"]) < cnt["n_s"]:
        return False
    if cnt["ds_pass"] >= cnt["n_s"]:
        return True
    is_medium = cnt["ds_pass"] >= int(c.get("ds4_medium_min", 2))
    if is_medium and (not c.get("ds4_teacher_on_medium", True) or not c.get("ds4_keep_medium", True)):
        return True
    if not is_medium and c.get("ds4_teacher_early_stop", False) and cnt["opus_pass"] >= 1:
        return True
    return len(cnt["tea"]) >= cnt["n_t"]


def _ds4_label(cnt: dict, c: dict) -> str:
    if cnt["ds_pass"] >= cnt["n_s"]:
        return "easy"
    if cnt["ds_pass"] >= int(c.get("ds4_medium_min", 2)):
        return "medium"
    if c.get("ds4_drop_teacher_all_pass", False) and cnt["opus_pass"] >= cnt["n_t"]:
        return "teacher_easy"
    return "hard" if cnt["opus_pass"] else "frontier"


def next_wave(runs: list[dict]) -> int:
    """The launch wave number for the runs about to start: one more than the highest wave recorded.  Runs launched
    together share it, so the infra rule reads a parallel batch as one attempt (ds4_infra_park)."""
    return max((int(r.get("wave") or 0) for r in runs), default=0) + 1


def ds4_flags(runs: list[dict], cfg: dict, label: str) -> list[str]:
    """Review hints: a medium task no teacher run solved (DeepSeek can, Opus cannot: check the grader); frontier
    teacher runs that ended on the time limit."""
    try:
        cnt = ds4_counts(runs, cfg)
    except _Park:
        return []
    return _ds4_flags(cnt, label)


def ds4_summary(cnt: dict, cfg: dict, label: str) -> dict:
    return dict(ds_pass=cnt["ds_pass"], ds_n=len(cnt["glm"]), opus_pass=cnt["opus_pass"],
                opus_n=len(cnt["tea"]), policy=policy_tag(cfg), flags=_ds4_flags(cnt, label))


def _ds4_flags(cnt, label):
    flags = []
    if label == "medium" and cnt["tea"] and not cnt["opus_pass"]:
        flags.append(f"opus_0of{len(cnt['tea'])}")
    if cnt["opus_timeouts"]:
        flags.append(f"opus_timeouts_{cnt['opus_timeouts']}")
    return flags


# ------------------------------------------------------------------ calib.policy = "frontier" (Gemini 4 Neon + Opus 5.5)
# Direct frontier verification without DeepSeek pre-screen: each configured stage in calib.frontier_order
# ("neon", "teacher" / alias "opus") must stay <= 50% pass rate (passes <= target // 2).
# - Fast-screen: frontier_neon_runs = 1 (0/1 passes, 1/1 drops immediately as neon_easy).
# - Official pass@4: runs = 4 with frontier_expand_on_three = true (0-2/4 passes; 3/4 expands to 8 requiring <= 4/8;
#   4/4 or >= 5/8 drops immediately as neon_easy / opus_easy).
def frontier_stages(cfg: dict) -> list[tuple[str, int, int | None]]:
    """Ordered active stages [(who, base_runs, batch_size)] for calib.policy = 'frontier'."""
    c = cfg["calib"]
    out = []
    seen = set()
    for raw in c.get("frontier_order") or ["neon", "teacher"]:
        who = "teacher" if raw == "opus" else raw
        if who in seen or who not in ("neon", "teacher"):
            continue
        seen.add(who)
        n = int(c.get("frontier_neon_runs", 1) if who == "neon" else c.get("frontier_opus_runs", 4))
        b = c.get("frontier_neon_batch_size") if who == "neon" else c.get("frontier_opus_batch_size")
        if n > 0:
            out.append((who, n, int(b) if b is not None else None))
    return out


def _frontier_stage_eval(active_who: list[dict], n_base: int, c: dict) -> dict:
    """Evaluate one frontier role's non-infra runs (in attempt order, INCLUDING pending runs so an unresolved
    earlier attempt can never be bypassed by a later completion after a target reduction) against the
    <= 50% (3/4 -> expand to 8) rule."""
    can_expand = bool(c.get("frontier_expand_on_three", True)) and n_base == 4
    exp_n = int(c.get("frontier_expand_runs", 8))
    ordered = sorted(active_who, key=lambda r: int(r.get("n") or 0))
    prefix_base = ordered[:n_base]
    settled_base = [r for r in prefix_base if r.get("outcome") is not None]
    pass_base = sum(r["outcome"] == "pass" for r in settled_base)
    expanded = can_expand and len(settled_base) >= 4 and pass_base == 3
    target = exp_n if expanded else n_base
    max_pass = target // 2
    prefix = ordered[:target]
    counted = [r for r in prefix if r.get("outcome") is not None]
    done = len(counted)
    passes = sum(r["outcome"] == "pass" for r in counted)
    # Guaranteed easy even if every pending run inside `prefix` fails (order-independent):
    # - expanded (target=exp_n): > max_pass passes inside `prefix` cannot stay <= 50%
    # - expandable n=4: 4 passes inside `prefix_base` drops directly without expanding
    # - non-expandable: passes > target // 2 inside `prefix` cannot stay <= 50%
    if expanded:
        guaranteed_easy = passes > max_pass
    elif can_expand:
        guaranteed_easy = pass_base >= 4
    else:
        guaranteed_easy = passes > max_pass
    early_stop = bool(c.get("frontier_early_stop", True))
    easy = guaranteed_easy and (early_stop or done >= target)
    passed_gate = (done >= target) and not easy and (passes <= max_pass)
    return dict(runs=counted, done=done, passes=passes, target=target, max_pass=max_pass,
                expanded=expanded, easy=easy, passed_gate=passed_gate,
                timeouts=sum(1 for r in counted if is_timeout(r)))


def frontier_counts(runs: list[dict], cfg: dict) -> dict:
    c = cfg["calib"]
    cur = current_runs(runs, cfg)
    decisive_settled = [r for r in decisive_runs([r for r in cur if r.get("outcome") is not None], cfg)]
    pending = [r for r in cur if r.get("outcome") is None]
    # Combine decisive settled runs with unresolved pending runs (excluding infra) so attempt-order prefix checks
    # never let a later completion bypass an earlier pending attempt.
    active = decisive_settled + pending
    stages = frontier_stages(cfg)
    by_who = {}
    for who, n_base, _ in stages:
        by_who[who] = _frontier_stage_eval([r for r in active if r.get("who") == who], n_base, c)
    neon = by_who.get("neon") or dict(runs=[], done=0, passes=0, target=0, max_pass=0, expanded=False,
                                      easy=False, passed_gate=True, timeouts=0)
    tea = by_who.get("teacher") or dict(runs=[], done=0, passes=0, target=0, max_pass=0, expanded=False,
                                        easy=False, passed_gate=True, timeouts=0)
    return dict(stages=stages, by_who=by_who,
                neon=neon["runs"], tea=tea["runs"],
                neon_pass=neon["passes"], neon_n=neon["done"], neon_target=neon["target"],
                neon_timeouts=neon["timeouts"], neon_expanded=neon["expanded"],
                opus_pass=tea["passes"], opus_n=tea["done"], opus_target=tea["target"],
                opus_timeouts=tea["timeouts"], opus_expanded=tea["expanded"])


def frontier_plan(runs: list[dict], cfg: dict) -> tuple[str, str | None, int]:
    """("run", who, k) | ("wait", None, 0) | ("label", label, 0) for calib.policy = 'frontier'."""
    c = cfg["calib"]
    try:
        cnt = frontier_counts(runs, cfg)
    except _Park as e:
        return "label", str(e), 0
    cur = current_runs(runs, cfg)
    stages = cnt["stages"]
    if not stages:
        return "label", "parked:frontier_no_stages", 0
    active_whos = {who for who, _, _ in stages}
    active_cur = [r for r in cur if r.get("who") in active_whos]
    pend = [r for r in active_cur if r.get("outcome") is None]
    # Check if an earlier stage already settled as easy (drop immediately without running later stages)
    decided_label = None
    for who, _, _ in stages:
        ev = cnt["by_who"][who]
        if ev["easy"]:
            decided_label = "neon_easy" if who == "neon" else "opus_easy"
            break
        if not ev["passed_gate"]:
            break
    else:
        total_pass = sum(cnt["by_who"][who]["passes"] for who, _, _ in stages)
        decided_label = "hard" if total_pass > 0 else "frontier"
    park = None if decided_label else ds4_infra_park(active_cur, cfg)
    if park:
        return ("wait", None, 0) if pend else ("label", park, 0)
    if decided_label:
        return "label", decided_label, 0
    for who, _, batch in stages:
        ev = cnt["by_who"][who]
        if ev["passed_gate"]:
            continue
        if who == "teacher" and not c.get("teacher_available", True):
            return "label", "parked:teacher_unavailable", 0
        if who == "neon" and not c.get("neon_available", True):
            return "label", "parked:neon_unavailable", 0
        done = ev["done"]
        target = ev["target"]
        pend_w = sum(1 for r in pend if r.get("who") == who)
        if batch is not None:
            wave_target = min(target, ((done // batch) + 1) * batch)
            k = wave_target - done - pend_w
        else:
            k = target - done - pend_w
        return ("run", who, k) if k > 0 else ("wait", None, 0)
    return "wait", None, 0


def frontier_summary(cnt: dict, cfg: dict, label: str) -> dict:
    flags = []
    if cnt["neon_timeouts"]:
        flags.append(f"neon_timeouts_{cnt['neon_timeouts']}")
    if cnt["opus_timeouts"]:
        flags.append(f"opus_timeouts_{cnt['opus_timeouts']}")
    if cnt["neon_expanded"]:
        flags.append(f"neon_expanded_{cnt['neon_target']}")
    if cnt["opus_expanded"]:
        flags.append(f"opus_expanded_{cnt['opus_target']}")
    return dict(neon_pass=cnt["neon_pass"], neon_n=cnt["neon_n"],
                opus_pass=cnt["opus_pass"], opus_n=cnt["opus_n"],
                policy=policy_tag(cfg), flags=flags)


def frontier_cohort_signature(runs: list[dict], cfg: dict, label: str) -> dict:
    """Canonical signature of a decisive frontier calibration decision + exact counted runs cohort, bound to
    S9R review jobs and verdicts so a review for one decision/cohort cannot be reused after a config change."""
    cnt = frontier_counts(runs, cfg)
    counted = cnt["neon"] + cnt["tea"]
    return dict(
        label=label,
        runs=[dict(who=r.get("who"), job_name=r.get("job_name"), outcome=r.get("outcome"),
                   result_type=r.get("result_type")) for r in counted],
    )


def wave_plan(runs: list[dict], cfg: dict) -> tuple[str, str | None, int]:
    return frontier_plan(runs, cfg) if policy(cfg) == "frontier" else ds4_plan(runs, cfg)


def wave_counts(runs: list[dict], cfg: dict) -> dict:
    return frontier_counts(runs, cfg) if policy(cfg) == "frontier" else ds4_counts(runs, cfg)


def wave_summary(cnt: dict, cfg: dict, label: str) -> dict:
    return frontier_summary(cnt, cfg, label) if policy(cfg) == "frontier" else ds4_summary(cnt, cfg, label)


def _sequential_rule(glm, tea, c, hardened):
    if not glm:
        return "run", "glm"
    need = int(c.get("hardened_min_student_runs", 1) or 1) if hardened else 1
    if glm[0]["outcome"] == "fail" and need > 1:
        if any(g["outcome"] == "pass" for g in glm):
            return "label", "unstable"          # the student solved the hardened version once: GLM 1/2
        if len(glm) < need:
            return "run", "glm"                 # (also when a teacher run already exists: the label waits)
    if glm[0]["outcome"] == "fail":
        if any(t["outcome"] == "pass" for t in tea):
            return "label", "hard"
        if len(tea) < c["teacher_runs_max"]:
            if not c.get("teacher_available", True):
                return "label", "parked:teacher_unavailable"
            return "run", "teacher"
        if c.get("frontier", True) and tea and not any(is_timeout(t) for t in tea):
            return "label", "frontier"
        return "label", "parked:teacher_failed"
    # GLM#1 passed: more student runs until one fails (-> "unstable": the student solves it only sometimes; the
    # library tiers it medium by its pass rate) or calib.student_runs_on_first_pass decisive runs all passed (-> easy)
    q = c.get("quick_pass_minutes")
    if len(glm) == 1 and q and glm[0].get("minutes") is not None and glm[0]["minutes"] < q:
        return "label", "easy"
    if any(g["outcome"] == "fail" for g in glm[1:]):
        return "label", "unstable"
    if len(glm) < max(2, int(c.get("student_runs_on_first_pass", 2) or 2)):
        return "run", "glm"
    return "label", "easy"


def prepared_dir(cfg: dict, who: str = "glm") -> str | None:
    """calib.prepared_tasks_dir (teacher: calib.teacher_prepared_tasks_dir if set; "" = use pkg/ directly)."""
    return role(cfg["calib"], who, "prepared_tasks_dir") or None


def task_path(cfg: dict, item_dir: Path, who: str = "glm") -> Path:
    """Task folder the job runs: the sandbox-prepared copy (docker_image pointing at a registered template) when
    calib.prepared_tasks_dir has one for this item, else the item's own pkg/ (local Docker backends)."""
    d = prepared_dir(cfg, who)
    if d and (Path(d) / item_dir.name / "task.toml").exists():
        return Path(d) / item_dir.name
    return item_dir / "pkg"


def _prepare_receipt(path: Path) -> dict:
    try:
        prev = read_json(path, {})
    except (OSError, ValueError):
        return {}
    return prev if isinstance(prev, dict) else {}


def _prepared_inputs(root: Path) -> dict:
    """Contents the hook must preserve, including the effective verifier timeout."""
    import hashlib
    with (root / "task.toml").open("rb") as stream:
        verifier = tomllib.load(stream).get("verifier", {})
    if not isinstance(verifier, dict):
        raise ValueError("invalid [verifier] table")
    timeout = verifier.get("timeout_sec")
    if timeout is not None and type(timeout) not in (int, float):
        raise ValueError("invalid [verifier].timeout_sec")
    contents = {"verifier.timeout_sec": timeout}
    data = official.data_path(root)
    if data.parent.is_symlink():
        raise ValueError("cannot verify a linked environment")
    digests = public_digests(data) if data.exists() or data.is_symlink() else {}
    provenance = read_json(official.provenance_path(root), {}) or {}
    if (digests != provenance.get("public_digests", digests)
            or sorted(digests) != sorted(provenance.get("public_manifest", digests))):
        raise ValueError("public data differs from the source manifest")
    contents["public_digests"] = digests
    for name in ("instruction.md", "tests", "solution"):
        base = root / name
        for path in (base, *base.rglob("*")):
            rel = path.relative_to(root)
            if path.is_symlink():
                raise OSError(f"cannot verify a symlink in the copied task: {rel}")
            if path.is_dir():
                contents[rel] = None
            elif path.is_file():
                with path.open("rb") as stream:
                    contents[rel] = hashlib.file_digest(stream, "sha256").digest()
            elif path.exists():
                raise OSError(f"cannot verify a non-regular file in the copied task: {rel}")
    return contents


def _inputs_match(pkg: Path, out: Path, binding: dict) -> bool:
    source, copied = _prepared_inputs(pkg), _prepared_inputs(out)
    if not official.is_official(pkg):
        return source == copied
    if not official.is_official(out):
        return False
    with (out / "task.toml").open("rb") as stream:
        env = tomllib.load(stream)["verifier"].get("environment", {})
    if not isinstance(env, dict) or not isinstance(binding, dict):
        return False
    if not binding:
        with (pkg / "task.toml").open("rb") as stream:
            original = tomllib.load(stream)["verifier"].get("environment", {})
        return source == copied and original == env

    recipe = Path("tests/Dockerfile")
    stub = (out / recipe).read_bytes().decode()
    image = binding.get("registered_image")
    if (not isinstance(image, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/@:-]*", image)
            or env.get("docker_image") != image
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[a-f0-9]{64}", str(binding.get("built_image")))
            or not isinstance(binding.get("template_id"), str) or not binding["template_id"]
            or binding.get("context_sha256") != context_sha256(pkg / "tests", official_build=True)
            or binding.get("stub_sha256") != copied[recipe].hex()):
        return False
    comments = []
    for line in (pkg / recipe).read_text().splitlines():
        if not line.startswith("#"):
            break
        comments.append(line + "\n")
    prefix = "".join(comments) + f"FROM {image}\n"
    resources = f"# Sandbox template: {env.get('cpus')} CPU, {env.get('memory_mb')} MB"
    if (type(env.get("cpus")) not in (int, float) or type(env.get("memory_mb")) is not int
            or not re.fullmatch(re.escape(prefix) + r"(?:WORKDIR [^\s\r\n][^\r\n]*\n)?"
                                + re.escape(resources) + r"(?:, revision [1-9][0-9]*)?\n", stub)):
        return False
    del source[recipe], copied[recipe]
    return source == copied


def _prepared_matches(receipt: dict, out: Path, pkg: Path, recp: Path) -> bool:
    """The caller checks the source hash and OCI receipt. Upgrade a matching pre-hash receipt in place."""
    if not (receipt.get("ok") and receipt.get("out") == str(out) and (out / "task.toml").is_file()):
        return False
    try:
        digest = pkg_sha(out)
        if "prepared_sha" in receipt and receipt["prepared_sha"] != digest:
            return False
        if not _inputs_match(pkg, out, receipt.get("verifier_template", {})):
            return False
    except (OSError, ValueError):
        return False
    if "prepared_sha" not in receipt:
        receipt["prepared_sha"] = digest
        write_json(recp, receipt)
    return True


def ensure_prepared(cfg: dict, item_dir: Path, who: str = "glm", force: bool = False) -> dict:
    """Environment-preparation hook (calib.prepare_command): build the run-ready copy of pkg/ that a remote
    backend needs (image + registered template, task.toml pointing at it) at <prepared_tasks_dir>/<item_id>.

    The command is a template run with bash in calib.prepare_cwd (default: the role's harbor_root); placeholders
    {item_id} {pkg} {out} {who} are shell-quoted, and the same values are in the environment as TBSGEN_ITEM_ID /
    TBSGEN_PKG / TBSGEN_PREPARED_DIR / TBSGEN_WHO.  It must leave <out>/task.toml.  The outcome is recorded in
    calib/prepare.json with source and prepared hashes and the resolved output path. A successful copy is reused
    while all three match. A failed preparation for the same source and destination is not retried automatically (force=True, i.e. `tbsgen calib prepare`, retries)."""
    import subprocess
    c = cfg["calib"]
    cmd, d = c.get("prepare_command"), prepared_dir(cfg, who)
    if not d:
        return dict(ok=True, skipped="no prepared_tasks_dir")
    if not cmd:
        epoch = read_json(item_dir / "state.json", {}).get("calib_epoch", 0)
        why = stale_prepared(cfg, item_dir, who, epoch)
        return dict(ok=not why and (Path(d) / item_dir.name / "task.toml").is_file(),
                    skipped="no prepare_command", error=why)
    out = (Path(d) / item_dir.name).resolve()          # the hook runs in another cwd
    pkg = item_dir / "pkg"
    sha = pkg_sha(pkg)
    recp = item_dir / "calib" / f"prepare-{who}.json" if who != "glm" else item_dir / "calib" / "prepare.json"
    prev = _prepare_receipt(recp)
    image = None if official.is_official(pkg) else taskimage.package_identity(item_dir)
    if prev.get("pkg_sha") == sha and prev.get("out") == str(out) and not force:
        if (not image or _push_matches(item_dir, prev)) and _prepared_matches(prev, out, pkg, recp):
            return dict(prev, reused=True)
        if not prev.get("ok") and not (official.is_official(pkg) and prev.get("rc") == 0
                                       and "verifier_receipt_version" not in prev):
            return dict(prev, reused=True)          # same pkg failed before: needs `tbsgen calib prepare`
    vals = dict(item_id=item_dir.name, pkg=str(pkg.resolve()), out=str(out), who=who)
    line = cmd.format(**{k: shlex.quote(v) for k, v in vals.items()})
    cwd = c.get("prepare_cwd") or role(c, who, "harbor_root") or str(item_dir)
    log = item_dir / "calib" / ("prepare.log" if who == "glm" else f"prepare-{who}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TBSGEN_ITEM_ID=vals["item_id"], TBSGEN_PKG=vals["pkg"], TBSGEN_PREPARED_DIR=vals["out"],
               TBSGEN_WHO=who)
    for key in ("TBSGEN_IMAGE_OCI", "TBSGEN_IMAGE_TAG", "TBSGEN_IMAGE_DIGEST"):
        env.pop(key, None)
    t0 = time.time()
    try:
        if image:
            # a package in the pipeline layout reuses the verified image's OCI base; an official package is
            # self-contained (public base + pinned stack), so there is nothing to publish
            env["TBSGEN_PKG_SHA"] = sha
            env.update(taskimage.publish(cfg, item_dir))
        with log.open("w") as fh:
            r = subprocess.run(["bash", "-c", line], cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                               timeout=float(c.get("prepare_timeout_s") or 3600))
        rc, err = r.returncode, None
    except Exception as e:  # noqa: BLE001  (timeout, missing cwd ...)
        rc, err = None, f"{type(e).__name__}: {e}"
    ok = rc == 0 and (out / "task.toml").is_file()
    if ok:
        try:
            prepared_sha = pkg_sha(out)
            binding = _prepare_receipt(out / "verifier-template.json") if official.is_official(pkg) else {}
            if not _inputs_match(pkg, out, binding):
                ok, err = False, ("prepared verifier.timeout_sec, instruction.md, tests/ or solution/ "
                                  "differs from the source package")
        except (OSError, ValueError) as exc:
            ok, err = False, f"could not verify prepared copy: {exc}"
    if not ok and err is None:
        tail = log.read_text(errors="replace")[-300:] if log.exists() else ""
        err = f"exit {rc}" + ("" if (out / "task.toml").exists() else f"; no {out}/task.toml") + f": {tail}"
    res = dict(ok=ok, pkg_sha=sha, out=str(out), rc=rc, error=err, sec=round(time.time() - t0, 1), ts=time.time(),
               log=str(log))
    if official.is_official(pkg):
        res["verifier_receipt_version"] = 1
    if ok:
        res["prepared_sha"] = prepared_sha
        if binding:
            res["verifier_template"] = binding
    if ok and image:
        res["published_digest"] = env.get("TBSGEN_IMAGE_DIGEST")
        if not _push_matches(item_dir, res):
            res.update(ok=False, error="prepare_command did not record the verified OCI digest for this package")
    write_json(recp, res)
    return res


def _ref(import_path: str | None, builtin_key: str, builtin: str) -> dict:
    """Harbor agent/environment reference: custom import path if configured, else the built-in by name/type."""
    return {"import_path": import_path} if import_path else {builtin_key: builtin}


def agent_effort(cfg: dict, who: str) -> str | None:
    """Agent --effort of an S9 role: student (glm) calib.student_effort, teacher calib.teacher_effort,
    neon calib.neon_effort (None = default from model name), review review.effort (None = the teacher's)."""
    c = cfg["calib"]
    if who == "glm":
        return c.get("student_effort") or "max"
    if who == "neon":
        return c.get("neon_effort")
    if who == "review":
        return (cfg.get("review") or {}).get("effort") or c.get("teacher_effort") or "high"
    return c.get("teacher_effort") or "high"


def apply_current_effort(cfg: dict, who: str, conf: dict) -> bool:
    """An unsent job config prepared before an effort change takes the current effort.  True if changed."""
    changed = False
    effort = agent_effort(cfg, who)
    for a in conf.get("agents") or []:
        kw = a.get("kwargs")
        if isinstance(kw, dict) and "reasoning_effort" in kw:
            if effort is None:
                kw.pop("reasoning_effort", None)
                changed = True
            elif kw["reasoning_effort"] != effort:
                kw["reasoning_effort"] = effort
                changed = True
        elif effort is not None and who == "neon":
            a.setdefault("kwargs", {})["reasoning_effort"] = effort
            changed = True
    return changed


def job_config(cfg: dict, pkg: Path, who: str, job_name: str) -> dict:
    c = cfg["calib"]
    if who == "glm":
        agent = {**_ref(c.get("student_agent"), "name", c["harness"]), "model_name": c["student_model"],
                 "kwargs": {"version": c["cc_version"], "reasoning_effort": agent_effort(cfg, who)},
                 "env": dict(AGENT_ENV)}
    elif who == "neon":
        kw = {}
        if c.get("neon_binary_path"):
            kw["binary_path"] = str(c["neon_binary_path"])
        if c.get("neon_effort"):
            kw["reasoning_effort"] = str(c["neon_effort"])
        agent = {**_ref(c.get("neon_agent"), "name", "antigravity-cli"), "model_name": c["neon_model"],
                 **({"kwargs": kw} if kw else {})}
    else:
        agent = {**_ref(c.get("teacher_agent"), "name", c["harness"]), "model_name": c["teacher_model"],
                 "kwargs": {"version": c["cc_version"], "reasoning_effort": agent_effort(cfg, who),
                            "thinking_display": "summarized"},
                 "env": dict(AGENT_ENV)}
    hosts = [str(h) for h in role(c, who, "agent_allowed_hosts") or []]
    if hosts:
        agent["extra_allowed_hosts"] = hosts            # the model endpoint during the agent phase only
    return {"job_name": job_name, "jobs_dir": c["jobs_dir"], "n_attempts": 1, "n_concurrent_trials": 1,
            "timeout_multiplier": 1.0, "agent_timeout_multiplier": 1.0,
            "retry": {"max_retries": 2, "include_exceptions": ["AgentSetupTimeoutError", "EnvironmentStartTimeoutError",
                                                              "NetworkConnectionError"]},
            "environment": {**_ref(role(c, who, "environment"), "type", "docker"), "delete": True},
            "verifier": {"disable": False},
            "agents": [agent], "tasks": [{"path": str(pkg.resolve())}]}


def agent_network(task: Path) -> tuple[str, list[str]]:
    """Network mode + hosts of the agent phase as Harbor resolves them from the task's own task.toml: [agent]
    overrides [environment]; a missing task.toml or table means "public"."""
    import tomllib
    try:
        t = tomllib.loads((task / "task.toml").read_text())
    except (OSError, ValueError):
        return "public", []
    env, ag = t.get("environment") or {}, t.get("agent") or {}
    src = ag if ag.get("network_mode") else env
    return str(src.get("network_mode") or "public"), [str(h) for h in src.get("allowed_hosts") or []]


def network_problem(cfg: dict, task: Path, conf: dict) -> str | None:
    """Why an agent that calls a model could not run this job: the task's agent phase is offline, or an allowlist
    that names no host while the job config adds none (the model endpoint would be unreachable)."""
    mode, hosts = agent_network(task)
    extra = [h for a in conf.get("agents") or [] for h in a.get("extra_allowed_hosts") or []]
    if mode == "no-network":
        return f"{task}/task.toml: the agent phase is offline (no-network); an agent that calls a model cannot run"
    if mode == "allowlist" and not hosts and not extra:
        return (f"{task}/task.toml: the agent phase is an allowlist without hosts: set calib.agent_allowed_hosts to "
                "the model endpoint host(s), or add --allow-agent-host to the command")
    return None


def job_name_for(item_dir: Path, who: str, n: int, epoch: int = 0) -> str:
    """Stable per (item, who, attempt, calibration epoch): a re-run after a crash finds the same job instead of
    starting another.  epoch > 0 = recalibration after an S9R review revision (the archived epoch's job dirs keep
    their names)."""
    return f"tbsgen-{item_dir.name}-{who}{n}" + (f"-e{epoch}" if epoch else "")


def manual_command(item_dir, job, attempt, config_path=None):
    argv = ["tbsgen", "calib", "launch", "--item", item_dir.name, "--job", job, "--attempt", str(attempt),
            "--run", str(item_dir.resolve().parent.parent)]
    if config_path:
        argv.extend(["--config", config_path])
    return shlex.join(argv)


def migrate_manual_commands(store, config_path, *, deadline=None):
    """Upgrade pending commands on startup, including budget-paused items that never reach a worker."""
    def legacy(rec):
        return (rec.get("state") in ("intent", "reserved") and rec.get("outcome") is None
                and rec.get("command") and not rec["command"].startswith("tbsgen calib launch "))

    for directory in ("calib", "review"):
        for path in (store.root / "items").glob(f"*/{directory}/runs.json"):
            if not any(legacy(rec) for rec in read_json(path, [])):
                continue
            it = store.item(path.parent.parent.name)
            with item_lock(it, deadline=deadline):
                # Another worker may have settled the intent or appended a run since the scan.
                runs = read_json(path, [])
                pending = [rec for rec in runs if legacy(rec)]
                for rec in pending:
                    if config_path and not rec.get("config_path"):
                        rec["config_path"] = config_path
                    rec["legacy_command"] = rec["command"]
                    rec["command"] = manual_command(it.dir, rec["job_name"], rec.get("attempt", rec["n"]),
                                                    rec.get("config_path"))
                if pending:
                    write_json(path, runs, pool_index=it.pool_index)


def new_permit(run_dir):
    permit = run_dir.resolve() / f".launch-permit-{uuid.uuid4().hex}"
    permit.touch(exist_ok=False)
    return str(permit)


def prepare(cfg: dict, item_dir: Path, who: str, n: int, epoch: int = 0) -> dict:
    """Intent record for attempt n (no side effects outside item_dir).  Persist it BEFORE reserve/launch."""
    c = cfg["calib"]
    job_name = job_name_for(item_dir, who, n, epoch)
    conf = job_config(cfg, task_path(cfg, item_dir, who), who, job_name)
    p = item_dir / "calib" / f"{job_name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(conf, indent=1))
    p = p.resolve()
    launcher = role_launcher(c, who)
    model = role_model(c, who)
    root = role(c, who, "harbor_root")
    command = manual_command(item_dir, job_name, n, cfg.get("config_path"))
    rec = dict(who=who, n=n, item=item_dir.name, model=model, job_name=job_name, config=str(p),
               command=command, state="intent", submitted=False, remote_route=is_remote_launcher(c, launcher),
               ts=time.time(), job_dir=str(Path(c["jobs_dir"]) / job_name), task=conf["tasks"][0]["path"],
               outcome=None, epoch=epoch, policy=policy(cfg), limits=task_limits(Path(conf["tasks"][0]["path"])))
    if policy(cfg) == "frontier" and who in ("neon", "teacher"):
        rec["verifier_identity"] = frontier_role_identity(cfg, who)
    if is_wave_policy(cfg):
        copied = Path(rec["task"]).resolve() != (item_dir / "pkg").resolve()
        why = stale_prepared(cfg, item_dir, who, epoch) if copied else None
        if why:
            rec["blocked"] = why
        else:
            rec["pkg_sha"] = pkg_sha(item_dir / "pkg")
    if cfg.get("config_path"):
        rec["config_path"] = cfg["config_path"]
    if _unprepared(cfg, who, rec["task"]):
        # remote sandbox backends cannot build a Dockerfile: a missing prepared template means the run would die
        # at environment start (e2e-iter1: FileUploadException, no model use) -> do not launch
        rec["blocked"] = "no prepared sandbox template for this item"
    why = network_problem(cfg, Path(rec["task"]), conf)
    if why:
        # an automatic launch would only burn a sandbox; a printed command is for a human, who can add the host
        rec["blocked" if c.get("allow_submit") else "warning"] = why
    if c.get("allow_submit") and not (launcher and root):
        lkey = "student_launcher" if who == "glm" else ("neon_launcher" if who == "neon" else "teacher_launcher")
        rec["blocked"] = (f"calib.allow_submit needs calib.harbor_root and calib.{lkey}"
                          " (or set allow_submit=false and run the printed command yourself)")
    return rec


def _unprepared(cfg: dict, who: str, task: str) -> bool:
    d = prepared_dir(cfg, who)
    return bool(d) and not Path(task).resolve().is_relative_to(Path(d).resolve())


def _push_matches(item_dir, prepared):
    push = read_json(item_dir / "calib/image-push.json", {})
    return bool(prepared.get("published_digest") and push.get("digest") == prepared["published_digest"]
                and push.get("pkg_sha") == prepared.get("pkg_sha"))


def stale_prepared(cfg: dict, item_dir: Path, who: str, epoch: int) -> str | None:
    """After a review revision (epoch > 0) a prepared copy must be one made from the current pkg/ (recorded by
    ensure_prepared with the pkg hash); a copy prepared by hand before the revision would calibrate the old task."""
    directory = prepared_dir(cfg, who)
    if not directory:
        return None
    out = (Path(directory) / item_dir.name).resolve()
    pkg = item_dir / "pkg"
    # a package in the official layout is self-contained (public base + pinned stack): no verified image to push
    image = None if official.is_official(pkg) else taskimage.package_identity(item_dir)
    recp = item_dir / "calib" / ("prepare.json" if who == "glm" else f"prepare-{who}.json")
    prev = _prepare_receipt(recp)
    if (not epoch and not image and not cfg["calib"].get("prepare_command") and not recp.exists()
            and not read_json(item_dir / "state.json", {}).get("require_prepared_receipt")):
        if is_wave_policy(cfg):
            tag = "DS4" if policy(cfg) == "ds4" else policy(cfg)
            try:
                matches = (out / "task.toml").is_file() and context_sha256(pkg) == context_sha256(out)
            except (ValueError, OSError) as exc:
                return f"cannot verify manual prepared {tag} task: {exc}"
            if not matches:
                return f"manual prepared {tag} task differs from the current package"
        return None
    if image and not _push_matches(item_dir, prev):
        return "prepared task has no matching verified OCI digest; run calib prepare"
    if prev.get("pkg_sha") == pkg_sha(pkg) and _prepared_matches(prev, out, pkg, recp):
        return None
    return (f"the prepared {who} copy may predate the current package (no calib/{recp.name} for the current pkg/): "
            "set calib.prepare_command so S9 can rebuild it, or retry the configured hook with `tbsgen calib prepare --item ID`")


def _config_verifier_identity(conf: dict) -> dict:
    agents = conf.get("agents") or [{}]
    a = agents[0] if isinstance(agents[0], dict) else {}
    kw = a.get("kwargs") if isinstance(a.get("kwargs"), dict) else {}
    return dict(model=a.get("model_name"), agent=a.get("import_path") or a.get("name"),
                effort=kw.get("reasoning_effort"))


def check_frontier_config(rec: dict, conf: dict, *, partial: bool = False) -> None:
    """Validate that a frontier Harbor config (pre-launch or completed job) matches the intent's persisted
    verifier_identity (exact single agent, single task, n_attempts == 1, matching model / agent / reasoning_effort).

    Harbor serializes ``job_dir/config.json`` with ``exclude_defaults=True``, omitting ``n_attempts`` when it equals
    Harbor's default ``1`` (consistent with ``configured_trial_set`` reading ``config.get("n_attempts", 1)``).
    An explicit non-1 value (including ``None``, ``0``, ``2``, ``True``) is still rejected.
    """
    if rec.get("policy") != "frontier" or not isinstance(rec.get("verifier_identity"), dict):
        return
    agents = conf.get("agents")
    tasks = conf.get("tasks")
    n_attempts = conf.get("n_attempts", 1)
    if not partial:
        if type(n_attempts) is not int or n_attempts != 1:
            raise ValueError(f"job identity mismatch: frontier requires n_attempts == 1, got {n_attempts!r}")
        if not isinstance(agents, list) or len(agents) != 1 or not isinstance(agents[0], dict):
            raise ValueError("job identity mismatch: frontier requires exactly one agent")
        if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], dict):
            raise ValueError("job identity mismatch: frontier requires exactly one task")
    else:
        if "n_attempts" in conf and conf["n_attempts"] is not None and (
            type(conf["n_attempts"]) is not int or conf["n_attempts"] != 1
        ):
            raise ValueError(f"job identity mismatch: frontier requires n_attempts == 1, got {conf['n_attempts']!r}")
        if not isinstance(agents, list) or not agents or not isinstance(agents[0], dict):
            return
    got = _config_verifier_identity(conf)
    want = rec["verifier_identity"]
    for key in ("model", "agent", "effort"):
        if partial and got.get(key) is None:
            continue
        if got.get(key) != want.get(key):
            raise ValueError(f"job verifier identity mismatch: job {got} vs pending run {want}")


def bind_launch_task(cfg, item_dir, rec, conf):
    """Bind an unsent attempt to the verified prepared path, including after a destination change."""
    current = task_path(cfg, item_dir, rec["who"]).resolve()
    if _unprepared(cfg, rec["who"], str(current)):
        return "no prepared sandbox template for this item"
    why = stale_prepared(cfg, item_dir, rec["who"], int(rec.get("epoch") or 0))
    if why:
        return why
    tasks = conf.get("tasks") or []
    # A crash can leave the config pointing at the verified destination before runs.json is saved.
    if len(tasks) != 1 or tasks[0].get("path") not in (rec["task"], str(current)):
        return "job config names a different task; prepare the current task before launch"
    try:
        check_frontier_config(rec, conf)
    except ValueError as e:
        return str(e)
    if tasks[0]["path"] != str(current):
        tasks[0]["path"] = str(current)
        write_json(Path(rec["config"]), conf)
    rec["task"] = str(current)
    if rec.get("policy") in ("ds4", "frontier") and not rec.get("pkg_sha"):
        rec["pkg_sha"] = pkg_sha(item_dir / "pkg")
    return None


def remote_alias(job_dir: Path, *, if_missing=None) -> dict:
    """Marker a remote launcher leaves in the local job dir (tbsgen-remote.json: host, local_task, remote_task,
    remote_job_dir): the job ran on another host from a synced copy of the task, so Harbor's config.json names the
    remote path.  ingest() accepts that path only when the marker maps it to the run's own local task."""
    try:
        m = json.loads((Path(job_dir) / "tbsgen-remote.json").read_text())
    except FileNotFoundError:
        return if_missing or {}
    except (OSError, ValueError):
        return {}
    return m if isinstance(m, dict) else {}


def task_matches(job_dir: Path, job_task: str | None, want_task: str | None, *, marker=None) -> bool:
    if job_task == want_task:
        return True
    m = remote_alias(job_dir) if marker is None else marker
    return bool(m) and m.get("remote_task") == job_task and m.get("local_task") == want_task


def is_remote_launcher(settings: dict, launcher: str | None) -> bool:
    """Classify the effective launcher before submission. An explicit list replaces the default."""
    if not launcher:
        return False
    name = Path(launcher).name
    names = settings.get("remote_launchers")
    return name != "harbor" if names is None else any(name == Path(entry).name for entry in names)


def marker_paths(rec):
    if rec.get("job_dir"):
        yield Path(rec["job_dir"]) / "tbsgen-remote.json"
    for directory in run_marker_dirs(rec):
        yield directory / "tbsgen-remote.json"
        if rec.get("job_name"):
            yield directory / (Path(rec["job_name"]).name + ".remote.json")


def run_marker_dirs(rec):
    if rec.get("run_dir"):
        yield Path(rec["run_dir"])
    if rec.get("config"):
        yield Path(rec["config"]).parent


def archive_run_marker(rec):
    """Keep the resolved attempt's evidence when the stage directory is reused for another job."""
    for directory in run_marker_dirs(rec):
        marker = directory / "tbsgen-remote.json"
        if marker.is_file() and directory != Path(rec["job_dir"]):
            marker.replace(directory / (Path(rec["job_name"]).name + ".remote.json"))


def remember_remote_marker(rec: dict) -> bool:
    """Keep the launcher's local identity mapping across replacement of the synced directory."""
    if rec.get("remote_marker"):
        return False
    changed = False
    for path in marker_paths(rec):
        marker = _load(path)
        if isinstance(marker, dict) and marker != rec.get("remote_marker"):
            rec.update(remote_route=True, remote_marker=marker)
            changed = True
            if marker:
                break
    return changed


def has_remote_marker(rec: dict) -> bool:
    return any(path.is_file() for path in marker_paths(rec))


def remote_job(rec: dict, ledger=None) -> bool:
    """A remote launcher is configured on intents too. Only protect a possible submission."""
    if rec.get("state") == "remote_unknown" or rec.get("remote_marker") is not None or has_remote_marker(rec):
        return True
    if not rec.get("remote_route"):
        return False
    if (rec.get("launch_attempted") or rec.get("state") == "launched"
            or rec.get("job_dir") and Path(rec["job_dir"]).is_dir()
            or rec.get("log") and Path(rec["log"]).is_file()):
        return True
    stage = rec.get("ledger_stage", "S9")
    return ledger is not None and ledger.job_was_sent(
        rec["item"], stage, reservation_key(rec, rec["item"], stage), rec.get("ledger_call"))


def job_started(rec: dict) -> bool:
    """Local evidence of a possible launch. A route alone is also present on a fresh intent."""
    jd = Path(rec["job_dir"])
    return (rec.get("state") == "remote_unknown" or has_remote_marker(rec)
            or jd.is_dir()
            or bool(rec.get("log") and Path(rec["log"]).exists()))


def _attempted_local_reservation(rec):
    return rec.get("state") == "reserved" and bool(rec.get("launch_attempted"))


def pending_launcher(rec: dict, ledger=None, *, include_attempted=False) -> bool:
    return rec.get("outcome") is None and (rec.get("state", "launched") == "launched"
                                           or include_attempted and _attempted_local_reservation(rec)
                                           or remote_job(rec, ledger))


def check_job_identity(jd, rec, *, review=False, marker=None, partial=False):
    conf = read_json(jd / "config.json", {})
    agents = conf.get("agents", [{}])
    if partial and agents is None:
        agents = [{}]
    if not isinstance(agents, list) or not all(isinstance(agent, dict) for agent in agents):
        raise ValueError("job identity mismatch: agents must be a list of objects")
    agents = agents or [{}]
    tasks = conf.get("tasks") or [{}]
    if review and (len(agents) != 1 or len(tasks) != 1):
        raise ValueError("job identity mismatch: review requires one recorded model and task")
    ident = dict(job_name=conf.get("job_name"), model=agents[0].get("model_name"), task=tasks[0].get("path"))
    want = dict(job_name=rec["job_name"],
                model=rec.get("model", None if review else ident["model"]),
                task=rec.get("task", None if review else ident["task"]))
    if marker is None:
        marker = remote_alias(jd, if_missing=rec.get("remote_marker"))
    if task_matches(jd, ident["task"], want["task"], marker=marker):
        ident["task"] = want["task"]                  # a remote launcher's synced copy of the run's own task
    if any(got != want[key] for key, got in ident.items() if not partial or got is not None):
        raise ValueError(f"job identity mismatch: job {ident} vs pending run {want}")
    if not review:
        check_frontier_config(rec, conf, partial=partial)


def restore_remote_marker(jd, rec, remote_task, *, review, partial):
    path = jd / "tbsgen-remote.json"
    remember_remote_marker(rec)
    local = remote_alias(jd)
    marker = local or rec.get("remote_marker")
    if remote_task:
        if marker and marker.get("remote_task") != remote_task:
            raise ValueError("--remote-task conflicts with the recorded marker")
        marker = marker or dict(local_task=rec["task"], remote_task=remote_task)
    if marker is not None and (not path.exists() or marker != local):
        if (jd / "config.json").exists():
            check_job_identity(jd, rec, review=review, marker=marker, partial=partial)
        write_json(path, marker)
        rec["remote_marker"] = marker


def reservation_key(rec, item, stage):
    if stage in ("S4c", "S5G"):
        return rec.get("reservation_key") or json.dumps([item, stage, rec["job_name"]])
    attempt = rec.get("attempt", rec.get("n", 1))
    return rec.get("reservation_key") or json.dumps([item, stage, rec["job_name"], attempt])


def bind_started_call(cfg, rec, ledger, cost=None):
    stage = rec.get("ledger_stage", "S9")
    rec["ledger_call"] = ledger.adopt_started_job(
        rec["model"], stage, rec["item"], rec["job_name"], reservation_key(rec, rec["item"], stage),
        float(rec.get("est_usd", cfg["calib"]["est_usd_per_run"])), cost, rec.get("ledger_call"))


def adopt_started(cfg, rec, ledger, save):
    """Recover an existing Harbor job with its original identity and without a new submission."""
    if remote_job(rec, ledger):
        reconcile_remote(cfg, rec, ledger, save)
        return rec
    if ledger is not None:
        stage = rec.get("ledger_stage", "S9")
        jd = Path(rec["job_dir"])
        cost = None
        if read_json(jd / "result.json", {}).get("finished_at"):
            check_job_identity(jd, rec, review=stage == "S9R")
            cost = job_cost(collect(jd, rec["model"], cfg["models"].get("prices", {})))
        if not rec.get("ledger_call"):
            bind_started_call(cfg, rec, ledger, cost)
        elif cost is not None:
            usd, kind, usage = cost
            ledger.settle(rec["ledger_call"], usd, kind=kind, usage=usage)
    rec.update(state="launched", submitted=True, recovered=True)
    save(rec)
    return rec


def launch_deadline(c, attempted):
    return attempted + float(c.get("launch_grace_s", 60))


def permit_command(rec: dict, run_dir: Path, command: str) -> str:
    """Give this send its own single-use name, including when the same job is retried."""
    permit = rec.get("launch_permit") or new_permit(run_dir)
    rec["launch_permit"] = permit
    claim = shlex.join(["python3", "-c", "import os,sys; os.rename(sys.argv[1], sys.argv[2])",
                        str(permit), str(permit) + ".claimed"])
    return f"{claim} || exit 97\n{command}"


def reconcile_launch(c, rec, exists, now):
    """Race the launcher for its permit. A repeated recovery observes the same winner."""
    if remote_job(rec):
        return True
    permit = rec.get("launch_permit")
    if permit:
        try:
            os.rename(permit, permit + ".revoked")
            return False
        except FileNotFoundError:
            if Path(permit + ".claimed").is_file():
                if exists():
                    return True
                alive = session_alive(c, rec)
                return True if exists() or remote_job(rec) else alive
            if Path(permit + ".revoked").is_file():
                return False
    # Older launches had no fence. Keep their session/job checks and grace period.
    if exists():
        return True
    attempt = rec.get("launch_attempted")
    if attempt is None:
        return False
    after = rec.get("confirm_launch_after", launch_deadline(c, attempt))
    alive = session_alive(c, rec)
    if alive or exists():  # the client may have created the job during has-session
        return True
    return None if now < after else alive


def launch_evidence(c: dict, rec: dict) -> bool | None:
    """Revoke an outstanding permit or recognize its claim, falling back to legacy launch evidence."""
    if not rec.get("launch_attempted") and rec.get("state") in ("intent", "reserved"):
        return job_started(rec)
    return reconcile_launch(c, rec, lambda: job_started(rec), time.time())


def _fail_launch(rec, ledger, save, error):
    if ledger is not None:
        stage = rec.get("ledger_stage", "S9")
        rec["ledger_call"] = ledger.cancel_unstarted_job(
            rec["item"], stage, reservation_key(rec, rec["item"], stage), rec.get("ledger_call"), "not_launched", error)
    rec.pop("confirm_launch_after", None)
    rec.update(state="launch_failed", outcome="infra", result_type="infra", cost_usd=0.0,
               cost_kind="not_launched", error=error)
    save(rec)
    return rec


def bind_reservation(rec, ledger):
    """Recover the ledger key even if the process died before saving the reservation id."""
    stage = rec.get("ledger_stage", "S9")
    attempt = rec.get("attempt", rec.get("n", 1))
    key = rec.get("reservation_key") or json.dumps([rec["item"], stage, rec["job_name"], attempt])
    if not rec.get("ledger_call") and not rec.get("reservation_key") and "ts" in rec:
        ledger.adopt_legacy_agent_call(key, rec["item"], stage, rec["model"], rec["ts"])
    rec["reservation_key"] = key


def check_review_agent(cfg, rec, conf):
    if rec["who"] != "review" or cfg["budget"].get("item_review_usd_cap") is None:
        return
    from .config import review_agent_supports_budget
    from .models import ModelError
    agents = conf.get("agents") or []
    if len(agents) != 1 or not review_agent_supports_budget(agents[0].get("import_path"), agents[0].get("name")):
        raise ModelError("config", "prepared review agent cannot enforce --max-budget-usd")
    # the agent budget is per Harbor trial: a capped review must resolve to exactly one task (no datasets)
    if conf.get("datasets") or len(conf.get("tasks") or []) != 1:
        raise ModelError("config", "capped review must run exactly one task (no datasets)")


def apply_review_budget(cfg, rec, ledger, call, conf):
    if rec["who"] == "review" and cfg["budget"].get("item_review_usd_cap") is not None:
        allowance = ledger.review_job_allowance(rec["item"], rec["ledger_stage"], call)
        conf["agents"][0]["kwargs"]["max_budget_usd"] = str(allowance - float(cfg["review"].get("preflight_usd", 0.01)))
        conf["retry"]["max_retries"] = 0
        # the agent budget is per Harbor trial: a capped review runs exactly one attempt and one trial
        conf["n_attempts"] = 1
        conf["n_concurrent_trials"] = 1
        write_json(Path(rec["config"]), conf)


def review_launcher_argv(cfg, rec, ledger, argv):
    if rec["who"] != "review" or cfg["budget"].get("item_review_usd_cap") is None:
        return argv
    return [sys.executable, "-I", str(Path(__file__).with_name("review_preflight.py").resolve()),
            str(ledger.path.resolve()), str(rec["ledger_call"]), str(cfg["review"].get("preflight_usd", 0.01)), *argv]


def launch(cfg: dict, rec: dict, ledger, save, *, started=None) -> dict:
    """intent -> reserved -> launched.  `save(rec)` persists the run record; it is called after every step so a
    crash at any point is recoverable. Resume submits an unsent intent, or reconciles its launch permit."""
    c = cfg["calib"]

    launcher = rec.get("launcher_script") or role_launcher(c, rec["who"])
    rec.setdefault("remote_route", is_remote_launcher(c, launcher))

    def reserve_job(send=False):
        if ledger is None:
            return None
        bind_reservation(rec, ledger)
        stage = rec.get("ledger_stage", "S9")
        call = ledger.reserve_job(rec, save, rec["model"], stage, rec["item"], float(c["est_usd_per_run"]),
                                  send=send)
        if send:
            apply_review_budget(cfg, rec, ledger, call, conf)
        return call

    if remote_job(rec, ledger):
        return adopt_started(cfg, rec, ledger, save)
    if rec["state"] not in ("intent", "reserved", "cancelled_unstarted"):
        return rec
    if started is None:
        started = launch_evidence(c, rec)
    if started is None:
        return rec
    if started:
        return adopt_started(cfg, rec, ledger, save)
    if rec.get("launch_attempted"):
        return _fail_launch(rec, ledger, save, rec.get("launch_uncertain") or "launch did not start")
    # Preserve the persisted job identity, model and route. Only an unstarted calibration
    # job may switch to the run-ready copy of this same item.
    try:
        conf = json.loads(Path(rec["config"]).read_text())
    except (OSError, ValueError) as e:
        rec["blocked"] = f"job config {rec['config']} unreadable ({type(e).__name__}); run prepare again"
        save(rec)
        return rec
    check_review_agent(cfg, rec, conf)
    item_dir = Path(rec["config"]).parent.parent
    if rec["who"] == "review":
        from .review import bind_launch_snapshot
        why = bind_launch_snapshot(item_dir, rec, conf)
    else:
        why = bind_launch_task(cfg, item_dir, rec, conf)
    if why:
        rec["blocked"] = why
        save(rec)
        return rec
    if rec["state"] in ("intent", "cancelled_unstarted"):
        hosts = [str(h) for h in role(c, rec["who"], "agent_allowed_hosts") or []]
        for a in conf.get("agents") or []:
            if hosts:
                a["extra_allowed_hosts"] = hosts
            else:
                a.pop("extra_allowed_hosts", None)
        apply_current_effort(cfg, rec["who"], conf)
        check_frontier_config(rec, conf)
        tmp = Path(rec["config"] + ".tmp")
        tmp.write_text(json.dumps(conf, indent=1))
        os.replace(tmp, rec["config"])                     # atomic: an interrupted write leaves the old config
        why = network_problem(cfg, Path(rec["task"]), conf)
        if why:
            rec["blocked"] = why
            save(rec)
            return rec
        rec.pop("blocked", None)
        rec["ledger_call"] = reserve_job()
        rec["state"] = "reserved"
        save(rec)
    # Reserved attempts may predate a config change. Check their own config before sending.
    why = network_problem(cfg, Path(rec["task"]), conf)
    if why:
        return _fail_launch(rec, ledger, save, f"not launched: {why}")
    return _start_launcher(cfg, rec, ledger, save, reserve_job)


def _start_launcher(cfg, rec, ledger, save, reserve_job):
    import subprocess

    c = cfg["calib"]
    item_dir = Path(rec["config"]).parent.parent
    log = item_dir / "calib" / (rec["job_name"] + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    launcher = rec.get("launcher_script") or role_launcher(c, rec["who"])
    root = rec.get("launcher_root") or role(c, rec["who"], "harbor_root")
    if not (launcher and root):
        err = "no launcher / harbor_root for this role"
        if remote_job(rec):
            reconcile_remote(cfg, rec, ledger, save)
            return rec
        if ledger is not None and rec.get("ledger_call"):
            ledger.settle(rec["ledger_call"], 0.0, status="error", kind="not_launched", note=f"launch failed: {err}")
        rec.update(state="launch_failed", outcome="infra", result_type="infra", cost_usd=0.0, cost_kind="not_launched", error=err)
        save(rec)
        return rec
    # the launcher's exit status is written next to the log, so a launcher that dies at once is visible
    if not rec.get("launch_permit"):
        rec["launch_permit"] = new_permit(Path(rec["config"]).parent)
    rec.update(log=str(log), tmux=rec.get("tmux") or rec["job_name"][-60:], launch_attempted=time.time(),
               launcher_script=launcher, launcher_root=root, remote_route=is_remote_launcher(c, launcher))
    if Path(str(log) + ".exit").exists():
        Path(str(log) + ".exit").unlink()                  # a previous attempt's exit status
    save(rec)
    call = reserve_job(send=True)
    if call != rec.get("ledger_call"):  # an unsent reservation rolled into a new budget day
        rec["ledger_call"] = call
    save(rec)
    argv = review_launcher_argv(cfg, rec, ledger, [f"./{launcher}", "run", rec["config"]])
    inner = (f"cd {shlex.quote(root)} && env -u PYTHONPATH -u VIRTUAL_ENV {shlex.join(argv)} "
             f"> {shlex.quote(str(log))} 2>&1; echo $? > {shlex.quote(str(log) + '.exit')}")
    inner = permit_command(rec, Path(rec["config"]).parent, inner)
    try:
        r = subprocess.run([c.get("tmux_bin", "tmux"), "new-session", "-d", "-s", rec["tmux"],
                            "bash", "-lc", inner], capture_output=True, text=True, timeout=60)
        err = None if r.returncode == 0 else f"tmux rc={r.returncode}: {r.stderr[-300:]}"
    except (subprocess.TimeoutExpired, OSError) as exc:
        err = str(exc)
    if err:
        if remote_job(rec):
            reconcile_remote(cfg, rec, ledger, save)
            return rec
        started = launch_evidence(c, rec)
        if started is False:
            return _fail_launch(rec, ledger, save, err)
        rec.update(launch_uncertain=err[:300])
        if started is None:
            save(rec)
            return rec
    remember_remote_marker(rec)
    rec.pop("confirm_launch_after", None)
    rec.update(state="launched", submitted=True, tmux=rec["job_name"][-60:])
    save(rec)
    return rec


# the build-host runner writes "relay preflight http=<code>" and exits 3 before starting Harbor when the model relay
# is down; the launcher copies that log tail and "<job>: harbor exit 3" into the job's own launcher log
_PREFLIGHT_FAIL = re.compile(r"relay preflight http=(?!200\b)\d+\s*$", re.M)


def relay_preflight_refused(rec: dict) -> bool:
    """Explicit evidence that this job never reached Harbor because the model relay refused the preflight: the
    job's OWN launcher log (not a shared one), its exit status 3, the non-200 preflight line and "harbor exit 3".
    Such a job ran no model, so it is neither an attempt nor an infrastructure failure of the task: the stage waits
    calib.preflight_retry_s and launches again, without using up a retry (an outage only delays the work)."""
    if remote_job(rec):
        return False
    log = Path(str(rec.get("log", "")))
    if not rec.get("job_name") or not log.name.startswith(str(rec["job_name"])) or not log.exists():
        return False
    if rec.get("job_dir") and (Path(rec["job_dir"]) / "config.json").exists():
        return False                    # Harbor created the job: it may have run, whatever the launcher log says
    try:
        code = Path(str(log) + ".exit").read_text().strip()
        text = log.read_text(errors="replace")
    except OSError:
        return False
    return code == "3" and bool(_PREFLIGHT_FAIL.search(text)) and "harbor exit 3" in text


def preflight_wait(cfg: dict, rec: dict | None) -> str | None:
    """While the last job was refused by the relay preflight less than calib.preflight_retry_s ago: the reason to
    wait (None = launch now)."""
    if not rec or not rec.get("preflight_refused"):
        return None
    left = float(rec.get("refused_ts") or 0) + float(cfg["calib"].get("preflight_retry_s", 600)) - time.time()
    if left <= 0:
        return None
    return f"relay_down: preflight refused, retry after {time.strftime('%H:%M', time.localtime(time.time() + left))}"


DELIVERY_METRICS = "verifier/metrics.jsonl"


def _trial_reward(result):
    return ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")


def _s9_requires_metrics(result):
    return not result.get("exception_info") or _trial_reward(result) is not None


def _s9_complete(trial, result, contract):
    return not _s9_requires_metrics(result) or (trial / DELIVERY_METRICS).is_file()


def _s9r_complete(trial, result, contract):
    from .review import CURRENT_CONTRACT, JOURNAL_CONTRACTS, REPRO_JOURNAL, VERIFIED_VERDICT

    return (trial / VERIFIED_VERDICT).is_file() and (
        (contract or CURRENT_CONTRACT) not in JOURNAL_CONTRACTS or (trial / REPRO_JOURNAL).is_file())


CompletenessRule = Callable[[Path, dict, str | None], bool]
_COMPLETENESS_RULES: dict[str, CompletenessRule] = {"S9": _s9_complete, "S9R": _s9r_complete}


def register_completeness(stage: str, fn: CompletenessRule) -> None:
    """Register fn(trial_dir, result_json, contract) for this stage before reconciling jobs."""
    _COMPLETENESS_RULES[stage] = fn


def remote_trial_set(jd: Path, stage: str, *, contract=None) -> tuple[list[Path], bool]:
    """Unregistered stages require only a readable trial result. All stages check the configured trial count."""
    rule = _COMPLETENESS_RULES.get(stage)
    return configured_trial_set(
        jd, lambda trial, result: rule is None or rule(trial, result, contract))


def configured_trial_set(jd, has_outputs):
    """Match readable trial results and their stage outputs to the configured number of trials."""
    trials = sorted(p for p in jd.glob("*") if p.is_dir())
    complete = [p for p in trials if isinstance(result := _load(p / "result.json"), dict)
                and has_outputs(p, result)]
    config = _load(jd / "config.json")
    if not isinstance(config, dict):
        return complete, False
    tasks, agents = config.get("tasks"), config.get("agents")
    attempts = config.get("n_attempts", 1)
    if (not isinstance(tasks, list) or not tasks or not isinstance(agents, list) or not agents
            or type(attempts) is not int or attempts < 1):
        return complete, False
    expected = len(tasks) * len(agents) * attempts
    return complete, len(complete) >= expected and len(complete) == len(trials)


def complete_remote_trials(jd: Path, stage: str, *, contract=None) -> bool:
    _, complete = remote_trial_set(jd, stage, contract=contract)
    return complete


def _remote_results_ready(cfg, rec, final=False):
    stage = rec.get("ledger_stage")
    if stage in ("S4c", "S5G"):
        from .codeagent import complete_remote_agent
        return complete_remote_agent(cfg, rec, final=final)
    from . import review
    jd = Path(rec["job_dir"])
    contract = review.job_contract(rec)
    if stage == "S9R" and not final:
        trials, complete = remote_trial_set(jd, stage, contract=contract)
        try:
            return complete and review.remote_hash_problem(rec, trials) != review.LAUNCHER_NO_HASH
        except (FileNotFoundError, ValueError):
            return False  # the sync replaced a trial result since the completeness check
    return complete_remote_trials(jd, stage or "S9", contract=contract)


def remote_end_evidence(c: dict, rec: dict) -> str | None:
    """Positive local evidence that a remote job's launcher has ended.

    "finished"    -- the launcher wrote its exit status (after its final sync) at least calib.stale_remote_grace_s
                     ago AND Harbor wrote a finished result.json (the caller still requires a complete trial set).
    "not_started" -- the same exit status AND the job dir proves Harbor never created a job (no remote marker, no
                     config.json, no trial result.json, no result.json); safe to settle as a no-model job.
    None          -- no positive evidence.  A vanished tmux session without an exit status does not prove the
                     final sync completed, so it stays with the operator (calib resolve-remote).
    """
    log = rec.get("log")
    exit_file = Path(log + ".exit") if log else None
    exited = bool(exit_file and exit_file.exists())
    if not exited or exit_file is None:
        return None
    try:
        if time.time() - exit_file.stat().st_mtime < float(c.get("stale_remote_grace_s", 300)):
            return None                      # the final sync may still be delivering files
    except OSError:
        return None
    jd = Path(rec["job_dir"])
    summary = _load(jd / "result.json")
    if exited and isinstance(summary, dict) and summary.get("finished_at"):
        # the launcher writes its exit status only after the final sync: the local copy is what it delivered
        return "finished"
    # A remote marker is the launcher's job identity: the local job dir is only a synced copy, so its absence
    # proves nothing.  Keep the operator path for those.
    if rec.get("remote_marker") is not None or has_remote_marker(rec) or (jd / "tbsgen-remote.json").exists():
        return None
    if not exited or isinstance(summary, dict):
        return None
    try:
        if (jd / "config.json").exists() or any(jd.glob("*/result.json")):
            return None
    except OSError:
        return None
    # the local copy is empty: only the launcher log can prove nothing ran (a failed copy-back after a real run
    # leaves the same empty directory, and must keep the operator path)
    from . import failclass
    if failclass.classify(jd, rec).kind == failclass.NO_MODEL_CALL:
        return "not_started"
    return None


def _settle_never_ran(cfg, rec, ledger, save):
    """A remote launcher ended and the job dir proves Harbor never ran: a zero-model job, not a park."""
    from . import failclass
    verdict = failclass.classify(Path(rec["job_dir"]), {**rec, "not_started": True})
    stage = rec.get("ledger_stage")
    rec.update(state="launch_failed", not_started=True, cost_usd=0.0, cost_kind="not_started",
               failure_class=failclass.NO_MODEL_CALL, error_signature=verdict.signature,
               error_signature_short=verdict.short,
               error="remote launcher ended; the job dir proves Harbor never ran")
    if stage not in ("S4c", "S5G"):
        # S9 / S9R run records must carry an outcome; next_action skips no_model_call runs in the infra streak
        rec.update(outcome="infra", result_type="infra", no_model_call=True)
    if ledger is not None and rec.get("ledger_call"):
        ledger.settle(rec["ledger_call"], 0.0, status="error", kind="not_started",
                      note="remote launcher ended; no Harbor job ran (no model call)")
    save(rec)
    return "not_started"


def reconcile_remote(cfg, rec, ledger, save):
    """Observe the original submission locally.

    An ambiguous remote_unknown still needs the operator.  When the launcher has demonstrably ended
    (remote_end_evidence), the job is reconciled instead: a finished job is ingested by the normal path, a
    job dir that proves Harbor never ran is settled as a zero-model job and retried.
    """
    jd = Path(rec["job_dir"])
    state = rec.get("state")
    remembered = remember_remote_marker(rec)
    if state == "remote_unknown":
        end = remote_end_evidence(cfg.get("calib") or {}, rec)
        if end == "finished" and _remote_results_ready(cfg, rec, final=True):
            action = "awaiting_ingest"
        elif end == "not_started":
            return _settle_never_ran(cfg, rec, ledger, save)
        else:
            action = "remote_unknown"
    else:
        rec.setdefault("tmux", rec["job_name"][-60:])
        exit_file = Path(rec["log"] + ".exit") if rec.get("log") else None
        end = remote_end_evidence(cfg.get("calib") or {}, rec)
        if end == "not_started":
            return _settle_never_ran(cfg, rec, ledger, save)
        alive = False
        if not (exit_file and exit_file.exists()):
            alive = session_alive(cfg["calib"], rec)
            if exit_file and exit_file.exists():  # final sync may have ended during the session probe
                alive = False
        summary = _load(jd / "result.json")
        ended = alive is False or isinstance(summary, dict) and summary.get("finished_at")
        # The launcher writes its exit status after the final sync; only then is a trial without outputs final.
        final_sync = bool(exit_file and exit_file.exists())
        if ended and _remote_results_ready(cfg, rec, final=final_sync):
            action = "awaiting_ingest"
        else:
            action = "waiting" if alive is True else "remote_unknown"
    remembered = remembered or remember_remote_marker(rec)
    new_state = "remote_unknown" if action == "remote_unknown" else "launched"
    if state != new_state or not rec.get("ledger_call"):
        if ledger is not None:
            bind_started_call(cfg, rec, ledger)
        rec.update(state=new_state, submitted=True)
        save(rec)
    elif remembered:
        save(rec)
    return action


def launcher_failed(rec: dict, c: dict | None = None) -> str | None:
    """Launcher exited without creating a Harbor job (bad cwd, missing script, key fetch failure ...), or its
    tmux session vanished without an exit status and without a job."""
    if remote_job(rec):
        return None  # reconcile_remote owns the remote launcher's exit protocol
    if rec.get("state") != "launched" and not _attempted_local_reservation(rec):
        return None
    ex = Path(rec.get("log", "") + ".exit")
    if ex.exists():
        if not remote_job(rec) and not (Path(rec["job_dir"]) / "result.json").exists():
            tail = Path(rec["log"]).read_text(errors="replace")[-300:] if Path(rec["log"]).exists() else ""
            return f"launcher exit {ex.read_text().strip()} without a job: {tail}"
    elif c is not None and not job_started(rec):
        if _attempted_local_reservation(rec):
            failed = launch_evidence(c, rec) is False
        elif rec.get("launch_permit"):
            failed = revoke_lost_session(c, rec)
        elif rec.get("launch_attempted"):
            failed = launch_evidence(c, rec) is False
        else:
            failed = session_alive(c, rec) is False
        if failed and not ex.exists() and not job_started(rec):
            return "launcher session gone without an exit status and without a job"
    return None


def revoke_lost_session(c, rec):
    """After tmux acknowledged, allow the live session to claim. Fence it before refunding a lost session."""
    permit = rec["launch_permit"]
    if Path(permit + ".revoked").is_file():
        return True
    if session_alive(c, rec) is not False:
        return False
    if Path(permit + ".claimed").is_file():
        return not job_started(rec)
    return launch_evidence(c, rec) is False


def session_alive(c: dict, rec: dict) -> bool | None:
    """Probe the manual wrapper or tmux session. None means its status cannot be determined."""
    import subprocess
    if pid := rec.get("manual_launcher_pid"):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return None
        return True
    name = rec.get("tmux")
    if not name:
        return None
    try:
        r = subprocess.run([c.get("tmux_bin", "tmux"), "has-session", "-t", f"={name}"], capture_output=True,
                           text=True, timeout=20)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode == 0:
        return True
    err = (r.stderr or "").lower()
    if "can't find session" in err or "no server running" in err:
        return False
    if "error connecting" in err and "no such file or directory" in err:
        return False                                    # no tmux server socket at all
    return None                                         # permission errors etc.: cannot tell


def launcher_died(rec: dict, c: dict | None = None) -> bool:
    """The job of a launched run will never finish: Harbor created it (result.json) but never wrote finished_at,
    and either the launcher exited (its .exit file, written after Harbor returns) or its tmux session is gone
    without an .exit (killed / reboot).  .exit and finished_at are re-read after the session check, so a job
    ending meanwhile is not taken for a dead one."""
    if remote_job(rec) or (rec.get("state") != "launched" and not _attempted_local_reservation(rec)):
        return False
    jr = Path(rec["job_dir"]) / "result.json"
    ex = Path(rec.get("log", "") + ".exit")
    if ex.exists():
        if not jr.exists():
            return False                                # launcher_failed() covers an exit without a job
        # Harbor writes finished_at before it returns and the .exit is written after: read finished_at only
        # after seeing .exit
        return not (_load(jr) or {}).get("finished_at")
    if c is None or not job_started(rec) or session_alive(c, rec) is not False:
        return False
    # session gone without an exit status (killed / reboot), job started (log/config) or not
    return not ex.exists() and not (_load(jr) or {}).get("finished_at") and launcher_failed(rec, c) is None


def actual_spend(ledger) -> float:
    """Settled spend the run-total gate compares with: reported costs and token-based estimates.  Runs whose cost
    is unknown (cost_kind "reservation": the reserved estimate stands in) are not counted as spent here; they
    still count at their reservation in Ledger.reserve()'s admission check."""
    with ledger._db() as db:
        return db.execute("SELECT COALESCE(SUM(usd),0) FROM calls WHERE real=1 AND status!='reserved' "
                          "AND COALESCE(cost_kind,'') != 'reservation'").fetchone()[0]


# ------------------------------------------------------------------ trial cost / tokens / result type
_TOK = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")


def trial_usage(trial: Path, r: dict | None = None) -> tuple[dict | None, str | None]:
    """Token usage of a trial's agent ({input_tokens (uncached), cache_read_input_tokens,
    cache_creation_input_tokens, output_tokens}) and where it came from, or (None, None).  Sources in order:
    Harbor's agent_result token counts (n_input_tokens includes cache reads), the ATIF trajectory's final_metrics,
    the Claude Code stream-json log (agent/claude-code.txt; per message id the largest usage)."""
    r = r if r is not None else _load(trial / "result.json")
    traj = (_load(trial / "agent" / "trajectory.json") or {}).get("final_metrics") or {}
    cw = int((traj.get("extra") or {}).get("total_cache_creation_input_tokens") or 0)
    ar = (r or {}).get("agent_result") or {}
    if ar.get("n_input_tokens") or ar.get("n_output_tokens"):
        n_in, n_c = int(ar.get("n_input_tokens") or 0), int(ar.get("n_cache_tokens") or 0)
        return dict(input_tokens=max(n_in - n_c - cw, 0), cache_read_input_tokens=n_c,
                    cache_creation_input_tokens=cw, output_tokens=int(ar.get("n_output_tokens") or 0)), "agent_result"
    if traj.get("total_prompt_tokens") or traj.get("total_completion_tokens"):
        n_in, n_c = int(traj.get("total_prompt_tokens") or 0), int(traj.get("total_cached_tokens") or 0)
        return dict(input_tokens=max(n_in - n_c - cw, 0), cache_read_input_tokens=n_c,
                    cache_creation_input_tokens=cw, output_tokens=int(traj.get("total_completion_tokens") or 0)), \
            "trajectory"
    f = trial / "agent" / "claude-code.txt"
    if f.exists():
        per: dict = {}
        with f.open(errors="replace") as fh:
            for line in fh:
                if '"usage"' not in line or '"assistant"' not in line:
                    continue
                try:
                    m = (json.loads(line).get("message") or {})
                except json.JSONDecodeError:
                    continue
                u = m.get("usage") or {}
                k = m.get("id") or id(m)
                old = per.get(k, {})
                per[k] = {t: max(int(old.get(t, 0)), int(u.get(t) or 0)) for t in _TOK}
        if per:
            return {t: sum(v[t] for v in per.values()) for t in _TOK}, "stream_json"
    return None, None


def trial_cost(trial: Path, model: str | None, prices: dict, r: dict | None = None) -> dict:
    """{cost_usd, cost_kind, cost_source, usage}.  cost_kind: "reported" (Harbor cost_usd), "tokens" (token usage
    x models.prices[model]: an estimate from real usage), "unknown" (no cost and no usable usage/price)."""
    r = r if r is not None else _load(trial / "result.json") or {}
    usage, src = trial_usage(trial, r)
    cost = ((r or {}).get("agent_result") or {}).get("cost_usd")
    from .budget import price_usd
    # Claude Code reports total_cost_usd for a non-Anthropic model at Anthropic list prices (costBasis "unknown"),
    # which can be several times the provider's actual charge.  A model whose prices entry sets prefer_tokens = true
    # is priced from its token usage even when Harbor reported a cost (the reported figure is kept as reported_usd).
    p = (prices.get(model) or prices.get(model.split(":")[0]) or {}) if model else {}
    # Only when the entry really carries rates and the usage really counts tokens: a flag-only entry or an all-zero
    # usage (e.g. a stream message with "usage": {}) must not turn a positive reported cost into $0.
    if (model and p.get("prefer_tokens") and "in" in p and "out" in p
            and usage and any(int(v or 0) > 0 for v in usage.values())):
        return dict(cost_usd=round(price_usd(prices, model, usage), 4), cost_kind="tokens", cost_source=src,
                    usage=usage, **({"reported_usd": float(cost)} if cost is not None else {}))
    if cost is not None:
        return dict(cost_usd=float(cost), cost_kind="reported", cost_source="harbor", usage=usage)
    if usage and model and (prices.get(model) or prices.get(model.split(":")[0])):
        return dict(cost_usd=round(price_usd(prices, model, usage), 4), cost_kind="tokens", cost_source=src,
                    usage=usage)
    return dict(cost_usd=None, cost_kind="unknown", cost_source=src,
                usage=usage, note=None if usage else "no token usage in the trial",
                **({"price_missing": model} if usage else {}))


def delivered(trial: Path, *, required=False) -> bool | None:
    """Did the agent leave its deliverable?  From the verifier's metrics.jsonl (tbsgen's _metrics.run_solution
    records `_solution_cli_run`): the entry file missing ("can't open file" / "No such file") = False; any other
    run = True; no record = None (unknown)."""
    try:
        lines = (trial / DELIVERY_METRICS).read_text(errors="replace").splitlines()
    except FileNotFoundError:
        if required:
            raise
        return None
    seen = None
    for line in lines:
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(o, dict) or o.get("name") != "_solution_cli_run" or o.get("lock_failed"):
            continue
        if "entry_exists" in o:                         # recorded by newer _metrics.run_solution
            seen = (seen or False) or bool(o["entry_exists"])
            continue
        err = str(o.get("stderr_tail") or "")
        # older records: only the interpreter failing to open the entry file itself (a helper the deliverable
        # runs that is missing does not count)
        entry = str(o.get("entry") or DEFAULT_ENTRY)
        missing = o.get("rc") not in (0, None) and f"can't open file '{entry}'" in err
        seen = (seen or False) or not missing
    return seen


def result_type(outcome: str, exc: str | None, deliv: bool | None) -> str:
    """pass / infra as the outcome; a failed run splits by timeout and deliverable (unknown counts as delivered:
    only a confirmed missing deliverable is "no_output")."""
    if outcome in ("pass", "infra"):
        return outcome
    if exc in TIMEOUT_EXC:
        return "timeout_no_output" if deliv is False else "timeout_with_output"
    return "fail_no_output" if deliv is False else "fail_delivered"


def _load(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


_AGY_STATUS_CODES = {
    "RESOURCE_EXHAUSTED": 429,
    "RATE_LIMIT_EXCEEDED": 429,
    "MODEL_CAPACITY_EXHAUSTED": 429,
    "UNAUTHENTICATED": 401,
    "PERMISSION_DENIED": 403,
    "UNAVAILABLE": 503,
    "INTERNAL": 500,
    "DEADLINE_EXCEEDED": 504,
}
_AGY_OK_STATUSES = {"OK", "SUCCESS", "SUCCEEDED", "COMPLETED", "COMPLETE", "DONE"}


def _agy_int_status(val) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        code = val
    elif isinstance(val, str) and val.strip().isdigit():
        code = int(val.strip())
    else:
        return None
    if code in (401, 402, 403, 429) or 500 <= code < 600:
        return code
    return None


def _has_nonempty_error(o: dict) -> bool:
    err = o.get("error")
    if isinstance(err, str):
        return bool(err.strip())
    if isinstance(err, dict):
        return bool(err)
    return False


def _terminal_status_failed(o: dict) -> bool:
    """Positive allowlist: a terminal event carrying a non-OK status/state/outcome string (e.g. 'failed',
    'error', 'aborted', 'crashed') must be treated as failed, never as a successful completion."""
    for k in ("status", "state", "outcome"):
        v = o.get(k)
        if isinstance(v, str) and v.strip():
            if v.strip().upper() not in _AGY_OK_STATUSES:
                return True
    return False


def _extract_agy_event_error(o: dict) -> tuple[int | None, str | None]:
    """Extract (http_status, message) purely from structured code/status fields on an Antigravity CLI JSON
    event or `AGY_ERROR: {...}` fatal marker (preserving nested `error` / `error.error` payloads)."""
    objs = [o]
    err = o.get("error")
    if isinstance(err, dict):
        objs.append(err)
        if isinstance(err.get("error"), dict):
            objs.append(err["error"])
    code = None
    status_tok = None
    parts = []
    for cur in objs:
        for k in ("code", "status", "status_code", "http_status", "api_error_status"):
            if code is None:
                code = _agy_int_status(cur.get(k))
        for k in ("code", "status", "reason", "type"):
            v = cur.get(k)
            if isinstance(v, str) and v.strip().upper() in _AGY_STATUS_CODES:
                status_tok = v.strip().upper()
                if code is None:
                    code = _AGY_STATUS_CODES[status_tok]
        for k in ("message", "short_error", "result", "detail"):
            v = cur.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
    if isinstance(err, str) and err.strip():
        parts.append(err.strip())
    if code is None:
        return None, None
    joined = " | ".join(dict.fromkeys(parts))
    summary = joined or status_tok or f"HTTP {code}"
    if status_tok and status_tok not in summary:
        summary = f"{status_tok}: {summary}"
    return code, summary[:200]


def _api_status(trial: Path) -> tuple[int | None, str | None]:
    f = trial / "agent" / "claude-code.txt"
    if f.exists():
        for line in reversed(f.read_text(errors="replace").splitlines()):
            if '"type"' in line:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(o, dict) or o.get("type") != "result":
                    continue
                message = (o.get("result") or "")[:200]
                marked = (o.get("is_error") or str(o.get("subtype", "")).startswith("error")
                          or re.match(r"^\s*(?:API\s*Error\b|rate[ _-]?limit exceeded\b)", message, re.I))
                return o.get("api_error_status"), message if marked else None
        return None, None
    # Antigravity CLI (Gemini 4 Neon via AgyOAuth): strictly structured classification only —
    # (1) structured JSON error/terminal events in antigravity-stream.jsonl, and
    # (2) complete structured `AGY_ERROR: {...}` fatal markers in antigravity-cli.err (without truncating
    #     long marker payloads).  No unstructured free-text stderr regexes (Harbor also records fatal
    #     provider exceptions in result.json exception_info -> INFRA_EXC).
    agy_err = trial / "agent" / "antigravity-cli.err"
    agy_stream = trial / "agent" / "antigravity-stream.jsonl"
    saw_terminal_ok = False
    terminal_err: tuple[int | None, str | None] = (None, None)
    if agy_stream.exists():
        for line in agy_stream.read_text(errors="replace").splitlines():
            if not line.strip().startswith("{"):
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(o, dict):
                continue
            ev = o.get("event") or o.get("type")
            if ev in ("tool_result", "tool_use"):
                continue
            terminal_ev = ev in ("result", "done", "complete", "completed", "final")
            explicit_err = (ev == "error" or bool(o.get("is_error")) or _has_nonempty_error(o)
                            or (terminal_ev and _terminal_status_failed(o)))
            if not explicit_err and not terminal_ev:
                continue
            code, msg = _extract_agy_event_error(o)
            if explicit_err or code is not None:
                # Any error or failed terminal status invalidates an earlier terminal success and preserves
                # earlier explicit provider failures so fatal stderr markers (AGY_ERROR) are never suppressed.
                saw_terminal_ok = False
                if code is not None:
                    terminal_err = (code, msg)
            elif terminal_ev:
                # An unambiguous process-completion success event supersedes earlier recovered retries.
                terminal_err = (None, None)
                saw_terminal_ok = True
    if terminal_err[0] is not None:
        return terminal_err
    if not saw_terminal_ok and agy_err.exists():
        # agy >= 1.2.6 writes complete single-line structured fatal markers to stderr:
        #   AGY_ERROR: {"short_error":"...","status":"RESOURCE_EXHAUSTED","retryable":true,...}
        # Scan complete lines without truncation so long detail fields never clip the marker JSON.
        try:
            with agy_err.open(errors="replace") as fh:
                last_marker: tuple[int | None, str | None] = (None, None)
                for line in fh:
                    if "AGY_ERROR:" not in line:
                        continue
                    m_agy = re.search(r"AGY_ERROR:\s*(\{.*\})\s*$", line)
                    if not m_agy:
                        continue
                    try:
                        payload = json.loads(m_agy[1])
                    except json.JSONDecodeError:
                        continue
                    if isinstance(payload, dict):
                        code, msg = _extract_agy_event_error(payload)
                        if code is not None:
                            last_marker = (code, msg)
                if last_marker[0] is not None:
                    return last_marker
        except OSError:
            pass
    return None, None


def classify_trial(trial: Path, model: str | None = None, prices: dict | None = None, *, require_metrics=False) -> dict:
    r = json.loads((trial / "result.json").read_text())
    ei = r.get("exception_info") or {}
    exc = ei.get("exception_type")
    reward = _trial_reward(r)
    status, msg = _api_status(trial)
    minutes = None
    try:
        from datetime import datetime
        a = (r.get("agent_execution") or {})
        if a.get("started_at") and a.get("finished_at"):
            minutes = (datetime.fromisoformat(a["finished_at"].replace("Z", "+00:00")) -
                       datetime.fromisoformat(a["started_at"].replace("Z", "+00:00"))).total_seconds() / 60
    except Exception:  # noqa: BLE001
        pass
    quota = bool(msg and re.search(r"额度|quota|429|rate[ _-]?limit", msg, re.I))
    invalid_reward = isinstance(ei.get("policy"), dict) and ei["policy"].get("has_valid_reward") is False
    stopped = None
    if invalid_reward:
        outcome = "infra"
    elif reward is not None and float(reward) >= 1.0:
        outcome = "pass"
    elif (exc in INFRA_EXC or quota or status in (401, 402, 403, 429)
          or (isinstance(status, int) and 500 <= status < 600)):
        outcome = "infra"
    elif reward is None:
        outcome = "infra"
    else:
        if not exc:
            from .codeagent import stopped_early
            stopped = stopped_early(trial)
        outcome = "infra" if stopped else "fail"
    deliv = delivered(trial, required=require_metrics and _s9_requires_metrics(r))
    c = trial_cost(trial, model, prices or {}, r)
    out = dict(trial=trial.name, outcome=outcome, result_type=result_type(outcome, exc, deliv), delivered=deliv,
               reward=reward, exception=exc, api_status=status, api_msg=msg, quota=quota, minutes=minutes,
               cost_usd=c["cost_usd"], cost_kind=c["cost_kind"], cost_source=c["cost_source"], usage=c["usage"])
    if stopped:
        out["stopped_early"] = stopped
    return out


def collect(job_dir: Path, model: str | None = None, prices: dict | None = None, *,
            trial_dirs=None, require_metrics=False) -> list[dict]:
    if trial_dirs is None:
        trial_dirs = sorted(p.parent for p in Path(job_dir).glob("*/result.json"))
    return [classify_trial(t, model, prices, require_metrics=require_metrics) for t in trial_dirs]


def final_trial(job_dir: Path, trials: list[dict], *, duration_matters=True) -> dict:
    """Harbor retries run serially. Use the recorded attempt start time across retained trials."""
    if len(trials) == 1:
        return trials[0]
    from datetime import datetime
    attempts = []
    for trial in trials:
        result = read_json(job_dir / trial["trial"] / "result.json", {})
        started = result.get("started_at") or (result.get("agent_execution") or {}).get("started_at")
        try:
            if not isinstance(started, str):
                raise ValueError("missing start time")
            timestamp = datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp()
        except (ValueError, OverflowError, OSError):
            # Older Harbor artifacts can lack chronology. Only use them if every
            # possible choice agrees on the outcome the planner consumes.
            final = trials
            break
        attempts.append((timestamp, trial))
    else:
        latest = max(time for time, _ in attempts)
        final = [trial for time, trial in attempts if time == latest]
    # Older results can share a timestamp. Preserve their original order when the
    # choice cannot affect the calibration decision (including timeout handling).
    decisions = {(r["outcome"], r["result_type"], r["minutes"] if duration_matters else None) for r in final}
    if len(decisions) != 1:
        return dict(outcome="infra", result_type="ambiguous_retry", minutes=None)
    return final[0]


def job_cost(trials: list[dict]) -> tuple[float | None, str, dict | None]:
    """Cost of a whole Harbor job (all its trials, retries included): (usd, kind, usage).  Any trial with an
    unknown cost makes the job's cost unknown (None, "reservation"); otherwise "reported" if every trial was
    reported by Harbor, else "tokens"."""
    tot = {k: 0 for k in _TOK}
    for t in trials:
        for k in _TOK:
            tot[k] += int((t.get("usage") or {}).get(k) or 0)
    usage = tot if any(t.get("usage") for t in trials) else None
    if not trials or any(t.get("cost_usd") is None for t in trials):
        return None, "reservation", usage
    kind = "reported" if all(t.get("cost_kind") == "reported" for t in trials) else "tokens"
    return round(sum(float(t["cost_usd"]) for t in trials), 4), kind, usage


def run_summary(runs: list[dict]) -> list[dict]:
    """Per-run calibration record for the release manifest."""
    keys = ("who", "n", "model", "job_name", "outcome", "result_type", "minutes", "cost_usd", "cost_kind")
    out = []
    for r in runs:
        if r.get("obsolete_probe_job"):
            continue
        t = r.get("trial") or {}
        d = {k: r.get(k, t.get(k)) for k in keys}
        if d["result_type"] is None and r.get("outcome") == "infra":
            d["result_type"] = "infra"
        d["reward"] = t.get("reward")
        d["exception"] = t.get("exception")
        out.append(d)
    return out
