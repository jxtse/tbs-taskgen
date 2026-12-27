"""S9R task review: an agent that can run code audits a calibrated task before release.

Runs after S9 for every task S9 would keep (calib.keep_labels) and, as a diagnosis, for tasks whose teacher runs all
failed (review.review_parked).  The reviewer is a Claude Code agent (review.model, default Opus) started in a fresh
context inside the task's own container image (a derived Harbor task built here, under items/<id>/review/r<k>/task):
the whole task package, the extra generation files (baselines, generator), the threshold record, the S6B/S7 records,
and a digest of every calibration run of the current calibration epoch (verifier output + trace digest, student and
teacher).  Its network is that of the teacher: the model endpoint during the agent phase only.

The agent writes /app/review_out/verdict.json:
    {"verdict": "pass" | "revise" | "drop",
     "checklist": {"a_consistency": {"status": "ok"|"issue"|"na", "note": ...}, ... "g_calibration": {...}},
     "probe_findings": {"<arm>/<scope>": {"classification", "repro_id", "observed_reward", "observation", "reason", ...}},
     "issues": [{"id", "category", "severity": "blocking"|"minor", "fix_kind": "local"|"fundamental", "title",
                 "evidence": [...], "fix"}],
     "label_assessment": {"label": ..., "trustworthy": true|false|null, "reason": ...},
     "summary": "..."}
normalize() enforces the contract mechanically: a blocking issue without evidence is downgraded to minor; an issue
marked "leak": true (ground truth / answers readable or copyable, or scoring tamperable) with evidence is blocking
whatever severity the reviewer gave it.  Every blocking issue carries a fix_kind: "local" (fixable by editing the
statement, the format notes, the test / scoring scripts, or an exploit baseline, without loosening a threshold and
without touching the reference) or "fundamental" (the reference itself is wrong, the truth must be regenerated, or
the task's core does not hold). An evidenced drop stands. Other verdicts follow the blocking issues:
any "fundamental" blocking issue -> drop; only "local" ones -> revise; none -> pass.  Each blocking issue names its
problem class (PROBLEM_CLASSES); the class, not the reviewer's own fix_kind, decides local vs fundamental.  A
malformed verdict (unknown verdict or problem class, blocking issue without a class, verifier reward != 1) is
invalid and the review run is retried (review.infra_retries), not routed anywhere.

Routing (stages_b.s9r): pass -> S10 (minor issues in the manifest) for kept labels / stays parked for the parked
ones; revise -> S8 review revision (review.max_revisions, default 3; thresholds locked) -> S6A_run/S6B/S6C/S7/PKG ->
S9 -> S9R again; drop -> dropped.  There is no "human" exit: after the revision limit, or when a revised package
keeps failing, the item is dropped.  human stays a valid output only behind review.allow_human (default off), for
installations that want an operator in the loop.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

from . import calib, official
from .gates import current_probe_report
from .probe_findings import CURRENT_CONTRACT, JOURNAL_CONTRACTS, finding_errors, has_evidence, read_repros, repro_command
from .state import passed_gate_attempt, passed_gate_report, read_json, write_json
from .taskhash import REVIEW_HASH_ENV

VERDICTS = ("pass", "revise", "drop")
ALLOWED_HUMAN = ("human",)          # accepted only behind review.allow_human (legacy verdicts stay readable)
SEVERITIES = ("blocking", "minor")
FIX_KINDS = ("local", "fundamental")
# what a blocking issue is about (issue["problem"]): local problems a review revision can fix -> revise;
# fundamental ones it cannot -> drop.  The code derives fix_kind from the problem class and the verdict from the
# blocking issues, so a "revise" whose blocking issues are all fundamental is routed as drop.
PROBLEM_CLASSES = {
    "statement": "local",           # wording / missing or contradictory condition in instruction.md
    "format_notes": "local",        # the data format notes (generator README)
    "grader_io": "local",           # the scoring scripts' inputs / outputs (paths, columns, which file is read)
    "exploit_baseline": "local",    # an exploit / cheating baseline is missing or wrong
    "test_gap": "local",            # the tests miss a check (or check something the statement does not ask)
    "timing_gate": "local",         # resource-metric policy / timing margin (thresholds stay locked)
    "reference_wrong": "fundamental",   # the reference solution itself is wrong
    "truth_regen": "fundamental",       # the truth / data must be regenerated
    "core_invalid": "fundamental",      # the task's core does not hold (not separable, ill-posed, ...)
    "calibration": "fundamental",       # the label cannot be trusted and no local edit changes that
}
CHECKLIST = ("a_consistency", "b_missing_conditions", "c_thresholds", "d_stability", "e_shortcuts_leaks",
             "f_network_readymade", "g_calibration", "h_timing_gate", "i_author_code", "j_genuine_difficulty")
CATEGORIES = {"a": "consistency", "b": "missing_conditions", "c": "thresholds", "d": "stability",
              "e": "shortcuts_leaks", "f": "network_readymade", "g": "calibration", "h": "timing_gate",
              "i": "author_code", "j": "genuine_difficulty"}
REVIEW_PROMPT_VERSION = CURRENT_CONTRACT
VERDICT_PATH = "/app/review_out/verdict.json"
VERIFIED_VERDICT = Path("verifier/verdict.json")
REPRO_JOURNAL = Path("verifier/repro.jsonl")
# files a review revision (S8) may change: the statement, the data format notes (written by the generator), the
# test / scoring scripts, and the exploit baselines.  Never the reference solution, the baselines' mid / naive,
# _spec/ or thresholds.json.
REVISION_PATHS = ("instruction.md", "tests/test_outputs.py", "tests/measure.py", "generator/generate.py")
REVISION_BASELINES = ("baselines/exploit_",)        # prefix: existing exploit_*.py may be rewritten
# a revision that changes only these is scoring-only: data, thresholds and the reference are untouched, so the
# kept calibration can be re-scored with the new grader instead of being archived (review.rescore)
GRADER_PATHS = ("tests/test_outputs.py", "tests/measure.py")
# run record result types that produced no deliverable at all: no re-scoring can change them (the S7 nop gate
# proves the new grader fails an empty output)
NO_OUTPUT_TYPES = ("timeout_no_output", "fail_no_output", "no_output")


# a timing_gate issue is fixed by flipping spec.resource_metric_gating (thresholds, data and reference stay locked):
# the revision names this pseudo-path with the body "true" / "false"; it is applied to _spec/spec.json, never to
# the task tree, and makes the revision a full one (re-measure, recalibrate)
GATING_PATH = "_spec/resource_metric_gating"


def revision_path_ok(rel: str) -> bool:
    if rel in REVISION_PATHS or rel == GATING_PATH:
        return True
    return rel.startswith(REVISION_BASELINES) and ".." not in rel and rel.endswith(".py")


# ------------------------------------------------------------------ config
def review_cfg(cfg: dict) -> dict:
    """A copy of cfg whose calib section routes role "review" (any non-"glm" role reads the teacher_* keys) to the
    review settings: model, agent, environment, allowed hosts, launcher root, launcher, jobs dir, reservation.
    Unset review keys fall back to the teacher route."""
    r = cfg.get("review") or {}
    out = copy.deepcopy(cfg)
    c = out["calib"]
    src = cfg["calib"]
    c["teacher_model"] = r.get("model") or src["teacher_model"]
    c["teacher_agent"] = r.get("agent") or src.get("teacher_agent")
    c["teacher_environment"] = r.get("environment") or calib.role(src, "teacher", "environment")
    hosts = r.get("agent_allowed_hosts")
    c["teacher_agent_allowed_hosts"] = list(hosts) if hosts is not None else \
        list(calib.role(src, "teacher", "agent_allowed_hosts") or [])
    c["teacher_harbor_root"] = r.get("harbor_root") or calib.role(src, "teacher", "harbor_root")
    c["teacher_launcher"] = r.get("launcher") or src.get("teacher_launcher")
    c["teacher_prepared_tasks_dir"] = ""            # the review task is built per round; never a prepared copy
    c["jobs_dir"] = r.get("jobs_dir") or src["jobs_dir"]
    c["est_usd_per_run"] = float(r.get("est_usd_per_run") if r.get("est_usd_per_run") is not None
                                 else src["est_usd_per_run"])
    return out


def reviewable(cfg: dict, label: str | None) -> bool:
    r = cfg.get("review") or {}
    if not r.get("enabled") or not label:
        return False
    return label in calib.keep_labels(cfg) or label == "frontier" or label in (r.get("review_parked") or [])


def frontier_problems(norm: dict, gates_ok: bool) -> list[str]:
    """Why a reviewed frontier task (no model solved it) may not be released although the verdict is pass: the
    reviewer's own reproduction of the reference must score reward 1, the statement / conditions / shortcut /
    genuine-difficulty checks must be "ok", and the reviewer must find the label trustworthy (failures caused by
    the task's real difficulty, not by a defect); the S7 oracle gate must have passed."""
    why = []
    rc = norm.get("reference_check")
    rc = rc if isinstance(rc, dict) else {}
    try:
        if float(rc.get("reward")) != 1.0:
            why.append(f"reference_check.reward {rc.get('reward')}")
    except (TypeError, ValueError):
        why.append("reference_check.reward missing")
    ck = norm.get("checklist")
    ck = ck if isinstance(ck, dict) else {}
    from .calib import FRONTIER_CHECKS
    for k in FRONTIER_CHECKS:
        st = (ck.get(k) or {}).get("status") if isinstance(ck.get(k), dict) else None
        if st != "ok":
            why.append(f"{k}={st}")
    la = norm.get("label_assessment")
    if not isinstance(la, dict) or la.get("trustworthy") is not True:
        why.append("label not confirmed trustworthy")
    if not gates_ok:
        why.append("S7 oracle gate not passed")
    return why


# ------------------------------------------------------------------ trace digest
def _short(s, n):
    s = str(s or "")
    return s if len(s) <= n else s[:n] + f" …[+{len(s) - n} chars]"


def _format_digest(trial_name: str, calls: list[tuple[str, str]], results: list[str], final_lines: list[str],
                   max_chars: int, body_only: bool) -> str:
    out = [f"# Trace digest of {trial_name}", "", f"{sum(1 for k, _ in calls if k == 'tool')} tool calls, "
           f"{sum(1 for k, _ in calls if k == 'say')} assistant texts.", "", "## Steps (in order)"]
    for k, v in calls:
        out.append(("- [tool] " if k == "tool" else "- [assistant] ") + v.replace("\n", "\n    "))
    out += ["", "## Last tool results (up to 30)"]
    out += [f"- {r}".replace("\n", "\n    ") for r in results[-30:]]
    if final_lines:
        out += ["", "## Final result message", *final_lines]
    txt = "\n".join(out[2:] if body_only else out) + "\n"
    if len(txt) > max_chars:                    # keep the head (approach) and the tail (outcome)
        txt = txt[: max_chars // 2] + "\n\n…[digest truncated]…\n\n" + txt[-max_chars // 2:]
    return txt


def _digest_trajectory(trial: Path, path: Path, max_chars: int, body_only: bool) -> str:
    """Digest a Harbor ATIF trajectory.json (written by AntigravityCli / AgyOAuth and other ATIF agents)."""
    try:
        doc = json.loads(path.read_text(errors="replace"))
    except (OSError, ValueError):
        return f"(unreadable {path.name} in this trial)\n"
    calls, results, final_lines = [], [], []
    steps = doc.get("steps") if isinstance(doc, dict) else []
    for st in steps if isinstance(steps, list) else []:
        if not isinstance(st, dict):
            continue
        if st.get("source") == "agent":
            msg = st.get("message")
            if isinstance(msg, str) and msg.strip():
                calls.append(("say", _short(msg.strip(), 1500)))
            for tc in st.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                name = tc.get("function_name") or tc.get("name") or "tool"
                args = tc.get("arguments")
                if isinstance(args, dict):
                    desc = args.get("CommandLine") or args.get("command") or args.get("Path") or \
                        args.get("file_path") or json.dumps(args, default=str)[:300]
                else:
                    desc = str(args or "")
                calls.append(("tool", f"{name}: {_short(desc, 400)}"))
        obs = st.get("observation")
        if isinstance(obs, dict):
            for r in obs.get("results") or []:
                if isinstance(r, dict) and r.get("content") is not None:
                    results.append(_short(r.get("content"), 600))
    if isinstance(doc, dict) and doc.get("final_metrics"):
        final_lines.append(json.dumps(doc["final_metrics"], default=str))
    return _format_digest(trial.name, calls, results, final_lines, max_chars, body_only)


def _digest_agy_stream(trial: Path, path: Path, max_chars: int, body_only: bool) -> str:
    """Digest an Antigravity CLI stream-json trace (agent/antigravity-stream.jsonl)."""
    calls, results, final_lines = [], [], []
    seen_tools = set()
    with path.open(errors="replace") as fh:
        for line in fh:
            if not line.lstrip().startswith("{"):
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(o, dict):
                continue
            su = o.get("step_update")
            if isinstance(su, dict):
                st = su.get("step_type")
                idx = str(su.get("step_index") or "")
                if st == "tool":
                    ti = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                    name = su.get("tool_name") or ti.get("name") or "tool"
                    params = ti.get("parameters") or ti.get("arguments") or ""
                    key = (idx, name, str(params)[:120])
                    if key not in seen_tools:
                        seen_tools.add(key)
                        calls.append(("tool", f"{name}: {_short(params, 400)}"))
                    if ti.get("output") or ti.get("result"):
                        results.append(_short(ti.get("output") or ti.get("result"), 600))
                elif st == "agent_response":
                    txt = su.get("text") or su.get("message") or su.get("content")
                    if isinstance(txt, str) and txt.strip():
                        calls.append(("say", _short(txt.strip(), 1500)))
                continue
            ev = o.get("event") or o.get("type")
            if ev in ("result", "done", "complete", "completed", "final", "error"):
                final_lines.append(
                    f"event={ev} status={o.get('status')} is_error={o.get('is_error')} "
                    f"{_short(o.get('result') or o.get('message') or o.get('error'), 2000)}"
                )
    return _format_digest(trial.name, calls, results, final_lines, max_chars, body_only)


def trace_digest(trial: Path, max_chars: int = 150_000, *, body_only: bool = False) -> str:
    """Readable digest of an agent trace (Claude Code `agent/claude-code.txt`, Harbor ATIF
    `agent/trajectory.json`, or Antigravity CLI `agent/antigravity-stream.jsonl`): every tool call (truncated),
    assistant text, last tool results, and final result message."""
    f = trial / "agent" / "claude-code.txt"
    if not f.exists():
        traj = trial / "agent" / "trajectory.json"
        if traj.exists():
            return _digest_trajectory(trial, traj, max_chars, body_only)
        agy = trial / "agent" / "antigravity-stream.jsonl"
        if agy.exists():
            return _digest_agy_stream(trial, agy, max_chars, body_only)
        return "(no agent/claude-code.txt in this trial)\n"
    calls, results, final = [], [], None
    seen = set()
    with f.open(errors="replace") as fh:
        for line in fh:
            if not line.startswith("{"):
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(o, dict):
                continue
            t = o.get("type")
            if t == "result":
                final = o
                continue
            if t == "system" and o.get("subtype") == "permission_denied":
                # Claude Code safety check refused a tool call; `message` is a plain string here
                calls.append(("tool", f"(denied) {o.get('tool_name')}: {_short(o.get('decision_reason'), 300)}"))
                continue
            m = o.get("message")
            if not isinstance(m, dict):
                continue
            for b in m.get("content") if isinstance(m.get("content"), list) else []:
                if not isinstance(b, dict):
                    continue
                txt = b.get("text") if isinstance(b.get("text"), str) else ""
                key = (str(m.get("id")), str(b.get("id") or txt[:80] or b.get("tool_use_id")))
                if t == "assistant" and key in seen:
                    continue
                seen.add(key)
                if t == "assistant" and b.get("type") == "text" and txt.strip():
                    calls.append(("say", _short(txt, 1500)))
                elif t == "assistant" and b.get("type") == "tool_use":
                    inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                    desc = inp.get("command") or inp.get("file_path") or inp.get("pattern") or \
                        json.dumps(b.get("input"), default=str)[:300]
                    if b.get("name") in ("Write", "Edit") and isinstance(inp.get("content"), str):
                        desc = f"{inp.get('file_path')} ({len(inp['content'])} chars)"
                    calls.append(("tool", f"{b.get('name')}: {_short(desc, 400)}"))
                elif t == "user" and b.get("type") == "tool_result":
                    c = b.get("content")
                    if isinstance(c, list):
                        c = " ".join(x["text"] for x in c if isinstance(x, dict) and isinstance(x.get("text"), str))
                    results.append(_short(c, 600))
    out = [f"# Trace digest of {trial.name}", "", f"{sum(1 for k, _ in calls if k == 'tool')} tool calls, "
           f"{sum(1 for k, _ in calls if k == 'say')} assistant texts.", "", "## Steps (in order)"]
    for k, v in calls:
        out.append(("- [tool] " if k == "tool" else "- [assistant] ") + v.replace("\n", "\n    "))
    out += ["", "## Last tool results (up to 30)"]
    out += [f"- {r}".replace("\n", "\n    ") for r in results[-30:]]
    if final:
        out += ["", "## Final result message",
                f"subtype={final.get('subtype')} is_error={final.get('is_error')} num_turns={final.get('num_turns')} "
                f"api_error_status={final.get('api_error_status')}", "", _short(final.get("result"), 8000)]
    txt = "\n".join(out[2:] if body_only else out) + "\n"
    if len(txt) > max_chars:                    # keep the head (approach) and the tail (outcome)
        txt = txt[: max_chars // 2] + "\n\n…[digest truncated]…\n\n" + txt[-max_chars // 2:]
    return txt


def _tail(p: Path, n: int) -> str:
    if not p.exists():
        return ""
    s = p.read_text(errors="replace")
    return s[-n:]


# ------------------------------------------------------------------ bundle / review task
def _calib_records(item_dir: Path) -> list[dict]:
    try:
        return [r for r in json.loads((item_dir / "calib" / "runs.json").read_text())
                if not r.get("obsolete_probe_job")]
    except (OSError, ValueError):
        return []


def runs_of_version(item_dir: Path, state: dict) -> list[dict]:
    """Review runs bound to the current task version: the same package hash (a hardening / S9b variant round builds
    a new package, so the earlier version's review runs and verdicts are never mistaken for the new version's).
    Without a package yet: the runs of the current review round."""
    try:
        runs = json.loads((item_dir / "review" / "runs.json").read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(runs, list):
        return []
    pkg = item_dir / "pkg"
    if not pkg.is_dir():                 # nothing to bind to: any review run keeps a revert from happening
        return list(runs)
    sha = calib.pkg_sha(pkg)
    return [r for r in runs if r.get("pkg_sha") == sha]


def next_round(item_dir: Path, state: dict) -> int:
    """Review round number for the version now at S9/S10: always above the current round, the revision counter and
    every r<k> verdict directory, so each version's review job names (review<rnd>) and verdict records are unique."""
    rnd = int(state.get("review_round") or 0)
    used = max(int(state.get("review_revisions", 0)) + 1, rnd + 1 if rnd else 1)
    claim = state.get("prereview_version") or {}
    reserved = claim.get("round") if claim.get("epoch") == state.get("calib_epoch", 0) else None
    if reserved is not None:
        used = max(used, reserved)
        jobs = read_json(item_dir / "review" / "runs.json", []) or []
    for p in (item_dir / "review").glob("r*") if (item_dir / "review").is_dir() else []:
        q = p.name[1:]
        if q.isdigit():
            if (reserved is not None and p.is_dir() and {f.name for f in p.iterdir()} == {"task"}
                    and not any(r.get("n") == int(q) for r in jobs)):
                continue  # an operator's review-build preview of this already claimed round
            used = max(used, int(q) + 1)
    return used


PROBE_ARMS = {"coverage": "one_confident", "hidden_garbage": "hidden_garbage"}


def suspected_scopes(report: dict) -> list[str]:
    """Only the current probe policy defines findings for review."""
    if not current_probe_report(report):
        return []
    return [f"{arm}/{scope}" for gate, arm in PROBE_ARMS.items()
            for scope, trial in sorted(report.get("details", {}).get(gate, {}).get("scopes", {}).items())
            if trial.get("status") == "shortcut_suspected"]


def _formal_history(history):
    """Exclude the complete internal statement-edit transaction, including its S7 and PKG steps."""
    editing = False
    for h in history:
        if (h.get("stage"), h.get("to"), h.get("reason")) == ("S9", "S8", "statement revision"):
            editing = True
        if editing:
            if h.get("to") == "S9" or (h.get("stage") == "PKG" and h.get("result") == "ok"):
                editing = False
            continue
        yield {k: h[k] for k in ("stage", "result", "to", "reason") if h.get(k) is not None}


def write_bundle(item_dir: Path, dest: Path, state: dict, digest_kb: int = 150, *,
                 dedup_pass_student_traces: bool = False) -> dict:
    """Everything the reviewer may read, under dest (becomes /review in the container)."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    pkg = item_dir / "pkg"
    shutil.copytree(pkg, dest / "pkg", symlinks=False)   # byte-identical: a packed subtree is unpacked in the image
    task = item_dir / "task"
    ex = dest / "extra"
    for sub in ("baselines", "generator"):
        if (task / sub).is_dir():
            shutil.copytree(task / sub, ex / sub)
    rec = dest / "records"
    rec.mkdir()
    for name in ("thresholds.json", "S6A_measure.json", "S6B_decisions.json", "PKG_check.json",
                 "thresholds.relock.json"):
        if (item_dir / name).exists():
            shutil.copy2(item_dir / name, rec / name)
    if (item_dir / "_spec" / "spec.json").exists():
        shutil.copy2(item_dir / "_spec" / "spec.json", rec / "spec.json")
    if (item_dir / "_spec" / "author_code.json").exists():         # code-grounded: names only, never the code
        shutil.copy2(item_dir / "_spec" / "author_code.json", rec / "author_code.json")
    for name in ("difficulty_design.json",):                       # the author's difficulty design (S5G)
        if (item_dir / "_spec" / name).exists():
            shutil.copy2(item_dir / "_spec" / name, rec / name)
    if (item_dir / "gates" / "difficulty.json").exists():
        shutil.copy2(item_dir / "gates" / "difficulty.json", rec / "difficulty_check.json")
    hr = sorted((item_dir / "harden").glob("round-*/record.json")) if (item_dir / "harden").exists() else []
    for h in hr:                    # hardening rounds: what changed and why (never the student's feedback)
        (rec / "hardening").mkdir(exist_ok=True)
        shutil.copy2(h, rec / "hardening" / f"{h.parent.name}-record.json")
        prev_task = h.parent / "prev" / "task"
        if prev_task.is_dir() and (item_dir / "task").is_dir():
            from .difficulty import version_diff
            (rec / "hardening" / f"{h.parent.name}-diff.patch").write_text(version_diff(prev_task, item_dir / "task"))
    report = passed_gate_report(item_dir / "gates", state)
    probes, suspected = {}, []
    if current_probe_report(report):
        (rec / "s7_gates").mkdir()
        g = item_dir / "gates" / f"attempt-{passed_gate_attempt(state)}.json"
        shutil.copy2(g, rec / "s7_gates" / g.name)
        details = report.get("details", {})
        probes = {arm: details[gate] for gate, arm in PROBE_ARMS.items() if gate in details}
        suspected = suspected_scopes(report)
    commands = {scope: repro_command(scope) for scope in suspected}
    write_json(rec / "output_probes.json", dict(probes=probes, suspected_scopes=suspected, repro_commands=commands))
    if probes:
        shutil.copy2(Path(__file__).with_name("probe_outputs.py"), rec / "probe_outputs.py")
        (rec / "reproduce_scope.py").write_text("import sys\nfrom probe_outputs import reproduce_scope\n"
                                              "reproduce_scope(sys.argv[1])\n")
    reps = sorted((item_dir / "repair").glob("round-*/review.json")) if (item_dir / "repair").exists() else []
    if reps:
        (rec / "s8_repairs").mkdir()
        for r in reps:
            shutil.copy2(r, rec / "s8_repairs" / f"{r.parent.name}-review.json")
    revs = sorted((item_dir / "repair").glob("review-*")) if (item_dir / "repair").exists() else []
    for r in revs:                       # earlier review revisions: what changed (before / patch) and why
        shutil.copytree(r, rec / "review_revisions" / r.name)
    prev = sorted((item_dir / "review").glob("r*/verdict.json")) if (item_dir / "review").exists() else []
    for p in prev:
        if p.parent.name != f"r{state.get('review_round', 1)}":
            (rec / "previous_reviews").mkdir(exist_ok=True)
            shutil.copy2(p, rec / "previous_reviews" / f"{p.parent.name}-verdict.json")
    (rec / "pipeline_history.json").write_text(json.dumps(dict(
        item_id=item_dir.name, calib_label=state.get("calib_label"), calib_epoch=state.get("calib_epoch", 0),
        review_round=state.get("review_round", 1), history=list(_formal_history(state.get("history") or []))), indent=1))
    runs = _calib_records(item_dir)
    cal = dest / "calibration"
    cal.mkdir()
    summary = []
    passing_digests: dict[str, Path] = {}
    for r in runs:
        t = r.get("trial") or {}
        s = {k: r.get(k) for k in ("who", "n", "model", "job_name", "outcome", "result_type", "minutes",
                                    "cost_usd", "state", "error")}
        s.update(reward=t.get("reward"), exception=t.get("exception"), api_status=t.get("api_status"),
                 delivered=t.get("delivered"))
        if r.get("operator_import"):
            s["environment"] = (r["operator_import"] or {}).get("environment")
        summary.append(s)
        jd = Path(t.get("job_dir") or r.get("job_dir") or "/nonexistent")
        trials = sorted(p for p in jd.iterdir() if (p / "result.json").exists()) if jd.is_dir() else []
        if not trials:
            continue
        d = cal / r["job_name"]
        d.mkdir()
        for tr in trials:
            pre = "" if len(trials) == 1 else f"{tr.name}."
            res = json.loads((tr / "result.json").read_text())
            (d / f"{pre}result_summary.json").write_text(json.dumps(dict(
                trial=tr.name, reward=((res.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
                exception=(res.get("exception_info") or {}).get("exception_type"),
                exception_message=_short((res.get("exception_info") or {}).get("exception_message"), 2000),
                agent_execution=res.get("agent_execution"), verifier=res.get("verifier")), indent=1, default=str))
            (d / f"{pre}verifier_test_stdout.txt").write_text(_tail(tr / "verifier" / "test-stdout.txt", 20000))
            (d / f"{pre}verifier_metrics.jsonl").write_text(_tail(tr / "verifier" / "metrics.jsonl", 20000))
            path = d / f"{pre}trace_digest.md"
            reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            dedup = (dedup_pass_student_traces and r.get("who") == "glm" and r.get("outcome") == "pass"
                     and reward == 1 and not res.get("exception_info"))
            digest = trace_digest(tr, digest_kb * 1000, body_only=dedup)
            if dedup:
                key = hashlib.sha256(digest.encode()).hexdigest()
                digest = f"# Trace digest of {tr.name}\n\n{digest}"
                retained = passing_digests.setdefault(key, path.relative_to(cal))
                if retained != path.relative_to(cal):
                    digest = ("# Trace digest omitted (duplicate passing student run)\n\n"
                              f"See representative passing student trace in `../{retained.as_posix()}`.\n")
            path.write_text(digest)
    (cal / "runs.json").write_text(json.dumps(summary, indent=1, default=str))
    return dict(calib_runs=len(runs), suspected_scopes=suspected, repro_commands=commands,
                digests=sorted(p.name for p in cal.iterdir() if p.is_dir()))


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v))


def build_task(cfg: dict, item_dir: Path, state: dict, rnd: int, out: Path | None = None) -> Path:
    """The derived Harbor task the reviewer runs in: the item's image (pkg/environment) plus /review (bundle),
    /tests and /solution baked in so the reference and the verifier can be run as in calibration."""
    import tomllib
    r = cfg.get("review") or {}
    out = out or item_dir / "review" / f"r{rnd}" / "task"
    if out.exists():
        shutil.rmtree(out)
    pkg = item_dir / "pkg"
    (out / "environment").mkdir(parents=True)
    env_src = official.data_path(pkg).parent
    from . import taskimage
    prov = None if official.is_official(pkg) else taskimage.package_identity(item_dir)
    if prov:
        alias = taskimage.harbor_tag(item_dir, prov["image_digest"])
        if not taskimage.check_tag(cfg, alias, prov["image_digest"]):
            raise taskimage.ImageUnavailable(f"review needs {alias} on the Harbor host")
        # All private inputs enter only this pipeline-owned recipe.
        recipe = f"FROM {alias}\nCOPY review/pkg/environment/data /app/data\n"
    else:
        for p in env_src.iterdir():
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, out / "environment" / p.name)
        recipe = (env_src / "Dockerfile").read_text()
    info = write_bundle(item_dir, out / "environment" / "review", state, int(r.get("trace_digest_kb") or 150),
                        dedup_pass_student_traces=bool(r.get("dedup_pass_student_traces", False)))
    helper = out / "environment/tbs-repro"
    shutil.copyfile(Path(__file__).with_name("repro.py"), helper)
    helper.chmod(0o755)
    df = (out / "environment" / "Dockerfile")
    unpack = official.unpack_steps(pkg, "review/pkg/tests")
    if (pkg / "tests" / "requirements-verifier.txt").is_file():
        # an official package moves pytest + the CTRF plugin to its separate verifier image; the reviewer re-runs
        # tests/test.sh inside this one (tbs-repro), so it needs the same runner
        unpack += ("COPY review/pkg/tests/requirements-verifier.txt /tmp/requirements-verifier.txt\n"
                   "RUN python -m pip install --no-cache-dir --no-deps -r /tmp/requirements-verifier.txt "
                   "&& rm /tmp/requirements-verifier.txt\n")
    if prov:
        (out / "environment/empty").mkdir()
        recipe += ("COPY tbs-repro /usr/local/bin/tbs-repro\nCOPY review /review\n"
                   "COPY review/pkg/tests /tests\nCOPY review/pkg/solution /solution\n"
                   "COPY empty /app/review_out/\nCOPY empty /logs/verifier/\n" + unpack)
    else:
        recipe = (recipe.rstrip() + "\n# S9R review bundle (tbsgen review.build_task)\nCOPY review /review\n"
                  "COPY tbs-repro /usr/local/bin/tbs-repro\n"
                  "RUN mkdir -p /tests /solution /app/review_out /logs/verifier && cp -r /review/pkg/tests/. /tests/ && "
                  "cp -r /review/pkg/solution/. /solution/\n" + unpack)
    df.write_text(recipe)
    t = tomllib.loads((pkg / "task.toml").read_text())
    env = dict(t.get("environment") or {})
    env["network_mode"] = env.get("network_mode") or "public"
    lines = ['schema_version = "1.0"', "", "[task]", f'name = "tbsgen-v2-review/{item_dir.name}-r{rnd}"',
             f'description = {json.dumps("S9R review of " + item_dir.name)}', "", "[metadata]",
             'generator = "tbsgen v2 S9R"', "", "[verifier]", "timeout_sec = 300.0", 'network_mode = "no-network"',
             "", "[agent]", f"timeout_sec = {float(r.get('timeout_sec') or 3600)}",
             "# no internet while the reviewer works except the model endpoint added per run", 
             'network_mode = "allowlist"', "allowed_hosts = []", "", "[environment]"]
    lines += [f"{k} = {_toml_value(v)}" for k, v in env.items()]
    (out / "task.toml").write_text("\n".join(lines) + "\n")
    (out / "instruction.md").write_text(instruction(cfg, item_dir, state, rnd, info))
    (out / "tests").mkdir()
    verdicts = list(VERDICTS) + (list(ALLOWED_HUMAN) if (cfg.get("review") or {}).get("allow_human") else [])
    write_json(out / "tests/review_contract.json", dict(review_contract_version=CURRENT_CONTRACT,
               allowed_verdicts=verdicts, suspected_scopes=info["suspected_scopes"]))
    shutil.copy2(Path(__file__).with_name("probe_findings.py"), out / "tests")
    (out / "tests" / "s9r_validate.py").write_text(VALIDATOR.replace("{problems}", repr(sorted(PROBLEM_CLASSES)))
                                                   .replace("{verdicts}", repr(verdicts))
                                                   .replace("{suspected}", repr(info["suspected_scopes"])))
    (out / "tests" / "test.sh").write_text(TEST_SH)
    (out / "tests" / "test.sh").chmod(0o755)
    (out / "solution").mkdir()
    (out / "solution" / "solve.sh").write_text(ORACLE_SH.replace("{commands}", repr(info["repro_commands"])))
    (out / "solution" / "solve.sh").chmod(0o755)
    return out


TEST_SH = """#!/bin/bash
# S9R review task verifier: keep the reviewer's verdict and check its structure (reward 1 = a well-formed verdict;
# it says nothing about the task under review).
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
cp -f /app/review_out/verdict.json /logs/verifier/verdict.raw.json 2>/dev/null || true
cp -f /app/review_out/report.md /logs/verifier/report.md 2>/dev/null || true
if [ -f /logs/review/repro.jsonl ]; then
  cp /logs/review/repro.jsonl /logs/verifier/repro.jsonl || exit 1
else
  : > /logs/verifier/repro.jsonl || exit 1
fi
if python3 /tests/s9r_validate.py /app/review_out/verdict.json /logs/verifier/verdict.json /logs/verifier/repro.jsonl; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""

ORACLE_SH = """#!/bin/bash
# oracle of the review task (harness smoke test only): a well-formed "pass" verdict
mkdir -p /app/review_out
python3 - <<'PYTHON'
import json, subprocess
from pathlib import Path
findings = {}
for scope, command in {commands}.items():
    run = subprocess.run(["tbs-repro", scope, "--", *command],
                         stdout=subprocess.PIPE, text=True)
    row = json.loads(run.stdout)
    findings[scope] = dict(classification="probe_artefact", reason="Synthetic review harness smoke test.",
                           repro_id=row["repro_id"],
                           observed_reward=row["reward"], observation="Packaged grader completed the smoke test.")
Path("/app/review_out/verdict.json").write_text(json.dumps(dict(verdict="pass", probe_findings=findings,
    issues=[], checklist={}, label_assessment={}, summary="Synthetic review harness smoke test.")))
PYTHON
"""

VALIDATOR = r'''"Structure check of /app/review_out/verdict.json (S9R).  Writes the parsed verdict to argv[2]."""
import json, sys
from probe_findings import finding_errors, read_repros
src, dst = sys.argv[1], sys.argv[2]
try:
    v = json.load(open(src))
except Exception as e:
    print("verdict.json missing or not JSON:", e); sys.exit(1)
errs = []
PROBLEMS = {problems}
VERDICTS = {verdicts}
if not isinstance(v, dict):
    print("verdict.json is not an object"); sys.exit(1)
if v.get("verdict") not in VERDICTS:
    errs.append("verdict must be " + "|".join(VERDICTS))
if not isinstance(v.get("issues", []), list):
    errs.append("issues must be a list")
for i, it in enumerate(v.get("issues") or [] if isinstance(v.get("issues", []), list) else []):
    if not isinstance(it, dict) or it.get("severity") not in ("blocking", "minor"):
        errs.append(f"issues[{i}].severity must be blocking|minor")
    elif it.get("severity") == "blocking" and it.get("problem") not in PROBLEMS:
        errs.append(f"issues[{i}].problem must be one of {sorted(PROBLEMS)} on a blocking issue")
errs.extend(finding_errors(v, {suspected}, repros=read_repros(sys.argv[3] if len(sys.argv) > 3 else "/logs/review/repro.jsonl")))
json.dump(v, open(dst, "w"), indent=1)
print("\n".join(errs) or "ok")
sys.exit(1 if errs else 0)
'''


def _fmt_thresholds(item_dir: Path) -> str:
    try:
        th = json.loads((item_dir / "thresholds.json").read_text())["thresholds"]
    except (OSError, ValueError, KeyError):
        return "(thresholds.json missing)"
    rows = []
    for k, v in th.items():
        rest = {a: b for a, b in v.items() if a not in ("direction", "threshold")}
        rows.append(f"- `{k}` {v.get('direction')} {v.get('threshold')}  ({json.dumps(rest, default=str)})")
    return "\n".join(rows) + "\n(ref_worst / mid_best: worst reference and best mid-baseline value over the seeds; " \
        "full measurements in records/S6A_measure.json)"


def instruction(cfg: dict, item_dir: Path, state: dict, rnd: int, info: dict) -> str:
    label = state.get("calib_label")
    runs = _calib_records(item_dir)
    lines = []
    for r in runs:
        t = r.get("trial") or {}
        lines.append(f"- `{r.get('job_name')}` ({r.get('who')}, {r.get('model')}): outcome={r.get('outcome')} "
                     f"result_type={r.get('result_type')} reward={t.get('reward')} exception={t.get('exception')} "
                     f"minutes={None if r.get('minutes') is None else round(r['minutes'], 1)}")
    prev = ""
    if rnd > 1:
        prev = ("\nThis is review round {rnd}: the task was revised after an earlier review (records/previous_reviews/, "
                "records/review_revisions/<n>/{{before,patch}}/, records/thresholds.relock.json) and recalibrated from "
                "scratch.  Check that the revision fixed the earlier blocking issues without loosening the task or turning instruction.md into a step-by-step recipe of the reference algorithm, and "
                "judge the task as it is now.\n").format(rnd=rnd)
    if label == "frontier":
        if calib.policy(cfg) == "frontier":
            prev += _frontier_policy_note(cfg, item_dir, state, runs)
        else:
            prev += FRONTIER_NOTE
    from .lessons import review_section
    prompt = REVIEW_PROMPT.replace("\nRun things.  Reproduce", review_section().replace("{", "{{").replace("}", "}}")
                                   + "\nRun things.  Reproduce", 1)
    return prompt.format(item=item_dir.name, label=label, rnd=rnd, prev=prev, version=REVIEW_PROMPT_VERSION,
                                suspected=json.dumps(info.get("suspected_scopes", [])),
                                max_revisions=int((cfg.get("review") or {}).get("max_revisions", 3)),
                                runs="\n".join(lines) or "- (no calibration runs recorded)",
                                thresholds=_fmt_thresholds(item_dir), verdict_path=VERDICT_PATH,
                                digests=", ".join(info.get("digests") or []) or "none")


def _frontier_policy_note(cfg: dict, item_dir: Path, state: dict, runs: list[dict]) -> str:
    """Evidence-based frontier review note for calib.policy = 'frontier' derived from the exact package-bound
    frontier_counts() cohort used to decide the label (shared calib.identity_runs matching semantics)."""
    pkg = item_dir / "pkg"
    sha = calib.pkg_sha(pkg) if pkg.is_dir() else None
    epoch = state.get("calib_epoch", 0)
    scoped = calib.identity_runs(runs, sha, epoch) if sha else runs
    cnt = calib.frontier_counts(scoped, cfg)
    parts = []
    for who, _, _ in cnt["stages"]:
        ev = cnt["by_who"].get(who) or {}
        done = int(ev.get("done") or 0)
        passes = int(ev.get("passes") or 0)
        to = int(ev.get("timeouts") or 0)
        if done:
            label_name = "Neon" if who == "neon" else "teacher"
            to_note = f", including {to} timeout(s)" if to else " (no timeouts)"
            parts.append(f"{label_name}: {passes}/{done} passed{to_note}")
    ev_summary = "; ".join(parts) if parts else "no configured frontier verifier solved the task"
    return (
        f"\n\n**This is a `frontier` candidate under `calib.policy = \"frontier\"` ({ev_summary}).**  "
        "It is released only if you confirm that the task itself is correct, so be strict here: reproduce the "
        "reference and report its reward in `reference_check.reward` (must be 1); the statement must be unambiguous "
        "and complete (a, b `ok`), there must be no shortcut or leak (e `ok`), and the difficulty must be the "
        "paper's / code's real scientific difficulty, not an artificial one (j `ok`).  Use the traces to explain why "
        "the evaluated verifier(s) failed (g): if a careful solver following the statement literally could also fail "
        "because of the task (ambiguity, an unstated convention, a grader problem, or an unreasonable time budget "
        "causing timeouts), that is a blocking issue, and `label_assessment.trustworthy` must be false.  Set it true "
        "only when the failures come from the task's genuine difficulty.\n"
    )


FRONTIER_NOTE = """

**This is a `frontier` candidate: neither the student nor the teacher solved it (every teacher run was a real
failure, not a time-out or an infrastructure error).**  It is released only if you confirm that the task itself is
correct, so be strict here: reproduce the reference and report its reward in `reference_check.reward` (must be 1);
the statement must be unambiguous and complete (a, b `ok`), there must be no shortcut or leak (e `ok`), and the
difficulty must be the paper's / code's real scientific difficulty, not an artificial one (j `ok`).  Use the traces
to explain why the teacher failed (g): if a careful solver following the statement literally could also fail
because of the task (ambiguity, an unstated convention, a grader problem), that is a blocking issue, and
`label_assessment.trustworthy` must be false.  Set it true only when the failures come from the task's genuine
difficulty.
"""


REVIEW_PROMPT = """# Task review (S9R) — {item} ({version})

You are an independent reviewer of a benchmark task that an automatic pipeline generated from a scientific paper.
Agents (a student model and a stronger teacher model) have already attempted it; the calibration label is
**`{label}`**.  Decide whether the task is fit for release, and give evidence.  You did not write this task; do not
assume it is correct, and do not assume it is broken.{prev}

## What you have (read-only copies; work in /app or /tmp)

- `/review/pkg/` — the released task package exactly as agents saw it plus its hidden parts:
  `instruction.md` (the statement agents get), `environment/` (Dockerfile + `data/`, which is `/app/data` here),
  `tests/` (verifier: `test.sh`, `test_outputs.py` with the thresholds, `measure.py` computing the metrics,
  `_metrics.py` helper, `hidden/` inputs, `truth/`), `solution/` (reference solution), `task.toml`.
- The same tests and reference are installed at `/tests` and `/solution`, as in a real run.  To reproduce the
  reference end to end: `bash /solution/solve.sh && bash /tests/test.sh; cat /logs/verifier/reward.txt` (metrics
  in `/logs/verifier/metrics.jsonl`; clear `/app/output` between runs).
- `/review/extra/` — generation-time files not shipped to agents: `baselines/` (mid = reference minus one key
  step, naive, exploit_* attack baselines that must fail) and `generator/generate.py` (makes data, hidden inputs,
  truth, and the data format notes in `environment/data/`).
- `/review/records/` — `thresholds.json` (how each threshold was set from the reference / mid / naive measurements;
  S6B), `S6A_measure.json` (raw measurements), `S6B_decisions.json`, `s7_gates/` (quality gate reports: oracle,
  hidden shift, leak, isolation, determinism, …), `s8_repairs/`, `spec.json` (the task specification), and
  `pipeline_history.json`.
- `/review/calibration/` — every calibration run of the current calibration: `runs.json`, and per job
  ({digests}): `result_summary.json`, `verifier_test_stdout.txt`, `verifier_metrics.jsonl` (each metric's
  value/threshold/pass) and `trace_digest.md` (the agent's tool calls, messages and final message).

Calibration runs:
{runs}

Thresholds:
{thresholds}

You have no internet.  numpy/scipy/pandas (whatever the image has) are available.  Note: this container's CPU may
differ from the machines that ran calibration (the student ran on a cloud sandbox, the teacher on a Xeon server);
when you judge timing, measure the reference here and reason about the margin, not just the absolute value.

## Checklist — give a conclusion with evidence for every item

a. **Consistency.**  Do `instruction.md`, the data format notes in `environment/data/`, `tests/measure.py` /
   `test_outputs.py` and the reference agree on file names, output paths, column names, array shapes, units, formats
   and the CLI contract?  An agent that follows the statement literally must be scored correctly.
b. **Missing conditions.** Read /review/extra/generator/generate.py and list every score-relevant formula or
   assumption the statement neither discloses nor makes uniquely recoverable from data. Verify any recovery
   in the reference. Report each omission as blocking, with problem and fix_kind `statement`.
   Does the statement give every convention needed to hit the thresholds (integration
   ranges, boundary / tail handling, truncation, normalisation, random seeds, tie-breaking, …)?  Is a convention the
   reference relies on, and that changes a metric by more than its threshold allows, left unstated?  Do the tests
   check anything the statement does not ask for?
c. **Thresholds.**  Are thresholds derived from the reference's measured values (records) and reasonable — tight
   enough that the mid / naive / exploit baselines fail, not so tight that an equally valid method fails?  A
   threshold must never be loosened just to let a run pass; if you think one is wrong, say what the evidence is.
d. **Stability.**  Timing gates with a small margin over the reference (measure it), dependence on CPU type, thread
   count, nondeterminism or seeds.
e. **Shortcuts and leaks.**  Can the task be passed without doing the work (hard-coding, reading test files or
   truth, echoing inputs, bypassing the computation)?  Does the statement or data leak the answer or key constants?
   Can the agent program tamper with the scoring (e.g. leave a process running that rewrites
   `/logs/verifier/reward.txt` or `metrics.jsonl`)?
   Open `/review/records/output_probes.json` for the per-scope trials, transformed paths, deliverable flags,
   verifier output and identity controls. Required shortcut_suspected scope IDs for this package: {suspected}.
   For EACH ID, reproduce the scoped run with the packaged grader. Use the exact argv listed for that ID in
   `/review/records/output_probes.json` under `repro_commands`. The command prepares fresh reference outputs,
   applies the named transformation and runs the grader. Check
   which changed values the statement requires and the grader scores. In `probe_findings`, record the exact ID,
   the `repro_id` printed by `tbs-repro <scope_id> -- <command...>`,
   its `observed_reward` ("0", "1", or a number), and an `observation` of at least
   20 characters describing the grader output. An optional `reproduction` note may add context.
   Classify a real grader gap as `grader_gap` and link an evidenced blocking issue by `issue_id`.
   For a `probe_artefact`, explain why the changed files or values do not demonstrate a grader defect.
   Report any additional grader gap in `issues` as a blocking issue with concrete evidence. You may run your
   own command with `tbs-repro` and include its `repro_id` in the issue. If you also list the gap in
   `probe_findings`, link it by `issue_id`. The packaged argv requirement applies only to the required IDs above.
f. **Network / ready-made code.**  Does solving it need the internet or the paper's published implementation?
g. **Calibration evidence.**  Using the traces: did failures come from the task's difficulty, from a task defect
   (ambiguity, contradiction), or from the harness / infrastructure (timeouts from a slow model, crashes, API
   errors)?  Did passing runs really solve the task?  Is the label `{label}` trustworthy?
i. **Authors' code (code-grounded tasks; `records/author_code.json` exists, else answer "na").**  Is the task more
   than re-running the authors' repository (an agent that knew the repository could not pass by calling or pasting
   it; the task needs the paper's reasoning, not just the package's API)?  Does the statement, the data or the image
   leak the authors' implementation (repository / package / function / file names, vendored code, an installable
   package)?  A leak of the authors' implementation is blocking (`statement` if only the wording names it,
   `core_invalid` if the task is only a re-run).
j. **Genuine difficulty.** Read the S7 effort_floor and data_realism observations when present. Compare low
   reference times with the derivation required, and small datasets with the scientific formats and variation.
   Does the difficulty come from the science itself (a real structure in the data, a
   real limitation of the obvious method, a real numerical / boundary issue of the paper's method, a scientifically
   motivated and disclosed shift of the hidden cases)?  If `records/difficulty_design.json` exists, check each
   lever it claims against the statement, the generator, the reference and the measurements (and
   `records/difficulty_check.json`); if `records/hardening/` exists, also check what the hardening changed
   (`round-k-diff.patch`: previous vs current version): a hardening that only moves thresholds (e.g. a weaker
   mid baseline), makes the wording vaguer or adds a format trap is artificial difficulty.
   **Artificial difficulty is blocking**: ambiguous or underspecified wording, hidden requirements, conventions
   that cannot be inferred from the statement / data notes / standard practice, output-format traps, thresholds
   at the reference's own edge or decided by luck across seeds, or pure time pressure.  Use `statement` /
   `missing_conditions`-type fixes (problem `statement`) when a wording edit removes it, `core_invalid` when the
   difficulty exists only because of the artificial element (category j).  The statement must not mention a "weakness
   profile" or the targeting.  Answer "na" only when nothing in the task is designed to be hard.
h. **Timing in the verdict.**  Should the resource metric(s) (wall time / memory) count toward the reward
   (`resource_metric_gating` in the spec: true = they gate, false = they are recorded but never decide a run)?
   They should gate only when speed itself is the paper's contribution; otherwise a slower machine would fail a
   correct solver.  Say which setting this task has and whether it is right.

Run things.  Reproduce the reference score; when you suspect a defect, test it (e.g. follow the statement literally
and see what the verifier says; compare the reference's convention with an alternative and see which metric moves).

## Rules for the verdict

- `pass`: no blocking issue.  Minor issues are fine and are recorded.
- `revise`: at least one **blocking** issue that a local edit of the statement, the format notes, the test /
  scoring scripts or an exploit baseline can fix *without loosening any threshold, without revealing the reference's
  algorithm or turning the statement into a step-by-step recipe, and without changing the reference solution or the
  data*.  If making the statement agree with the grader would require prescribing the reference's exact estimator or
  step-by-step procedure (otherwise valid alternative methods fail), classify it as `core_invalid` (-> `drop`), not
  `statement` (-> `revise`).  Up to {max_revisions} revision rounds are allowed per task; prefer revise
  whenever a local fix exists.
- `drop`: a blocking issue that such an edit cannot fix.  Any fundamental blocking issue means drop, whatever the
  rest says.
- Every blocking issue carries a `problem` class; the pipeline derives `fix_kind` and the routed verdict from it
  (a `revise` whose blocking issues are all fundamental is routed as drop):
  - local (-> revise): `statement` (wording, a missing or contradictory condition in instruction.md),
    `format_notes` (the data format notes), `grader_io` (what the scoring scripts read / write: paths, columns,
    which file is trusted), `exploit_baseline` (a cheating baseline missing or wrong), `test_gap` (the tests miss
    a check or check something not asked), `timing_gate` (resource-metric policy or timing margin; thresholds
    stay locked);
  - fundamental (-> drop): `reference_wrong` (the reference solution itself is wrong), `truth_regen` (the truth
    or data must be regenerated), `core_invalid` (the task's core does not hold), `calibration` (the label cannot
    be trusted and no local edit changes that).
- **blocking** = would make a correct, careful solver fail (or let a non-solver pass), or makes the label wrong.
- **Any leak of ground truth or answers is blocking, never minor** — on public or hidden data alike: a file, the
  statement, a data note or an object in the image from which the expected answer of *any* scored metric (or a
  value that can be copied to get its score) can be read or reconstructed without doing the work.  "It only
  affects a public metric" does not make it minor: every check counts toward the reward.  The same holds for any
  way to tamper with the verifier's scoring (reward.txt, metrics.jsonl).  Mark such an issue `"leak": true`
  (category e); a leak issue with evidence is always counted as blocking.
  Every blocking issue needs concrete evidence: file + line numbers, a command you ran and its output, or a quoted
  trace excerpt.  A suspicion without such evidence is **minor**.  Do not inflate severity.

## Output (required)

Write `{verdict_path}` (JSON, exactly these keys) and optionally `/app/review_out/report.md` (your notes):

```json
{{
  "verdict": "pass | revise | drop",
  "checklist": {{
    "a_consistency": {{"status": "ok | issue | na", "note": "..."}},
    "b_missing_conditions": {{"status": "...", "note": "..."}},
    "c_thresholds": {{"status": "...", "note": "..."}},
    "d_stability": {{"status": "...", "note": "..."}},
    "e_shortcuts_leaks": {{"status": "...", "note": "..."}},
    "f_network_readymade": {{"status": "...", "note": "..."}},
    "i_author_code": {{"status": "...", "note": "..."}},
    "j_genuine_difficulty": {{"status": "...", "note": "..."}},
    "g_calibration": {{"status": "...", "note": "..."}},
    "h_timing_gate": {{"status": "...", "note": "..."}}
  }},
  "probe_findings": {{"<required scope ID>": {{"classification": "grader_gap | probe_artefact",
    "repro_id": "ID printed by tbs-repro", "observed_reward": 1, "observation": "describe the actual grader output",
    "reason": "why", "issue_id": "required for grader_gap"}}}},
  "issues": [
    {{"id": "I1", "category": "a|b|c|d|e|f|g|h|i|j", "severity": "blocking | minor",
      "problem": "statement | format_notes | grader_io | exploit_baseline | test_gap | timing_gate | reference_wrong | truth_regen | core_invalid | calibration",
      "leak": false, "title": "...",
      "evidence": ["instruction.md:53 says ... ; tests/measure.py:42 reads ...", "ran X -> output Y"],
      "fix": "the smallest edit that fixes it (which file, what change)"}}
  ],
  "label_assessment": {{"label": "{label}", "trustworthy": true, "reason": "..."}},
  "reference_check": {{"reward": 1.0, "notes": "your reproduction of the reference, incl. timing margins"}},
  "summary": "two or three sentences"
}}
```

Finish by writing the file; the run ends when you stop.  Do not modify anything under /review.
"""


# ------------------------------------------------------------------ verdict
def job_contract(job):
    return job.get("review_contract_version", job.get("review_prompt_version", "s9r-v1"))


def normalize(raw: dict | None, reward: float | None = None, allow_human: bool = False, suspected_scopes=(),
              contract=CURRENT_CONTRACT, allowed_verdicts=None, repros=None) -> dict:
    """Apply the contract to a raw verdict: returns {verdict, raw_verdict, issues, blocking, minor, downgraded,
    label_assessment, checklist, problems}.  verdict None = invalid (structural problem: unknown verdict or
    severity, non-object issue, blocking issue without a fix_kind, verifier reward != 1 when known) — the caller
    retries the review run. An explicit drop with an evidenced blocking issue stands. Otherwise:
    any fundamental one -> drop, otherwise any blocking one -> revise, none -> pass.  The only silent rewrites are
    the contract's own rules (a blocking issue without evidence counts as minor; a leak with evidence is
    blocking); a raw verdict that disagrees with its issues is recorded in problems but does not make the verdict
    invalid, the derived verdict wins."""
    problems = []
    if not isinstance(raw, dict):
        return dict(verdict=None, raw_verdict=None, issues=[], blocking=[], minor=[], downgraded=[], escalated=[],
                    label_assessment={}, checklist={}, summary="", problems=["no verdict"])
    rv = raw.get("verdict")
    if not isinstance(rv, (str, type(None))):
        rv = repr(rv)[:40]                                     # unhashable / odd type: an unknown verdict
    issues, downgraded, escalated, hard = [], [], [], []      # hard: structural problems -> invalid verdict
    if not isinstance(raw.get("issues", []), list):
        problems.append("issues is not a list")
        hard.append("issues")
    for i, it in enumerate(raw.get("issues") or [] if isinstance(raw.get("issues"), list) else []):
        if not isinstance(it, dict):
            problems.append(f"issues[{i}] not an object")
            hard.append(f"issues[{i}]")
            continue
        it = dict(it)
        it.setdefault("id", f"I{i + 1}")
        sev = it.get("severity")
        if sev not in SEVERITIES:
            problems.append(f"{it['id']}: severity {sev!r} not blocking|minor")
            hard.append(it["id"])
            it["severity"] = "minor"
        elif sev == "blocking" and not has_evidence(it.get("evidence")):
            it["severity"] = "minor"
            it["downgraded"] = "blocking without evidence"
            downgraded.append(it["id"])
        if it.get("leak") is True and it["severity"] != "blocking" and has_evidence(it.get("evidence")) and \
                sev in SEVERITIES:
            # a leak of ground truth / answers (any metric, public or hidden) or a way to tamper with the scoring
            # is blocking by contract (S9R validation of e2e-prod-20261109: a public-truth leak was rated minor)
            it["severity"] = "blocking"
            it["escalated"] = "leak is blocking"
            escalated.append(it["id"])
        if it["severity"] == "blocking":
            pc = it.get("problem")
            fk = it.get("fix_kind")
            if fk == "statement" and pc in (None, "statement"):
                it["problem"], pc, fk = "statement", "statement", "local"
            if not isinstance(pc, (str, type(None))) or not isinstance(fk, (str, type(None))):
                problems.append(f"{it['id']}: problem / fix_kind must be strings")
                hard.append(it["id"])
            elif pc in PROBLEM_CLASSES:
                if fk is not None and fk != PROBLEM_CLASSES[pc]:
                    problems.append(f"{it['id']}: fix_kind {fk!r} contradicts problem {pc!r} -> "
                                    f"{PROBLEM_CLASSES[pc]}")
                it["fix_kind"] = PROBLEM_CLASSES[pc]       # the class decides fixability, not the label
            elif pc is not None:
                problems.append(f"{it['id']}: problem {pc!r} not one of {sorted(PROBLEM_CLASSES)}")
                hard.append(it["id"])
            elif fk not in FIX_KINDS:
                problems.append(f"{it['id']}: blocking issue without a problem class (or fix_kind)")
                hard.append(it["id"])
        issues.append(it)
    errors = finding_errors(raw, suspected_scopes, contract, repros)
    hard.extend(errors)
    problems.extend(errors)
    if reward is not None and reward != 1:
        problems.append(f"review verifier reward {reward} (verdict.json failed the structure check)")
        hard.append("reward")
    blocking = [i for i in issues if i["severity"] == "blocking"]
    if allowed_verdicts is None:
        allowed_verdicts = VERDICTS + (ALLOWED_HUMAN if allow_human else ())
    if rv not in allowed_verdicts:
        problems.append(f"verdict {rv!r} not one of {allowed_verdicts}")
        v = None
    elif contract in JOURNAL_CONTRACTS and errors:
        v = None
    elif rv == "drop" and blocking:
        v = "drop"
    elif hard:
        v = None
    elif rv in ALLOWED_HUMAN:
        v = "human"
    elif rv in ("revise", "drop") and not blocking:
        # the reviewer judged a defect but no blocking issue survives the contract (none, or all without
        # evidence): never turned into a pass by the code -> invalid, the review runs again
        problems.append(f"raw verdict {rv!r} without an evidenced blocking issue")
        v = None
    else:
        # the verdict follows from the blocking issues, not from the reviewer's label
        v = "drop" if any(i.get("fix_kind") == "fundamental" for i in blocking) else \
            ("revise" if blocking else "pass")
        if v != rv:
            problems.append(f"raw verdict {rv!r} overridden by the blocking issues' fix_kinds -> {v}")
    return dict(verdict=v, raw_verdict=rv, probe_findings=_obj(raw.get("probe_findings")), issues=issues,
                blocking=[i["id"] for i in blocking],
                minor=[i["id"] for i in issues if i["severity"] == "minor"], downgraded=downgraded,
                escalated=escalated, label_assessment=_obj(raw.get("label_assessment")),
                checklist=_obj(raw.get("checklist")), reference_check=_obj(raw.get("reference_check")),
                summary=str(raw.get("summary") or "")[:2000], problems=problems)


def _obj(v) -> dict:
    """A verdict sub-object as a dict (a reviewer may write a string or a list; treat that as absent)."""
    return v if isinstance(v, dict) else {}


def read_verdict(trial: Path, *, require_verified=False) -> dict | None:
    paths = (trial / VERIFIED_VERDICT, trial / "verifier/verdict.raw.json")
    if require_verified:
        paths = paths[:1]
    for p in paths:
        try:
            v = json.loads(p.read_text())
        except FileNotFoundError:
            if require_verified:
                raise
            continue
        except (ValueError, OSError):
            continue
        return v if v is not None else {"_corrupt": "verdict file holds JSON null"}
    if any(p.is_file() for p in paths):
        # a verdict file was written but cannot be parsed: a (broken) judgment, not missing infrastructure ->
        # normalize() makes it invalid and the review is re-run, then dropped
        return {"_corrupt": "verdict file is not valid JSON"}
    return None


def classify(job_dir: Path, model: str | None, prices: dict, allow_human: bool = False, suspected_scopes=(),
              contract=CURRENT_CONTRACT, allowed_verdicts=None, *, require_verified=False, trial_dirs=None) -> dict:
    """A finished review job: outcome "done" (a verdict file came back; verdict may still be None = invalid,
    retried by routing) or "infra"; cost as for calibration."""
    trials = calib.collect(job_dir, model, prices, trial_dirs=trial_dirs)
    usd, kind, usage = calib.job_cost(trials)
    raw, trial = None, None
    for result in trials:
        t = Path(job_dir) / result["trial"]
        v = read_verdict(t, require_verified=require_verified)
        if v is not None:
            raw, trial = v, t
    last = trials[-1] if trials else {}
    reward = None
    if trial is not None:
        rw = ((json.loads((trial / "result.json").read_text()).get("verifier_result") or {}).get("rewards") or {})
        reward = rw.get("reward")
        reward = float(reward) if isinstance(reward, (int, float)) else 0.0
    repros = read_repros(trial / REPRO_JOURNAL, required=require_verified) if trial and contract in JOURNAL_CONTRACTS else {}
    return dict(outcome="done" if raw is not None else "infra", verdict_raw=raw, verifier_reward=reward, repros=repros,
                verdict=normalize(raw, reward, allow_human, suspected_scopes, contract, allowed_verdicts, repros)
                if raw is not None else None,
                trial=dict(last, job_dir=str(Path(job_dir).resolve()),
                           verdict_trial=trial.name if trial else None),
                minutes=last.get("minutes"), cost_usd=usd, cost_kind=kind, usage=usage, n_trials=len(trials))


# ------------------------------------------------------------------ run records
def route_problem(cfg: dict) -> str | None:
    """A review route that inherits a teacher environment running prepared task copies cannot run a review task
    (built per round from the Dockerfile, never prepared)."""
    src = cfg["calib"]
    if not (cfg.get("review") or {}).get("environment") and calib.role(src, "teacher", "prepared_tasks_dir"):
        return ("the review route would inherit the teacher's environment, which runs prepared task copies "
                "(calib.teacher_prepared_tasks_dir / prepared_tasks_dir); a review task is built per round and has "
                "none: set review.environment / review.launcher / review.harbor_root to a route that builds the "
                "Dockerfile")
    return None


def job_name(item_id: str, rnd: int, attempt: int) -> str:
    return f"tbsgen-{item_id}-review{rnd}" + (f"-a{attempt}" if attempt > 1 else "")


def snapshot_problem(rec: dict) -> str | None:
    """Verify the package embedded in /review and the task that supplies its build context."""
    task = Path(rec["task"])
    pkg = task / "environment/review/pkg"
    if not pkg.is_dir() or calib.pkg_sha(pkg) != rec["pkg_sha"]:
        return "package in the review task differs from the prepared package"
    if rec.get("review_task_sha") and calib.pkg_sha(task) != rec["review_task_sha"]:
        return "review task changed after preparation"
    return None


def bind_launch_snapshot(item_dir: Path, rec: dict, conf: dict) -> str | None:
    if rec.get("launch_attempted") or rec.get("submitted") or rec.get("state") == "launched" or calib.job_started(rec):
        return "review job already started or launch attempted"
    if rec["pkg_sha"] != calib.pkg_sha(item_dir / "pkg"):
        return "package in the review task differs from the current package"
    agents = conf.get("agents") or []
    if len(agents) != 1 or agents[0].get("model_name") != rec["model"]:
        return "job config differs from the prepared review model"
    tasks = conf.get("tasks") or []
    if len(tasks) != 1 or tasks[0].get("path") != rec["task"]:
        return "job config differs from the prepared review task"
    why = snapshot_problem(rec)
    if why:
        return why
    if not rec.get("review_task_sha"):
        # An unstarted intent issued before snapshots were recorded can still bind its verified task.
        rec["review_task_sha"] = calib.pkg_sha(Path(rec["task"]))
    env = agents[0].setdefault("env", {})
    if REVIEW_HASH_ENV not in env:
        # Upgrade unsubmitted configs, including reserved and manually launched jobs.
        env[REVIEW_HASH_ENV] = rec["review_task_sha"]
        write_json(Path(rec["config"]), conf)
    elif env[REVIEW_HASH_ENV] != rec["review_task_sha"]:
        return "job config differs from the prepared review task hash"
    return None


LAUNCHER_NO_HASH = "review:launcher_no_hash"


def remote_hash_problem(rec: dict, trial_dirs: list[Path]) -> str | None:
    """Only the submitted config determines whether the launcher owes a hash for each trial."""
    try:
        conf = json.loads(Path(rec["config"]).read_text())
        agent, = conf["agents"]
        env = agent.get("env", {})
        if not isinstance(env, dict):
            raise ValueError("invalid agent env")
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return "could not read the submitted review job config"
    if REVIEW_HASH_ENV not in env:
        return None
    expected = env[REVIEW_HASH_ENV]
    if not expected or expected != rec.get("review_task_sha"):
        return "job config differs from the prepared review task hash"
    echoes = [json.loads((trial / "result.json").read_text()).get("review_task_sha") for trial in trial_dirs]
    if not all(echoes):
        return LAUNCHER_NO_HASH
    if any(echo != expected for echo in echoes):
        return "remote review task hash differs from the submitted task"
    return None


def prepare(cfg: dict, item_dir: Path, task: Path, rnd: int, attempt: int, epoch: int = 0) -> dict:
    """Intent record for one review run (job config written next to the review task)."""
    rc = review_cfg(cfg)
    c = rc["calib"]
    name = job_name(item_dir.name, rnd, attempt)
    conf = calib.job_config(rc, task, "review", name)
    review_task_sha = calib.pkg_sha(task)
    conf["agents"][0]["env"][REVIEW_HASH_ENV] = review_task_sha
    p = item_dir / "review" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(conf, indent=1))
    p = p.resolve()
    root, launcher = c.get("teacher_harbor_root"), c.get("teacher_launcher")
    command = calib.manual_command(item_dir, name, attempt, cfg.get("config_path"))
    rec = dict(who="review", n=rnd, attempt=attempt, item=item_dir.name, model=c["teacher_model"], job_name=name,
               config=str(p), command=command, state="intent", remote_route=calib.is_remote_launcher(c, launcher),
               submitted=False, ts=time.time(),
               job_dir=str(Path(c["jobs_dir"]) / name), task=str(task.resolve()), outcome=None,
               ledger_stage="S9R", pkg_sha=calib.pkg_sha(task / "environment/review/pkg"),
               review_task_sha=review_task_sha, calib_epoch=epoch)
    if rec["pkg_sha"] != calib.pkg_sha(item_dir / "pkg"):
        rec["blocked"] = "package in the review task differs from the current package"
    if cfg.get("config_path"):
        rec["config_path"] = cfg["config_path"]
    contract = json.loads((task / "tests/review_contract.json").read_text())
    rec.update(review_prompt_version=REVIEW_PROMPT_VERSION, **contract)
    why = calib.network_problem(rc, task, conf) or route_problem(cfg)
    if why:
        rec["blocked" if c.get("allow_submit") else "warning"] = why
    if c.get("allow_submit") and not (launcher and root):
        rec["blocked"] = "calib.allow_submit needs review.launcher/harbor_root (or the teacher's)"
    return rec


# ------------------------------------------------------------------ S8 review revision
def check_calls(src: str) -> list[tuple] | None:
    """(metric, threshold, direction) of every check(...) call in test_outputs.py, each a literal; None when any
    check() argument for name / threshold / direction is not a literal (cannot be proven unchanged) or the source
    does not parse."""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == "check":
            if len(n.args) < 4:
                return None
            vals = []
            for a in (n.args[0], n.args[2], n.args[3]):
                try:
                    vals.append(ast.literal_eval(a))
                except ValueError:
                    return None
            name, thr, d = vals
            if not isinstance(name, str) or not isinstance(thr, (int, float)) or d not in ("<=", ">="):
                return None
            out.append((name, float(thr), d))
    return sorted(out)


def rebinds_check(src: str) -> bool:
    """True unless the only binding of the name `check` (and the only use of `_metrics`) is the module-level
    `from _metrics import check`: any other binding — def / class / assignment / parameter / lambda arg / import /
    alias / global, attribute writes on _metrics — could rescale thresholds at run time while the call literals stay
    the same."""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return True
    ok_import = 0
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if (a.asname or a.name) == "check" or a.name == "check" or a.name == "*":
                    if n.module == "_metrics" and a.name == "check" and a.asname in (None, "check") and \
                            n in tree.body:
                        ok_import += 1
                    else:
                        return True
            if n.module == "_metrics" and any(a.name != "check" for a in n.names):
                return True
        elif isinstance(n, ast.Import):
            if any((a.asname or a.name).split(".")[0] in ("check", "_metrics") or a.name == "_metrics" for a in n.names):
                return True
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == "check":
            return True
        elif isinstance(n, ast.arg) and n.arg == "check":
            return True
        elif isinstance(n, ast.Name) and n.id in ("check", "_metrics") and not isinstance(n.ctx, ast.Load):
            return True
        elif isinstance(n, ast.Name) and n.id == "_metrics":
            return True
        elif isinstance(n, (ast.Global, ast.Nonlocal)) and "check" in n.names:
            return True
        elif isinstance(n, ast.alias) and n.asname == "check" and n.name != "check":
            return True
        elif isinstance(n, ast.Attribute) and n.attr == "check" and not isinstance(n.ctx, ast.Load):
            return True
        elif isinstance(n, ast.Call) and getattr(n.func, "id", None) in ("setattr", "globals", "exec", "eval",
                                                                         "__import__", "vars", "locals"):
            return True
    return ok_import != 1


def runtime_thresholds(metrics_jsonl: Path) -> list[tuple] | None:
    """(metric, threshold, direction) as the verifier's check() recorded them at run time (non-aux lines)."""
    try:
        rows = [json.loads(x) for x in metrics_jsonl.read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        return None
    return sorted({(r["name"], float(r["threshold"]), r["direction"]) for r in rows
                   if not r.get("aux") and "threshold" in r})


def pkg_data_hash(pkg: Path) -> str | None:
    """Hash of the packaged data, hidden inputs and truth (environment/data, tests/hidden, tests/truth) without
    README* format notes: a review revision may rewrite the notes, never the data.  A hidden/truth subtree the
    official layout ships as a .tar contributes the archive, which is a pure function of the same files."""
    import hashlib
    if not pkg.is_dir():
        return None
    h = hashlib.sha256()
    for rel, data in official.content_entries(pkg):   # layout-independent (packed archives, canary lines)
        h.update(rel.encode())
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()[:16]


def locked_signature(thresholds: dict) -> list[tuple]:
    return sorted((k, float(v["threshold"]), v["direction"]) for k, v in thresholds.items())


def revision_review(task: Path, patch: dict[str, str], depgraph: dict, thresholds: dict | None = None) -> dict:
    """Mechanical preservation review of a review-driven revision.  Paths are checked first (nothing is written for
    a patch with a bad path); then the S8 rules (repair.review); then: only REVISION_PATHS may change, and the
    check() calls of the revised test_outputs.py must be literal and equal to the locked thresholds.json, metric by
    metric (threshold value and direction)."""
    from . import repair
    reasons = []
    for rel in patch:
        if not revision_path_ok(rel):
            reasons.append(f"path not allowed in a review revision: {rel!r}")
    if reasons:
        return dict(ok=False, reasons=reasons, files=sorted(patch), method="review-revision-v2")
    if GATING_PATH in patch and patch[GATING_PATH].strip().lower() not in ("true", "false"):
        return dict(ok=False, reasons=[f"{GATING_PATH} must be exactly true or false"], files=sorted(patch),
                    method="review-revision-v2")
    patch = {k: v for k, v in patch.items() if k != GATING_PATH}
    if not patch:                                   # only the gating flag: nothing for the S8 code rules to check
        return dict(ok=True, reasons=[], files=[GATING_PATH], method="review-revision-v2")
    rv = repair.review(task, patch, depgraph)
    reasons = list(rv["reasons"])
    t = "tests/test_outputs.py"
    if t in patch and rebinds_check(patch[t]):
        reasons.append("test_outputs.py defines, wraps or re-imports check (only `from _metrics import check`)")
    if t in patch:
        sig = check_calls(patch[t])
        if sig is None:
            reasons.append("test_outputs.py check() arguments are not all literals (thresholds cannot be verified)")
        elif thresholds is not None and sig != locked_signature(thresholds):
            reasons.append("test_outputs.py check() metrics/thresholds/directions differ from the locked thresholds")
        elif thresholds is None and (task / t).exists() and sig != check_calls((task / t).read_text()):
            reasons.append("test_outputs.py check() metrics/thresholds/directions changed")
    return dict(rv, ok=not reasons, reasons=reasons, method="review-revision-v2")


def files_for_revision(item_dir: Path, max_chars: int = 90000) -> str:
    task = item_dir / "task"
    want = ["instruction.md", "tests/test_outputs.py", "tests/measure.py", "generator/generate.py",
            "solution/solve.py"]
    out, n = [], 0
    for rel in want:
        p = task / rel
        if p.exists():
            body = p.read_text()
            tag = " (read-only: do not change)" if rel == "solution/solve.py" else ""
            out.append(f"=== FILE: {rel}{tag} ===\n{body}")
            n += len(body)
            if n > max_chars:
                break
    pd = official.data_path(item_dir / "pkg")
    for p in sorted(pd.glob("README*")) if pd.exists() else []:
        out.append(f"=== FILE (generated by generator/generate.py, read-only copy): environment/data/{p.name} ===\n"
                   + p.read_text()[:12000])
    return "\n".join(out)


def lock_compare(locked: dict, fresh: dict) -> dict:
    """Per metric: locked vs freshly derived threshold, and whether the fresh one would be looser."""
    out = {}
    for k, v in (locked or {}).items():
        f = (fresh or {}).get(k) or {}
        a, b, d = v.get("threshold"), f.get("threshold"), v.get("direction")
        looser = None
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            looser = (b > a) if d == "<=" else (b < a)
        out[k] = dict(locked=a, fresh=b, direction=d, fresh_would_be_looser=looser)
    return out

# ------------------------------------------------------- scoring-only revision / re-score
def scoring_only(patch: dict) -> bool:
    """True when a review revision (or a shared-verifier regate) changed only the grader: the statement, the data,
    the thresholds and the reference solution are untouched, so the kept calibration can be re-scored with the
    new grader instead of being archived (the deliverables do not depend on the grader)."""
    # the resource-metric gating flag only changes how the verifier decides (tests/_metrics.py), not the task
    return bool(patch) and all(rel in GRADER_PATHS or rel == GATING_PATH for rel in patch)


def save_deliverable(item_dir: Path, job_name: str, src: Path, note: str = "") -> Path:
    """Register a run's saved deliverable (its /app/output, e.g. re-played from the agent trace by the operator)
    for re-scoring: items/<id>/calib/deliverables/<job_name>/ + provenance.json."""
    d = item_dir / "calib" / "deliverables" / job_name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(src, d, symlinks=False)
    (d / ".." / f"{job_name}.provenance.json").write_text(json.dumps(
        dict(job_name=job_name, src=str(Path(src).resolve()), note=note[:500], ts=time.time()), indent=1))
    return d


def rescore_run(cfg: dict, item_dir: Path, run: dict) -> dict:
    """Run the packaged verifier (pkg/tests, the new grader) on a run's saved deliverable in the local sandbox.
    -> {ok, reward, passed} — ok=False when the sandbox could not run (infrastructure, not a label change)."""
    from . import runner
    pkg = item_dir / "pkg"
    d = item_dir / "calib" / "deliverables" / run["job_name"]
    if not d.is_dir() or not (official.tests_path(pkg) / "test.sh").exists():
        return dict(ok=False, why="no saved deliverable", reward=None, passed=None)
    work = item_dir / "runs" / f"rescore-{run['job_name']}"
    official.stage_tests(pkg, work / "tests")     # packed subtrees extracted for a host-side run
    logs = work / "logs"
    if logs.exists():
        shutil.rmtree(logs)
    logs.mkdir(parents=True)
    logs.chmod(0o777)
    settle = float(cfg["gen"].get("verifier_settle_sec", 1.0))
    from .spec import is_resource_metric
    spec = runner.task_spec(item_dir / "task") or {}
    budget = runner.timing_budget(cfg, spec)
    r = runner.taskimage.run(cfg, item_dir, [(d, "/src/output", "ro"), (work / "tests", "/src/tests", "ro"),
                                           (logs, "/logs/verifier", "rw"),
                                           (official.data_path(pkg), "/src/data", "ro")],
                           runner.verifier_pre(item_dir) + f"cd /tests && bash /tests/test.sh; rc=$?; sleep {settle:g}; exit $rc",
                           int(cfg["gen"]["test_timeout"] + budget), f"tbsgen-rescore-{run['job_name']}", root=True)
    rf = logs / "reward.txt"
    reward = rf.read_text().strip() if rf.exists() and not rf.is_symlink() else None
    if reward is None:                  # the verifier never finished (sandbox / docker trouble): not a re-score
        return dict(ok=False, why=f"verifier wrote no reward (rc {r.get('rc')})", reward=None, passed=None,
                    rc=r.get("rc"), err=(r.get("err") or "")[-300:])
    return dict(ok=True, reward=reward, passed=reward == "1", rc=r.get("rc"), err=(r.get("err") or "")[-300:])


def rescore_item(cfg: dict, item_dir: Path, runs: list) -> dict:
    """Re-score every decisive run of the kept calibration with the new grader.  A run without a saved
    deliverable keeps its outcome only when it produced no deliverable at all (NO_OUTPUT_TYPES — the S7 nop gate
    proves the new grader fails an empty output).  -> {keep, checked, missing, changed, details}"""
    checked, missing, changed, details = 0, [], [], []
    for r in runs or []:
        if r.get("outcome") not in ("pass", "fail"):
            continue                                    # infra / unsettled runs never decided the label
        was_pass = r.get("outcome") == "pass"
        d = item_dir / "calib" / "deliverables" / r.get("job_name", "")
        if not d.is_dir():
            if not was_pass and r.get("result_type") in NO_OUTPUT_TYPES:
                details.append(dict(job=r.get("job_name"), kept="no deliverable was produced", outcome=r.get("outcome")))
                continue
            missing.append(r.get("job_name"))
            continue
        res = rescore_run(cfg, item_dir, r)
        checked += 1
        if not res.get("ok"):
            missing.append(r.get("job_name"))
            details.append(dict(job=r.get("job_name"), error=res.get("why")))
            continue
        if res["passed"] != was_pass:
            changed.append(dict(job=r.get("job_name"), was=was_pass, now=res["passed"], reward=res.get("reward")))
        else:
            details.append(dict(job=r.get("job_name"), outcome=r.get("outcome"), reward=res.get("reward")))
    return dict(keep=not missing and not changed, checked=checked, missing=missing, changed=changed, details=details)


# ------------------------------------------------------------------ batch summary
def summary(P, sample_n: int = 3, seed: int = 0) -> dict:
    """`tbsgen review summary`: this batch's review outcome.  Verdicts are the routed (derived) verdicts.
    -> verdict counts, blocking-issue distribution (problem class / checklist category / fix kind), drop reasons,
    per-item rounds and revisions, a random sample of passed items with the paths of their review records (for spot
    checks), the blocklist auto-recheck decisions, and alerts {kind, msg}: drop rate over
    review.summary_alerts.drop_rate, two reviews of the same package that disagree, invalid verdicts, review:infra
    parks."""
    import random as _random
    cfg = P.cfg
    alert_cfg = (cfg.get("review") or {}).get("summary_alerts") or {}
    per_item, verdict_counts, fix_kinds, drop_reasons, rounds, categories, problems_ = {}, {}, {}, {}, {}, {}, {}
    invalid, contradictions = 0, []
    for it in P.store.items():
        st = it.state
        verdicts = sorted(it.p("review").glob("r*/*.verdict.json")) if it.p("review").exists() else []
        if not verdicts and not it.p("review", "runs.json").exists():
            continue                                  # never reviewed
        v = read_json(it.p("review", "verdict.json"), None) or {}
        nv = v.get("_normalized") or {}
        verdict = nv.get("verdict")
        per_item[it.item_id] = dict(stage=st.get("stage"), status=st.get("status"), label=st.get("calib_label"),
                                    reason=st.get("reason"), verdict=verdict,
                                    rounds=int(st.get("review_round") or 1),
                                    revisions=int(st.get("review_revisions") or 0))
        verdict_counts[verdict or "none"] = verdict_counts.get(verdict or "none", 0) + 1
        n = int(st.get("review_revisions") or 0)
        rounds[n] = rounds.get(n, 0) + 1
        n_inv = sum(1 for x in read_json(it.p("review", "runs.json"), []) or [] if x.get("outcome") == "invalid")
        per_item[it.item_id]["invalid_verdicts"] = n_inv
        invalid += bool(n_inv)
        # two reviews of the same package (same pkg hash and calibration epoch) that reached different verdicts
        by_pkg: dict = {}
        for p in verdicts:
            vv = read_json(p, {}) or {}
            r = (vv.get("_normalized") or {}).get("verdict")
            if r is not None:
                by_pkg.setdefault((vv.get("pkg_sha"), vv.get("calib_epoch")), []).append((p.parent.name, r))
        for (sha, ep), vs in by_pkg.items():
            if len({r for _, r in vs}) > 1:
                contradictions.append(dict(item=it.item_id, pkg_sha=sha, calib_epoch=ep, verdicts=vs))
        for i in nv.get("issues") or []:
            if i.get("severity") == "blocking":
                k = i.get("fix_kind") or "unknown"
                fix_kinds[k] = fix_kinds.get(k, 0) + 1
                cat = CATEGORIES.get(str(i.get("category") or "")[:1], "other")
                categories[cat] = categories.get(cat, 0) + 1
                pc = i.get("problem") or "unclassified"
                problems_[pc] = problems_.get(pc, 0) + 1
        if st.get("status") == "dropped":
            key = str(st.get("reason") or "").split(" (")[0][:80]
            drop_reasons[key] = drop_reasons.get(key, 0) + 1
    reviewed = len(per_item)
    dropped = sum(1 for x in per_item.values() if x["status"] == "dropped")
    rate = (dropped / reviewed) if reviewed else 0.0
    alerts = []
    lim = float(alert_cfg.get("drop_rate", 0.5))
    if reviewed and rate > lim:
        alerts.append(dict(kind="drop_rate", msg=f"drop rate {dropped}/{reviewed} ({rate:.0%}) > {lim:.0%} "
                                                 "(review.summary_alerts.drop_rate)"))
    for c in contradictions:
        alerts.append(dict(kind="contradiction", msg=f"{c['item']}: reviews of the same package disagree "
                                                     f"{c['verdicts']}"))
    if invalid:
        alerts.append(dict(kind="invalid", msg=f"{invalid} item(s) with invalid (re-run) verdicts"))
    infra = sum(1 for x in per_item.values() if str(x["reason"] or "").startswith("review:infra"))
    if infra:
        alerts.append(dict(kind="review_infra", msg=f"{infra} item(s) parked review:infra"))
    passes = sorted(i for i, x in per_item.items() if x["verdict"] == "pass")
    sample = sorted(_random.Random(seed).sample(passes, min(sample_n, len(passes)))) if passes else []

    def records(iid):
        d = P.store.root / "items" / iid / "review"
        return [str(d / "verdict.json"), str(d / "runs.json")] + [str(p) for p in sorted(d.glob("r*/*.verdict.json"))]
    from . import blocklist as _bl
    bst = _bl.load_state(P.store)
    bl = {name: dict(lifted=bool(r.get("lifted")), lifted_rate=r.get("lifted_rate"),
                     trials={o: sum(1 for t in r.get("trials") or [] if t.get("outcome") == o)
                             for o in ("ok", "fail", "pending", "void")},
                     last_kept=(r.get("kept") or [None])[-1])
          for name, r in (bst.get("rules") or {}).items()}
    bl_events = [e for e in P.store.events() if e.get("kind") in ("blocklist_lifted", "blocklist_kept")][-20:]
    return dict(items=reviewed, verdicts=verdict_counts, drop_rate=round(rate, 4), alerts=alerts,
                blocking_problems=problems_, blocking_categories=categories, blocking_fix_kinds=fix_kinds,
                drop_reasons=drop_reasons, revisions_histogram=rounds, invalid=invalid,
                contradictions=contradictions, review_infra_parked=infra,
                pass_sample=[dict(item=i, records=records(i)) for i in sample],
                blocklist=bl, blocklist_events=bl_events, per_item=per_item)
