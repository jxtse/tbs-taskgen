"""Stage handlers S6C, S7, S8, PKG, S9, S9R, S10."""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
import tomllib
from pathlib import Path

import shutil

from . import calib, difficulty, failclass, gates, official, package, prereview_flow, repair, review, runner
from .models import parse_files
from .prompts import METRICS_API, S6C_TESTS, S8_EXPLOIT, S8_REPAIR, S8_REVIEW, SYSTEM
from .stages_a import _write_files, chat_files, save_raw
from .statement import quote_block
from .state import item_lock, gate_attempts, latest_gate_report, passed_gate_attempt, passed_gate_report, read_json, write_json


def render_test_outputs(thr: dict) -> str:
    """Deterministically generate tests/test_outputs.py from S6B thresholds without an LLM call."""
    import re
    lines = [
        '"""Auto-generated deterministic verifier test suite (S6C fast-path)."""',
        "from measure import compute",
        "from _metrics import check",
        "",
        "_CACHED_METRICS = None",
        "",
        "",
        "def _computed_metrics():",
        "    global _CACHED_METRICS",
        "    if _CACHED_METRICS is None:",
        "        _CACHED_METRICS = compute()",
        "    return _CACHED_METRICS",
        "",
    ]
    used_names: set[str] = set()
    for name, entry in thr.items():
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_") or "metric"
        fn = f"test_{safe}"
        idx = 2
        while fn in used_names:
            fn = f"test_{safe}_{idx}"
            idx += 1
        used_names.add(fn)
        lines += [
            "",
            f"def {fn}():",
            "    m = _computed_metrics()",
            f"    check({name!r}, m[{name!r}], {entry['threshold']!r}, {entry['direction']!r})",
            "",
        ]
    return "\n".join(lines)


def _measure_has_compute(measure_path: Path) -> bool:
    import ast
    try:
        tree = ast.parse(measure_path.read_text(errors="replace"))
    except (OSError, SyntaxError):
        return False
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "compute":
            a = n.args
            req_pos = len(a.posonlyargs) + len(a.args) - len(a.defaults)
            req_kw = sum(1 for d in a.kw_defaults if d is None)
            if req_pos == 0 and req_kw == 0:
                return True
    return False


def _can_deterministic_s6c(cfg: dict, it, task: Path) -> bool:
    from .statement import statement_body
    if not (cfg.get("gen") or {}).get("deterministic_s6c", False):
        return False
    if it.state.get("regen_6c_full"):
        return False
    ins = task / "instruction.md"
    meas = task / "tests" / "measure.py"
    if not (ins.is_file() and not ins.is_symlink() and meas.is_file() and not meas.is_symlink()):
        return False
    if not statement_body(ins.read_text(errors="replace")):
        return False
    if not _measure_has_compute(meas):
        return False
    authored = it.state.get("s5g_authored_exploits")
    digests = it.state.get("s5g_authored_digests")
    if not isinstance(authored, list) or not authored or not isinstance(digests, dict):
        return False
    baselines = task / "baselines"
    if not baselines.is_dir():
        return False
    expected_rels = {"instruction.md", "tests/measure.py"}
    for name in authored:
        if not isinstance(name, str) or "/" in name or ".." in name or not name.startswith("exploit_") or not name.endswith(".py"):
            return False
        p = baselines / name
        if not (p.is_file() and not p.is_symlink() and p.stat().st_size > 0):
            return False
        expected_rels.add(f"baselines/{name}")
    # Any additional/untracked exploit or edited statement/measure/exploit invalidates deterministic provenance
    actual_exploits = {f"baselines/{p.name}" for p in baselines.glob("exploit_*.py") if p.is_file()}
    if actual_exploits != {f"baselines/{n}" for n in authored}:
        return False
    if set(digests) != expected_rels:
        return False
    for rel, expected_sha in digests.items():
        p = task / rel
        if not (p.is_file() and not p.is_symlink()):
            return False
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected_sha:
            return False
    return True


def s6c(P, it):
    spec = read_json(it.p("_spec", "spec.json"))
    th = read_json(it.p("thresholds.json"))
    meas = read_json(it.p("S6A_measure.json"))
    task = it.p("task")
    if not (task / "tests" / "test_outputs.py").exists() or it.state.get("regen_6c"):
        thr = {k: {"threshold": v["threshold"], "direction": v["direction"]} for k, v in th["thresholds"].items()}
        if _can_deterministic_s6c(P.cfg, it, task):
            body = render_test_outputs(thr)
            tests_dir = task / "tests"
            tests_dir.mkdir(parents=True, exist_ok=True)
            write_json(it.p("S6C_calls.json"), [dict(mode="deterministic", metrics=sorted(thr),
                                                     exploits=list(it.state.get("s5g_authored_exploits") or []))])
            tmp = tests_dir / "test_outputs.py.tmp"
            tmp.write_text(body)
            tmp.replace(tests_dir / "test_outputs.py")
            it.state.pop("regen_6c", None)
            it.state["s6c_mode"] = "deterministic"
            it.save()
            it.advance("S6C", "S7")
            return
        g = spec["depgraph"]
        user = S6C_TESTS.format(spec=json.dumps(spec, indent=1),
                                measure=json.dumps({k: meas[k] for k in ("ref", "mid", "naive")}),
                                thresholds=json.dumps(thr), mid_drop=g.get("mid_drop"), naive_drop=g.get("naive_drop"),
                                hours=P.cfg["package"]["agent_hours"])
        if P.cfg["package"].get("no_time_budget"):
            user = user.replace(f"; time budget\n  {P.cfg['package']['agent_hours']} h.",
                                "; no agent time budget (the\n  harness sets the time limit).")
        # S6C rewrites the whole statement: name the S5G quotes S7 checks word for word, or a paraphrase of a
        # correctly disclosed assumption fails assumptions_stated and S8 cannot see what the original wording was
        user += quote_block(spec.get("generator_assumptions", []))
        need = {"tests/test_outputs.py", "instruction.md"}
        files, log = chat_files(P, it, "tests", "S6C", user, need, max_tokens=P.cfg["gen"].get("s6c_max_tokens"),
                                need_prefix=("baselines/exploit_",))
        write_json(it.p("S6C_calls.json"), log)
        if not need <= set(files) or not any(f.startswith("baselines/exploit_") for f in files):
            write_json(it.p("S6C_error.json"), dict(got=sorted(files), calls=log))
            return it.finish("dropped", "s6c_missing_files")
        bad = _write_files(task, files, ("tests/test_outputs.py", "instruction.md", "baselines/exploit_"))
        it.state.pop("regen_6c", None)
        it.state.pop("regen_6c_full", None)
        it.state.pop("s5g_authored_digests", None)
        it.state.pop("s5g_authored_exploits", None)
        it.state["s6c_mode"] = "llm"
        it.state["s6c_rejected_paths"] = bad
        it.save()
    it.advance("S6C", "S7")


def s7(P, it):
    if it.p("_spec", "author_code.json").exists():
        from . import codeagent
        why = codeagent.env_ok(P.cfg)
        if why:
            if it.state.get("prereview_pending"):
                return prereview_flow.reject(it, "S7: " + why)
            return it.finish("paused", f"code:config:{why}", paused_stage="S7")
    spec = read_json(it.p("_spec", "spec.json"))
    th = read_json(it.p("thresholds.json"))["thresholds"]
    hround = int(it.state.get("harden_round", 0)) if it.state.get("harden_active") else 0
    if (it.p("_spec", difficulty.DESIGN_FILE).exists() or hround) and not it.state.get("thresholds_locked"):
        # (a review revision / regate never changes the science, so the design is not re-checked there)
        mode = difficulty.dcfg(P.cfg).get("design_gate", "block")
        if mode != "off" or hround:
            try:
                prof = difficulty.load_profile(P.cfg)
            except (OSError, ValueError):
                prof = None
            # a hardening round needs the measured levers for its preferred-lever check even with design_gate="off"
            chk = difficulty.check_lever_separation(it.dir, spec, th, prof) \
                if it.p("_spec", difficulty.DESIGN_FILE).exists() and (mode != "off" or hround) \
                else dict(ok=True, problems=[])
            hp = difficulty.check_hardening(it.dir, hround) if hround else []
            if hround and it.p("_spec", difficulty.DESIGN_FILE).exists():
                hp = hp + difficulty.preferred_problem(chk, prof, hround)
            if mode == "off":
                chk = dict(chk, ok=True, problems=[], off_problems=chk["problems"])   # off: only hp blocks
            chk = dict(chk, ok=chk["ok"] and not hp, problems=list(chk["problems"]) + hp, hardening=hp)
            write_json(it.p("gates", "difficulty.json"), dict(chk, mode=mode, ts=time.time()))
            if not chk["ok"] and (mode == "block" or hp):
                if it.state.get("prereview_pending"):
                    return prereview_flow.reject(it, "S7: difficulty_design")
                P.store.event("difficulty_design_failed", item=it.item_id, problems=chk["problems"][:5],
                              harden_round=it.state.get("harden_round", 0))
                write_json(it.p("S6_failure.json"), dict(why="difficulty_design", info=chk))
                from .stages_a import _agent_reauthor
                if not it.state.get("difficulty_reauthored") and _agent_reauthor(P, it, "difficulty_design"):
                    if it.state.get("stage") == "S5G":
                        it.state["difficulty_reauthored"] = True
                        it.save()
                    return None
                return it.finish("dropped", "difficulty_design_unproven")
    attempts = gate_attempts(it.p("gates"))
    if attempts:
        counters = it.state.setdefault("attempts", {})
        counters["S7"] = max(counters.get("S7", 0), int(attempts[-1].stem[8:]))
    n = it.bump("S7")
    rep = gates.run_gates(P.cfg, it.dir, spec, th, n)
    write_json(it.p("gates", f"attempt-{n}.json"), rep)
    if rep["ok"]:
        it.state["gates_attempt"] = n
        return it.advance("S7", "PKG", attempt=n)
    if it.state.get("prereview_pending"):
        return prereview_flow.reject(it, "S7: " + ", ".join(rep["blocking"] + rep["nonblocking"]))
    if rep["blocking"]:
        it.state["repair_from"] = "gates:" + ",".join(rep["blocking"])
        it.save()
        return it.goto("S8", it.state["repair_from"])
    it.finish("dropped", "nonblocking_unfixable:" + ",".join(rep["nonblocking"]))


def s8(P, it):
    if it.state.get("prereview_pending"):
        return prereview_flow.revise(P, it, _request_revision_patch)
    if str(it.state.get("repair_from", "")).startswith("review:") or it.state.get("review_revision_pending"):
        return _s8_review(P, it)
    if it.state.get("environment_repair_pending"):
        return _apply_environment_repair(it)
    reason = str(it.state.get("repair_from", ""))
    gate_log = latest_gate_report(it.p("gates"))
    if it.state.get("repair_from") == "gates:exploit_valid":
        return _s8_exploits(P, it)
    if it.state.get("thresholds_locked"):
        # A locked regate (not a post-revision S9R round) that fails ONLY statement-hygiene gates
        # (e.g. legacy tasks migrated onto s7-probes-v4) gets a bounded statement-only S8 repair that
        # may touch only instruction.md, keeping thresholds, data, reference, and tests locked.
        blocking_gates = set((gate_log or {}).get("blocking") or [])
        stmt_only_gates = {"thresholds_hidden", "statement_no_recipe", "statement_clean",
                           "threshold_format", "assumptions_stated", "statement_length"}
        if (blocking_gates and blocking_gates <= stmt_only_gates
                and not it.state.get("post_revision") and not it.state.get("review_revision_pending")):
            return _s8_locked_statement_repair(P, it, gate_log)
        # a gate failed after a review revision or a regate: the ordinary S8 may change the reference / baselines
        # and is not bound by the revision limit, so it must not run — the review revision is retried (feedback)
        # while rounds remain, else the item is dropped (review.allow_human restores the old park)
        why = f"after the review revision: {it.state.get('repair_from')}"
        oc = (gate_log.get("details") or {}).get("output_contract")
        if oc and not oc.get("ok"):
            # compact per-file difference first, so the budget never cuts the columns that matter
            diff = {f: dict(missing_in_statement=sorted(set(m["reference"]) - set(m["stated"])),
                            not_in_reference=sorted(set(m["stated"]) - set(m["reference"])), line=m.get("line"))
                    for f, m in (oc.get("mismatch") or {}).items()}
            why += " output_contract mismatch (statement vs reference header): " + json.dumps(diff)[:1700]
        return _revision_retry(P, it, why)
    rounds = it.state.get("repair_rounds", 0)
    if rounds >= P.cfg["gates"]["max_repair_rounds"]:
        return it.finish("dropped", f"repair_limit:{it.state.get('repair_from')}")
    task = it.p("task")
    spec = read_json(it.p("_spec", "spec.json"))
    if not gate_log or not reason.startswith("gates:"):
        gate_log = read_json(it.p("S6_failure.json"))
    slim = json.dumps(_slim(gate_log), default=str)[:20000]
    files = repair.files_for_repair(task, gate_log)
    graph = json.dumps(spec["depgraph"])
    options = {}
    if rounds and P.cfg["gen"].get("prompt_cache", False):
        options["cached_prefix"] = f"{METRICS_API}\nDependency graph (fixed): {graph}\nCurrent files:\n{files}\n"
        graph, files, api = "(shown above)", "(shown above)", ""
    else:
        api = METRICS_API
    user = S8_REPAIR.format(gates=slim, depgraph=graph, files=files, metrics_api=api)
    if "assumptions_stated" in (gate_log or {}).get("blocking", []):
        user += quote_block(spec.get("generator_assumptions", []))
    r = P.client("repair").chat(SYSTEM, user, stage="S8", item=it.item_id,
                                max_tokens=P.cfg["gen"].get("s6a_max_tokens"), **options)
    save_raw(it, "S8", r)
    patch = parse_files(r.text, truncated=r.stop_reason == "max_tokens")
    rv = repair.review(task, patch, spec["depgraph"])
    d = it.p("repair", f"round-{rounds + 1}")
    d.mkdir(parents=True, exist_ok=True)
    if rv["ok"]:
        archive = d / "patch"
        if any((archive / rel).resolve() != archive.absolute() / rel for rel in patch):
            rv["ok"] = False
            rv["reasons"].append("unsafe patch archive destination")
    write_json(d / "review.json", rv)
    if rv["ok"]:
        repair.apply(archive, patch)
    else:
        write_json(d / "rejected.json", patch)
    it.state["repair_rounds"] = rounds + 1
    if rv["ok"] and any(Path(rel).parts[0] == "environment" for rel in patch):
        it.state["environment_repair_pending"] = sorted(patch)
        it.save()
        return _apply_environment_repair(it)
    it.save()
    if not rv["ok"] or not patch:
        return it.goto("S8", "repair_rejected:" + ";".join(rv["reasons"] or ["empty patch"]))
    repair.apply(task, patch)
    back = "S6A_run" if not str(it.state.get("repair_from", "")).startswith("gates:") else "S7"
    it.goto(back, f"repaired round {rounds + 1}")


def _apply_environment_repair(it):
    rnd = it.state["repair_rounds"]
    archive = it.p("repair", f"round-{rnd}", "patch")
    patch = {rel: (archive / rel).read_bytes().decode() for rel in it.state["environment_repair_pending"]}
    it.p("S6I_image.json").unlink(missing_ok=True)
    for field in ("image_digest", "image_tag", "image_manifest", "inventory", "inventory_hash", "image_resume_stage"):
        it.state.pop(field, None)
    repair.apply(it.p("task"), patch)
    it.state.pop("environment_repair_pending")
    try:
        return it.goto("S6I", f"environment repaired round {rnd}")
    except OSError:
        it.load()
        raise


_POST_PROBE_STAGES = ("S8", "PKG", "S9", "S9R", "S10")


def _remote_parked(it):
    return it.state.get("status") == "parked" and str(it.state.get("reason", "")).startswith("remote_unknown: ")


def legacy_report_id(it):
    if _remote_parked(it):
        return None
    if (it.state.get("stage") == "S8" and it.p("pkg/task.toml").is_file()
            and str(it.state.get("repair_from", "")).startswith("review:")
            and not it.state.get("review_revision_pending")):
        return None  # S8 owns this revision, including retry of a failed locked measurement.
    if it.state.get("stage") not in _POST_PROBE_STAGES or it.state.get("status") in ("done", "dropped"):
        return None
    attempt = passed_gate_attempt(it.state)
    if attempt is not None and it.state["stage"] != "S8":
        report = it.p("gates", f"attempt-{attempt}.json")
    else:
        reports = gate_attempts(it.p("gates"))
        if not reports:
            return None
        report = reports[-1]
    if gates.current_probe_report(read_json(report)) and (attempt is not None or it.state["stage"] == "S8"):
        return None
    # An attempt number can be reused by another hardening round.
    report_id = f"{report.stem}:{_sha_file(report) if report.exists() else 'missing'}"
    if not any(r.get("probe_report_id") == report_id for r in it.state.get("regates", [])):
        return report_id
    return None


def _job_runs(cfg, it, stage):
    """Read active runs, recovering the route of records written before remote_route existed."""
    directory = "review" if stage == "S9R" else "calib"
    runs = read_json(it.p(directory, "runs.json"), [])
    for rec in runs:
        if rec.get("outcome") is not None:
            continue
        rec.setdefault("item", it.item_id)
        rec.setdefault("ledger_stage", stage)
        if "remote_route" not in rec:
            c = cfg["calib"]
            launcher = rec.get("launcher_script")
            if not launcher and stage == "S9R":
                launcher = cfg["review"].get("launcher") or c.get("teacher_launcher")
            elif not launcher:
                launcher = calib.role_launcher(c, rec.get("who"))
            rec["remote_route"] = calib.is_remote_launcher(c, launcher)
    return runs


def migrate_probe_report(P, it):
    if not legacy_report_id(it):
        return False
    with item_lock(it):
        it.load()
        report_id = legacy_report_id(it)
        if not report_id:
            return True  # another worker already moved this item
        stage = it.state["stage"]
        if stage == "S8" and it.state.get("review_revision_pending"):
            _finish_revision(P, it, it.state["review_revision_pending"])
            return True
        if stage in ("S9", "S9R"):
            records = _job_runs(P.cfg, it, stage)
            save = _save_review if stage == "S9R" else _save_run
            held = False
            changed = False
            ready = []
            for rec in records:
                if stage == "S9R" and _received_drop(it, rec):
                    _route_review(P, it, rec, rec["n"])
                    return True
                if rec.get("outcome") is None:
                    if calib.remote_job(rec, P.ledger):
                        previous = (rec.get("state"), it.state["status"])
                        action = _reconcile_remote(P, it, rec, save)
                        changed |= previous != (rec.get("state"), it.state["status"])
                        if action == "awaiting_ingest":
                            ready.append(rec)
                    elif not (rec.get("state") == "launched" or rec.get("launch_attempted") or calib.job_started(rec)):
                        _cancel_probe_job(P, it, rec, save)
                    elif rec.get("state") == "intent" and calib.job_started(rec):
                        # Account for an existing submission without admitting another launch.
                        cfg = review.review_cfg(P.cfg) if stage == "S9R" else P.cfg
                        calib.adopt_started(cfg, rec, P.ledger, lambda r: save(it, r))
                    elif rec.get("state") != "launched":
                        rec["state"] = "launched"
                        save(it, rec)
                    if rec.get("state") == "remote_unknown":
                        held = True
            if held:
                for rec in records:
                    if rec.get("outcome") is None and not calib.remote_job(rec, P.ledger):
                        jd = Path(rec["job_dir"])
                        if (read_json(jd / "result.json", {}) or {}).get("finished_at"):
                            ready.append(rec)
                        elif calib.launcher_failed(rec, P.cfg["calib"]) or calib.launcher_died(rec, P.cfg["calib"]):
                            if (jd / "config.json").exists() or (jd / "result.json").exists() or any(jd.glob("*/result.json")):
                                _settle_dead_job(P, it, rec, save=save)
                            else:
                                _cancel_probe_job(P, it, rec, save)
                            changed = True
                for rec in ready:
                    try:
                        _ingest_run(P, it, rec, stage, Path(rec["job_dir"]))
                    except (ValueError, OSError) as exc:
                        P.store.event("probe_ingest_deferred", item=it.item_id, job=rec["job_name"], error=str(exc))
                        continue
                    return True
                return True if changed else "skipped"
            if any(rec.get("outcome") is None for rec in records):
                it.state["probe_migration_job_stage"] = stage
        _regate(P, it, "probe_policy_migration", False, report_id)
        return True


def _settle_not_launched(P, it, rec, save, why, *, confirmed=False):
    if not confirmed and calib.remote_job(rec, P.ledger):
        return _reconcile_remote(P, it, rec, save)
    stage = rec.get("ledger_stage") or ("S9R" if save is _save_review else "S9")
    rec["ledger_call"] = P.ledger.cancel_unstarted_job(
        it.item_id, stage, calib.reservation_key(rec, it.item_id, stage), rec.get("ledger_call"), "not_launched")
    rec.update(state="launch_failed", outcome="infra", result_type="infra", cost_usd=0.0,
               cost_kind="not_launched", error=why)
    _mark_refused(P, it, rec, stage)
    save(it, rec)


def _siblings_live(P, it, stage, rec) -> bool:
    """Other runs of this item's stage are still out: an ambiguous run of one of them must not park the item while
    the rest of its wave can still be ingested (calib.policy ds4 launches several runs at once)."""
    return any(r.get("job_name") != rec.get("job_name") and calib.pending_launcher(r, P.ledger)
               for r in _job_runs(P.cfg, it, stage))


def _reconcile_remote(P, it, rec, save):
    cfg = review.review_cfg(P.cfg) if save is _save_review else P.cfg
    stage = "S9R" if save is _save_review else "S9"
    rec.setdefault("item", it.item_id)
    rec.setdefault("ledger_stage", stage)
    action = calib.reconcile_remote(cfg, rec, P.ledger, lambda r: save(it, r))
    if action == "remote_unknown":
        if it.state.get("status") != "paused" and not _siblings_live(P, it, stage, rec):
            it.finish("parked", f"remote_unknown: {rec['job_name']}")
        else:
            P.store.event("remote_unknown_deferred", item=it.item_id, stage=stage, job=rec["job_name"])
    elif action == "not_started":
        # launcher ended and no Harbor job ran: zero-model job settled, the stage schedules the next attempt
        if (rec.get("ledger_stage") or "S9") not in ("S4c", "S5G"):
            it.state["infra_backoff_until"] = time.time() + float(cfg["calib"].get("infra_backoff_s") or 600)
        if it.state.get("probe_migration_job_stage") == stage:
            _after_ingest(P, it, rec, stage)
        elif it.state.get("status") != "paused":
            it.state["status"] = "active"
            it.state.pop("reason", None)
        it.save()
    return action


def _cancel_probe_job(P, it, rec, save, kind="probe_migration_cancelled"):
    if calib.remote_job(rec, P.ledger):
        _reconcile_remote(P, it, rec, save)
        return
    stage = rec.get("ledger_stage") or ("S9R" if save is _save_review else "S9")
    key = calib.reservation_key(rec, it.item_id, stage)
    call = P.ledger.cancel_unstarted_job(it.item_id, stage, key, rec.get("ledger_call"), kind)
    if call is not None:
        rec["ledger_call"] = call
    rec.update(state="cancelled_unstarted", outcome="infra", result_type="infra", obsolete_probe_job=True,
               cost_usd=0.0, cost_kind=kind)
    save(it, rec)


def _unstarted(rec):
    return (rec.get("outcome") is None and rec.get("state") in ("intent", "reserved", "cancelled_unstarted")
            and rec.get("job_dir") and not rec.get("launch_attempted") and not calib.job_started(rec))


def finish_job_stage(P, it, status, reason, **info):
    """Close unstarted job reservations before persisting a parked or dropped item."""
    stage = it.state["stage"]
    if stage in ("S4c", "S5G"):
        path = it.p(stage, "run.json")
        from . import codeagent, stages_a
        agent = codeagent.read_agent_run(P.cfg, it, stage) or {}
        if agent.get("state") in ("intent", "reserved", "launched", "remote_unknown") and calib.remote_job(agent, P.ledger):
            with stages_a._agent_slot_lock(P):
                action = codeagent.reconcile_remote_agent(P.cfg, it, stage, agent, P.ledger)
                stages_a._agent_admit(P, it, stage)
            it.state["pending_job_finish"] = dict(stage=stage, status=status, reason=reason, info=info)
            if action == "remote_unknown":
                return it.finish("parked", f"remote_unknown: {agent['job_name']}")
            return it.finish("waiting", f"awaiting remote job {agent['job_name']}")
        if _unstarted(agent):
            key = agent.get("reservation_key") or json.dumps([it.item_id, stage, agent["job_name"]])
            call = P.ledger.cancel_unstarted_job(it.item_id, stage, key, agent.get("ledger_call"), "cancelled_unstarted")
            if call is not None:
                agent["ledger_call"] = call
            agent.update(state="cancelled_unstarted", not_started=True, cost_usd=0.0, cost_kind="cancelled_unstarted")
            write_json(path, agent, pool_index=it.pool_index)
    for job_stage_name, save in (("S9R", _save_review), ("S9", _save_run)):
        for rec in _job_runs(P.cfg, it, job_stage_name):
            if _unstarted(rec):
                _cancel_probe_job(P, it, rec, save, kind="cancelled_unstarted")
            if rec.get("outcome") is None and calib.remote_job(rec, P.ledger):
                it.state["pending_job_finish"] = dict(stage=job_stage_name, status=status, reason=reason, info=info)
                if _reconcile_remote(P, it, rec, save) == "remote_unknown":
                    return
                return it.finish("waiting", f"awaiting remote job {rec['job_name']}")
    if status in ("dropped", "parked"):
        # terminal: a run launched before this decision would otherwise stay outcome=None forever, holding a slot
        # (calib.max_concurrent_jobs) and its ledger reservation at the estimate
        _abandon_runs(P, it, status)
        for job_stage_name in ("S9", "S9R"):
            if any(r.get("abandon_pending") and r.get("outcome") is None
                   for r in _job_runs(P.cfg, it, job_stage_name)):
                it.state["pending_job_finish"] = dict(stage=job_stage_name, status=status, reason=reason, info=info)
                return it.finish("waiting", "awaiting local launcher termination")
    return it.finish(status, reason, **info)


def _abandon_runs(P, it, status):
    """Settle every run of this item that is still without an outcome, for an item that just became terminal.
    A launched run is stopped and recorded as an infra / abandoned run, its ledger reservation is settled (its real
    cost when a result.json exists, else as abandoned), and its job dir stays for the record."""
    for job_stage_name, save in (("S9", _save_run), ("S9R", _save_review)):
        for rec in _job_runs(P.cfg, it, job_stage_name):
            if rec.get("outcome") is not None:
                continue
            _abandon_run(P, it, rec, save, job_stage_name, status)


def _abandon_run(P, it, rec, save, stage, status):
    c = P.cfg["calib"]
    finished = (read_json(Path(rec["job_dir"]) / "result.json", {}) or {}).get("finished_at")
    if (stage == "S9" and finished and not calib.remote_job(rec, P.ledger)
            and _wave_early_stop_active(P.cfg)):
        probe = dict(rec)
        try:
            _ingest_finished_local_s9(P, it, probe)
            rec.clear()
            rec.update(probe)
            return
        except Exception as exc:
            P.store.event("ingest_error", item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
            # Reload the last persisted pending record (in case adopt_started persisted ledger_call/state before
            # _ingest_run mutated probe['outcome'] and raised during settlement).
            persisted = next((r for r in _job_runs(P.cfg, it, stage) if r.get("job_name") == rec.get("job_name")), None)
            base = dict(persisted) if (persisted and persisted.get("outcome") is None) else dict(rec)
            base["outcome"] = None
            base["abandon_pending"] = True
            rec.clear()
            rec.update(base)
            save(it, rec)
            return
    if (rec.get("state") == "reserved" and rec.get("launch_attempted") and not calib.remote_job(rec, P.ledger)
            and not calib.job_started(rec) and calib.launch_evidence(c, rec) is False):
        return _settle_not_launched(P, it, rec, save, "local reservation never started")
    running = calib.pending_launcher(rec, P.ledger, include_attempted=True) and not finished
    if running and not (calib.launcher_failed(rec, c) or calib.launcher_died(rec, c)):
        if not calib.remote_job(rec, P.ledger):
            rec["stopped"] = calib.stop_job(P.cfg, rec)
        running = not (calib.launcher_failed(rec, c) or calib.launcher_died(rec, c))
    else:
        running = False
    if running:
        if rec.get("ledger_call"):
            P.ledger.settle(rec["ledger_call"], None, status="error", note="launcher termination unconfirmed")
        rec["abandon_pending"] = True
        save(it, rec)
        return
    usd, kind = _abandoned_cost(P, rec)
    if rec.get("ledger_call"):
        P.ledger.settle(rec["ledger_call"], usd, status="error", kind=kind,
                        note=f"S9 item {status}: run abandoned before its result was collected")
    rec.update(outcome="infra", result_type="infra", cost_usd=usd, cost_kind=kind, abandoned=True,
               error=f"item {status} while this run was outstanding")
    save(it, rec)
    P.store.event("calib_run_abandoned", item=it.item_id, stage=stage, job=rec.get("job_name"), cost_kind=kind,
                  stopped=bool(rec.get("stopped")))


def _abandoned_cost(P, rec) -> tuple[float | None, str]:
    """Use retained trial costs after termination, keeping the reservation for unknown spend."""
    try:
        jd = Path(rec["job_dir"])
        trials = [d for d in jd.iterdir() if d.is_dir()]
        costs = [calib.trial_cost(d, rec.get("model"), P.cfg["models"].get("prices", {})) for d in trials]
        usd, kind, _ = calib.job_cost(costs)
        return usd, kind
    except (OSError, ValueError, TypeError):
        return None, "reservation"


def _received_drop(it, rec):
    if (rec.get("outcome") not in ("done", "invalid") or rec.get("n") != it.state.get("review_round")
            or rec.get("calib_epoch", 0) != it.state.get("calib_epoch", 0)):
        return False
    v = _bound_verdict(it, rec, rec["n"])
    if v and (v.get("verdict") == "drop" or v["_normalized"].get("verdict") == "drop"):
        return (rec.get("pkg_sha") == calib.pkg_sha(it.p("pkg"))
                and _job_judgment(v, rec)["verdict"] == "drop")
    return False


def regate(P, it, reason: str, recalibrate: bool = False) -> dict:
    """Re-gate a packaged item after a harness change (the shared verifier template tests/_metrics.py / test.sh, the
    S7 gates): the statement, scoring script, generator, reference and thresholds stay as they are.
    Withdraws it from the release manifest, locks the thresholds (S6B never re-derives them; the reference must
    clear them under the new measurement), records the data hash (PKG checks the data / hidden inputs / truth did
    not change), and restarts at S6A_run -> S6B (locked) -> S6C (files kept) -> S7 -> PKG.  The calibration epoch
    and its runs are kept by default (they ran on the same statement, data and thresholds; S9 relabels from them;
    the operator re-scores the kept deliverables with the new verifier as evidence) -- recalibrate=True archives
    them and S9 starts again from the student.  The S9R review is bound to the package hash, so the new package is
    reviewed again before S10."""
    with it.operator_lock():
        return _regate(P, it, reason, recalibrate)


def _regate(P, it, reason, recalibrate, report_id=None):
    st = it.state
    if not report_id:
        for directory in ("calib", "review"):
            for run in read_json(it.p(directory, "runs.json"), []) or []:
                if run.get("outcome") is None:
                    raise ValueError(f"regate: {directory} run {run.get('job_name')} is still pending ({run.get('state')})")
    if not report_id and st.get("stage") not in ("S9", "S9R", "S10") and st.get("status") not in ("done", "parked"):
        raise ValueError(f"regate: item at {st.get('stage')}/{st.get('status')} is not packaged")
    packaged = it.p("pkg").is_dir()
    if (not report_id and not packaged) or not it.p("thresholds.json").exists():
        raise ValueError("regate: no pkg/ or thresholds.json")
    old_sha = calib.pkg_sha(it.p("pkg")) if packaged else None
    # withdraw first (idempotent): the package must be out of the manifest before the item can run again
    # and overwrite pkg/; a crash after this line leaves a withdrawn, still finished item -> regate again
    withdrawn = withdraw(P, it.item_id, f"regate: {reason}")
    rec = dict(ts=time.time(), reason=reason, from_stage=st.get("stage"), from_status=st.get("status"),
               pkg_sha=old_sha, calib_epoch=st.get("calib_epoch", 0), label=st.get("calib_label"))
    if report_id:
        rec["probe_report_id"] = report_id
        if packaged or st.get("thresholds_locked"):
            st.pop("repair_from", None)
            st.pop("regen_6c", None)
        st["gates_attempt"] = None
    st.setdefault("regates", []).append(rec)
    if not st.get("thresholds_locked") or not st.get("revision_data_hash"):
        st["revision_data_hash"] = review.pkg_data_hash(it.p("pkg")) if packaged else None
    if packaged and not st.get("thresholds_locked"):
        st["locked_tree_sha"] = _baseline_locked_tree_sha(it, old_sha)
    if packaged or st.get("thresholds_locked"):
        st["thresholds_locked"] = True
        st["post_regate"] = True
    rescore = (P.cfg.get("review") or {}).get("rescore_scoring_only", True)
    defer_archive = (packaged and not recalibrate and not rescore
                     and _regate_timeout_candidate(P.cfg, it.p("pkg")))
    if packaged and (recalibrate or not rescore) and not defer_archive:
        # re-scoring switched off: the kept calibration cannot be checked against the new grader -> redo it
        if st.get("probe_migration_job_stage"):
            st["rescore_pending"] = dict(recalibrate=True)
        else:
            rec["archived_epoch"] = _archive_calibration(it)
        st.pop("calib_label", None)
    elif packaged and not st.get("rescore_pending"):
        # the shared verifier template changed: the kept calibration stands until S9 re-scores the saved
        # deliverables with the new grader (review.rescore_item), as the reference re-measurement does
        st["rescore_pending"] = dict(reason="regate", source_sha=calib.pkg_sha(it.p("pkg")),
                                    source_epoch=st.get("calib_epoch", 0), files=["tests/_metrics.py", "tests/test.sh"],
                                    inputs_sha=_timeout_independent_sha(it.p("pkg")), ts=time.time())
        if defer_archive:
            # PKG clears this only if the repaired task is otherwise the calibrated version.
            st["rescore_pending"]["recalibrate"] = True
    st.setdefault("history", []).append(dict(stage=st.get("stage"), result="regate", to="S6A_run", reason=reason,
                                             ts=time.time()))
    st.update(stage="S6A_run", status="waiting" if st.get("probe_migration_job_stage") else "active")
    st.pop("reason", None)
    it.save()
    P.store.event("regate", item=it.item_id, reason=reason, pkg_sha=old_sha)
    return dict(item=it.item_id, stage="S6A_run", pkg_sha=old_sha, withdrawn=withdrawn)


def _s8_exploits(P, it):
    """S8 when the only blocking gate is exploit_valid: rewrite the broken exploit baselines and nothing else
    (gates.exploit_patch_problems).  Exploits are not shipped and do not touch the reference, the tests, the
    statement or the thresholds, so this repair is allowed with locked thresholds (a released item re-gated after a
    harness change) and has its own round budget (gates.max_exploit_repair_rounds)."""
    n = int(it.state.get("exploit_repair_rounds", 0))
    locked = bool(it.state.get("thresholds_locked"))
    if n >= int(P.cfg["gates"].get("max_exploit_repair_rounds", 2)):
        if it.state.get("post_revision"):
            # after a review revision the review's own revision budget decides (feedback, else drop)
            return _revision_retry(P, it, f"exploit_valid still failing after {n} exploit repair rounds")
        if locked and (P.cfg.get("review") or {}).get("allow_human"):
            return it.finish("parked", f"exploit_repair_limit:{n}")
        return it.finish("dropped", f"exploit_repair_limit:{n}")
    task = it.p("task")
    gate_log = latest_gate_report(it.p("gates"))
    exploits = sorted(str(p.relative_to(task)) for p in (task / "baselines").glob("exploit_*.py"))
    files = "\n".join(f"=== FILE: {rel} ===\n{(task / rel).read_text()}" for rel in exploits)
    ctx = "\n".join(f"=== FILE: {rel} ===\n{(task / rel).read_text()[:30000]}"
                    for rel in ("instruction.md", "tests/measure.py", "solution/solve.py") if (task / rel).exists())
    user = S8_EXPLOIT.format(gates=json.dumps(_slim(gate_log), default=str)[:20000], metrics_api=METRICS_API,
                             context=ctx, files=files)
    r = P.client("repair").chat(SYSTEM, user, stage="S8", item=it.item_id,
                                max_tokens=P.cfg["gen"].get("s6a_max_tokens"))
    save_raw(it, "S8", r)
    patch = parse_files(r.text, truncated=r.stop_reason == "max_tokens")
    bad = gates.exploit_patch_problems(task, patch) or ([] if patch else ["empty patch"])
    d = it.p("repair", f"exploit-{n + 1}")
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "review.json", dict(ok=not bad, reasons=bad, files=sorted(patch), method="exploit-only"))
    it.state["exploit_repair_rounds"] = n + 1
    it.save()
    if bad:
        return it.goto("S8", "exploit_repair_rejected:" + ";".join(bad)[:300])
    for rel, body in patch.items():
        (d / "patch" / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / "patch" / rel).write_text(body)
        (d / "before" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(task / rel, d / "before" / rel)
    repair.apply(task, patch)
    it.goto("S7", f"exploit repair round {n + 1}")


def _finish_locked_statement_failure(P, it, reason: str):
    if (P.cfg.get("review") or {}).get("allow_human", False):
        return it.finish("parked", reason)
    return it.finish("dropped", reason)


def _s8_locked_statement_repair(P, it, gate_log: dict):
    """Statement-only repair for a locked regated task failing only statement-hygiene gates.
    Only instruction.md may change; thresholds, code, tests, and data remain strictly locked.
    If thresholds_leaked originates from a public format note (environment/data/*), stop immediately
    without burning repair calls since locked statement repair cannot edit generator-produced notes."""
    leaked = ((gate_log or {}).get("details") or {}).get("thresholds_leaked") or []
    note_leaks = [x for x in leaked if isinstance(x, str) and x.startswith("environment/data/")]
    if note_leaks:
        return _finish_locked_statement_failure(P, it, "locked_format_note_threshold:" + note_leaks[0][:120])
    rounds = it.state.get("locked_stmt_repair_rounds", 0)
    if rounds >= P.cfg["gates"]["max_repair_rounds"]:
        return _finish_locked_statement_failure(P, it, f"locked_statement_repair_limit:{it.state.get('repair_from')}")
    task = it.p("task")
    spec = read_json(it.p("_spec", "spec.json"))
    slim = json.dumps(_slim(gate_log), default=str)[:20000]
    ins_path = task / "instruction.md"
    ins_text = ins_path.read_text(errors="replace") if ins_path.is_file() else ""
    files = f"=== FILE: instruction.md ===\n{ins_text}\n"
    user = S8_REPAIR.format(gates=slim, depgraph=json.dumps(spec["depgraph"]), files=files, metrics_api="")
    user += ("\nLOCKED REGATE: You may return ONLY `instruction.md` (do NOT return any other file; thresholds, "
             "tests, reference solution, and data are locked).")
    if "assumptions_stated" in (gate_log or {}).get("blocking", []):
        user += quote_block(spec.get("generator_assumptions", []))
    r = P.client("repair").chat(SYSTEM, user, stage="S8", item=it.item_id,
                                max_tokens=P.cfg["gen"].get("s6a_max_tokens"))
    save_raw(it, "S8", r)
    patch = parse_files(r.text, truncated=r.stop_reason == "max_tokens")
    d = it.p("repair", f"locked-stmt-{rounds + 1}")
    d.mkdir(parents=True, exist_ok=True)
    if set(patch) != {"instruction.md"} or not str(patch.get("instruction.md") or "").strip():
        write_json(d / "rejected.json", dict(keys=sorted(patch), reason="only non-empty instruction.md is allowed"))
        it.state["locked_stmt_repair_rounds"] = rounds + 1
        it.save()
        return it.goto("S8", "locked_statement_repair_rejected")
    if ins_path.is_file():
        shutil.copy2(ins_path, d / "before_instruction.md")
    (d / "patch_instruction.md").write_text(patch["instruction.md"])
    tmp = ins_path.with_suffix(".md.tmp")
    tmp.write_text(patch["instruction.md"])
    tmp.replace(ins_path)
    it.state.pop("s5g_authored_digests", None)
    it.state["locked_stmt_repair_rounds"] = rounds + 1
    it.save()
    return it.goto("S7", f"locked statement repair round {rounds + 1}")


def _slim(g):
    if not isinstance(g, dict):
        return g
    out = {k: g[k] for k in ("gates", "blocking", "nonblocking", "why") if k in g}
    det = g.get("details") or g.get("info") or {}
    if isinstance(det, dict):
        out["details"] = {k: det[k] for k in ("determinism", "thresholds_leaked", "statement_no_recipe",
                                              "statement_length", "isolation", "runs", "truth_isolation",
                                              "statement_clean", "threshold_format", "hidden_parity", "hidden_shift",
                                              "assumptions_stated", "oracle_margin")
                          if k in det}
        hints: list[str] = []
        blocking = out.get("blocking", [])
        if "thresholds_hidden" in blocking:
            hints.append("instruction.md (or public format notes) exposes numeric pass thresholds "
                         "(details.thresholds_leaked): remove all numeric pass lines, tolerances, and cutoffs "
                         "from public text. Keep metric names, mathematical definitions, and scoring directions; "
                         "numeric thresholds stay only inside tests/test_outputs.py.")
        if "statement_no_recipe" in blocking:
            hints.append("instruction.md contains a step-by-step solving recipe, solving advice, or library "
                         "restriction (details.statement_no_recipe): delete the procedural recipe, hints, and "
                         "package restrictions; state only the scientific problem, conventions, and I/O contract.")
        if "exploit_valid" in blocking:
            hints.append("an exploit baseline did not really run (details.seeds.<seed>.exploit_*.valid.why): fix "
                         "baselines/exploit_*.py so it completes under the verifier's exact invocation (PROG: "
                         "the verifier calls `python /app/output/solution_cli.py <input_dir> <output_dir>` once "
                         "per hidden set, and a set may hold a single case) and writes every deliverable, "
                         "still taking the shortcut.  A crashing exploit tests nothing.")
        if "tdm_verbatim" in blocking:
            out["details"]["tdm_verbatim"] = det.get("tdm_verbatim")
            hints.append("instruction.md / data files copy a passage of the paper's licensed full text verbatim "
                         "(over the TDM quote limit): paraphrase it in your own words or remove it.")
        if "truth_isolation" in blocking:
            hints.append("tests/measure.py must execute /app/output/solution_cli.py ONLY via "
                         "`from _metrics import run_solution, hidden_sets` (one call per hidden set dir); "
                         "never subprocess it directly: run_solution drops privileges and locks /tests/truth.")
        if "output_contract" in blocking:
            out["details"]["output_contract"] = det.get("output_contract")
            hints.append("instruction.md states a CSV header that differs from what the reference writes and "
                         "tests/measure.py reads (details.output_contract: file, stated columns, reference "
                         "columns): make the statement, the reference and the scorer agree on one format.")
        if "author_leak" in blocking:
            out["details"]["author_leak"] = det.get("author_leak")
            hints.append("instruction.md or a public data file names the authors' repository / package / "
                         "function (details.author_leak): describe the method scientifically instead.")
        if "readymade" in blocking:
            out["details"]["readymade"] = det.get("readymade")
            hints.append("the task depends on the paper's own published implementation (see details.readymade): "
                         "remove that dependency / import / vendored code and implement the method in the "
                         "reference solution, so the agent has to do the work the task tests.")
        if hints:
            out["fix_hint"] = "\n".join(hints)
        if "leak" in det:
            out["details"]["leak"] = dict(classes=det["leak"].get("classes"), findings=det["leak"].get("findings", [])[:8])
        if "seeds" in det:
            out["details"]["seeds"] = {s: {w: {k: v.get(k) for k in ("passed", "failed", "solve_rc", "solve_err", "valid")
                                               if k in v}
                                           for w, v in sd.items() if isinstance(v, dict)}
                                       for s, sd in det["seeds"].items()}
    return out


def _regate_timeout_candidate(cfg, pkg):
    if not cfg["package"].get("autofix_verifier_timeout", True):
        return False
    try:
        timeout = tomllib.loads((pkg / "task.toml").read_text())["verifier"]["timeout_sec"]
        overhead = cfg["package"].get("verifier_overhead_sec", 120)
        check = package.verifier_timeout_check(pkg / "tests", float(timeout), overhead)
    except (OSError, TypeError, KeyError, ValueError):
        return False
    return bool(check["errors"] or check["unknown"])


def _timeout_independent_sha(pkg):
    """Identify the calibrated task across rebuilds that only refresh provenance and the verifier timeout."""
    try:
        meta = tomllib.loads((pkg / "task.toml").read_text())
    except (OSError, ValueError):
        return None
    verifier = meta.get("verifier")
    if isinstance(verifier, dict):
        verifier.pop("timeout_sec", None)
    # provenance and the verifier timeout are refreshed by a rebuild; everything else identifies the calibration
    prov = official.provenance_path(pkg).relative_to(pkg).as_posix()
    files = calib.pkg_sha(pkg, exclude={prov, "provenance.json", "task.toml"})
    return hashlib.sha256((files + json.dumps(meta, sort_keys=True, default=str)).encode()).hexdigest()


def _locked_tree_sha(pkg):
    """The entire reference and private input/answer trees, including filenames and empty directories.  The hash is
    layout-independent: a hidden/truth subtree the official layout ships as a .tar is read member by member and the
    canary line the conversion adds to code files is removed (official.logical_entries), so a task packaged in the
    pipeline layout before the official switch keeps its locked baseline."""
    digest = hashlib.sha256()
    notes = set(runner.format_notes(pkg))
    for rel in ("solution", "tests/hidden", "tests/truth", "environment/data"):
        for name, data in official.logical_entries(pkg, rel):
            if name in notes:
                continue
            digest.update(name.encode() + b"\0")
            if data is not None:
                digest.update(hashlib.sha256(data).digest())
            digest.update(b"\0")
    return digest.hexdigest()


def _baseline_locked_tree_sha(it, fallback_sha):
    """Prefer the reviewed version. An unreviewed regate binds its pre-rebuild package instead."""
    verdict = read_json(it.p("review/verdict.json"), {})
    rnd = verdict.get("round")
    current_review = rnd == it.state.get("review_round") and (
        verdict.get("calib_epoch", 0) == it.state.get("calib_epoch", 0) or it.state.get("post_revision"))
    original_sha = (verdict.get("pkg_sha") if current_review else None) or fallback_sha
    for prior in (it.p("review", f"r{rnd}", "task/environment/review/pkg"), it.p("pkg")):
        if original_sha and prior.is_dir() and calib.pkg_sha(prior) == original_sha:
            return _locked_tree_sha(prior)
    return None


def _repair_pkg_timeout(P, it, out, validation):
    """Persist the decision before its source override, so a PKG retry can finish the same repair."""
    check = validation.get("run_solution_timeouts") or {}
    failures = set(check.get("errors", [])) | set(check.get("unknown", []))
    timeout_only = bool(failures and not validation.get("missing") and failures == set(validation["errors"]))
    pending = it.state.get("verifier_timeout_pending")
    if validation["ok"] and pending and check.get("current") == pending["new"]:
        return dict(validation, verifier_timeout_fix=pending), False
    if not timeout_only:
        return validation, False
    cfg = P.cfg["package"]
    required = check.get("required")
    if (not cfg.get("autofix_verifier_timeout", True) or check["unknown"] or required is None
            or max(check["current"], required) > cfg.get("max_verifier_timeout_s", 7200)):
        return validation, True
    new = max(check["current"], required)
    package.set_verifier_timeout(out / "task.toml", new)
    checked = package.validate_pkg(out, P.cfg)
    if not checked["ok"]:
        package.set_verifier_timeout(out / "task.toml", check["current"])
        return validation, True
    fix = dict(old=check["current"], new=new)
    if _verifier_timed_out(it):
        fix["archive_epoch"] = int(it.state.get("calib_epoch", 0))
    it.state["verifier_timeout_pending"] = fix
    it.save()
    try:
        package.set_verifier_timeout(it.p("task", "task.toml"), new)
    except (ValueError, OSError) as exc:
        package.set_verifier_timeout(out / "task.toml", check["current"])
        it.state.pop("verifier_timeout_pending", None)
        return dict(validation, verifier_timeout_fix_error=str(exc)), True
    return dict(checked, verifier_timeout_fix=fix), False


_VERIFIER_TIMEOUT_EXCEPTIONS = {"VerifierTimeoutError", "VerifierTimeout"}


def _verifier_timed_out(it):
    # runs.json is the active calibration. A hardening revert restores rows with their original epochs.
    for run in read_json(it.p("calib", "runs.json"), []):
        if not run.get("outcome") or run.get("obsolete_probe_job") or run.get("preflight_refused"):
            continue
        trial = run.get("trial") or {}
        if (trial.get("exception") in _VERIFIER_TIMEOUT_EXCEPTIONS
                or run.get("result_type") == "verifier_timeout"):
            return True
        if "trial_verifier_timeouts" in run:
            if any(run["trial_verifier_timeouts"].values()):
                return True
        elif run.get("n_trials", 1) > 1:
            # Older records retained only the first trial. A missing result cannot certify the epoch.
            job_dir = trial.get("job_dir") or run.get("job_dir")
            results = sorted(Path(job_dir).glob("*/result.json")) if job_dir else []
            if len(results) < run["n_trials"]:
                return True
            for path in results:
                result = read_json(path)
                if not isinstance(result, dict):
                    return True
                if (result.get("exception_info") or {}).get("exception_type") in _VERIFIER_TIMEOUT_EXCEPTIONS:
                    return True
    return False


def pkg(P, it):
    spec = read_json(it.p("_spec", "spec.json"))
    attempt = passed_gate_attempt(it.state)
    gate = passed_gate_report(it.p("gates"), it.state)
    if attempt is None or gate.get("attempt") != attempt:
        raise ValueError("PKG needs the report of the passing S7 attempt")
    gen0 = it.p("runs", f"s7-{attempt}", "detA")
    from . import prerelease
    cand = read_json(it.p("S1_candidate.json"), {})
    prov = dict(read_json(it.p("_spec", "provenance.json"), {}), item_id=it.item_id,
                companion_code=prerelease.signals(cand, spec)["repos"],     # for calibration / human review
                network=P.cfg["package"].get("network"),
                spec_sha=_sha_file(it.p("_spec", "spec.json")), gates=gate["gates"],
                thresholds=read_json(it.p("thresholds.json"))["thresholds"],
                model_cost=P.item_cost(it.item_id), packaged=time.time())
    details = gate.get("details", {})
    if "public_manifest" in details:
        prov["public_manifest"] = details["public_manifest"]
    if "public_digests" in details:
        prov["public_digests"] = details["public_digests"]
    expected = details.get("determinism", {}).get("a", {}).get("hash_env")
    if expected and runner.tree_hash(gen0 / "environment") != expected:
        return it.goto("S7", "generated public tree differs from the passing attempt")
    import hashlib
    if it.state.get("rescore_pending") and not it.state.get("pkg_statement_sha"):
        # persisted before pkg/ is overwritten, so a crash between overwrite and archive still compares correctly
        try:
            it.state["pkg_statement_sha"] = hashlib.sha256(it.p("pkg", "instruction.md").read_bytes()).hexdigest()
            it.save()
        except OSError:
            pass
    old_sha = it.state.get("pkg_statement_sha")
    pending = it.state.get("rescore_pending") or {}
    regates = it.state.get("regates") or []
    original_sha = regates[-1].get("pkg_sha") if regates else None
    if pending.get("reason") == "regate" and "inputs_sha" not in pending:
        # A regate started by an older version may already have overwritten pkg/. Bind only to
        # the package recorded when it was withdrawn, or its byte-identical review snapshot.
        rnd = it.state.get("review_round")
        for prior in (it.p("pkg"), it.p("review", f"r{rnd}", "task/environment/review/pkg")):
            if original_sha and prior.is_dir() and calib.pkg_sha(prior) == original_sha:
                pending["inputs_sha"] = _timeout_independent_sha(prior)
                it.save()
                break
    if "legacy_release_sha" not in it.state:
        previous = _live_release(P, it.item_id)
        if previous and "pkg_sha" not in previous and previous.get("pkg"):
            previous_pkg = Path(previous["pkg"])
            it.state["legacy_release_sha"] = calib.pkg_sha(previous_pkg) if previous_pkg.is_dir() else None
            it.save()  # Keep the original hash even if PKG is interrupted and retried.
    # Probe migration can lock the thresholds before a task has ever had a package.
    # In that case only the runtime threshold comparison has a baseline.
    locked_package = it.state.get("thresholds_locked") and (
        original_sha or it.state.get("revision_data_hash") or it.state.get("post_revision")
        or it.state.get("locked_tree_sha") or it.p("review/verdict.json").is_file())
    if locked_package and not it.state.get("locked_tree_sha"):
        it.state["locked_tree_sha"] = _baseline_locked_tree_sha(it, original_sha)
        it.save()  # retain a verified legacy baseline before rebuilding pkg/
    extra = {"out": prereview_flow.candidate_dir(it)} if it.state.get("prereview_pending") else {}
    out = package.package(P.cfg, it.dir, gen0, spec, prov, **extra)
    v = package.validate_pkg(out, P.cfg)
    new_sha = hashlib.sha256((out / "instruction.md").read_bytes()).hexdigest()
    if it.state.get("rescore_pending") and old_sha and new_sha != old_sha:
        # a scoring-only revision / regate would re-score the kept calibration, but the packaged statement changed
        # (e.g. a note PKG adds, a criteria table S7 appended): those runs read another statement -> recalibrate
        epoch = _archive_calibration(it)
        it.state.pop("rescore_pending", None)
        P.store.event("calib_archived", item=it.item_id, epoch=epoch, reason="packaged statement changed")
    it.state.pop("pkg_statement_sha", None)
    # the packaged image (Dockerfile written here, not by the model) gets the same ready-made check
    spec_a = prerelease.with_author_code(it.dir, spec)
    rm = prerelease.readymade_check(out, cand, spec_a)
    if (it.p("_spec", "author_code.json")).exists():
        al = prerelease.author_name_leaks(out, spec_a)
        if not al["ok"]:
            rm = dict(rm, ok=False, findings=list(rm.get("findings") or []) + [dict(kind="author_name", **f)
                                                                               for f in al["findings"]])
    if not rm["ok"]:
        v = dict(v, ok=False, errors=list(v.get("errors") or []) + [f"readymade: {rm['findings'][:3]}"])
    if it.p("_spec", difficulty.DESIGN_FILE).exists() or difficulty.dcfg(P.cfg).get("profile_path"):
        try:
            prof = difficulty.load_profile(P.cfg)
        except (OSError, ValueError):
            prof = None
        tl = difficulty.targeting_leaks([out / "instruction.md", out / "environment", out / "task.toml"], prof,
                                        read_json(it.p("_spec", difficulty.DESIGN_FILE), None))
        if tl:
            v = dict(v, ok=False, errors=list(v.get("errors") or []) + [f"targeting_leak: {tl[:3]}"])
    if it.state.get("prereview_pending"):
        return prereview_flow.finish_package(it, out, v)
    official_failures = {e for e in (v.get("official_failures") or ()) if _official_format_only(e)}
    if it.state.get("thresholds_locked"):
        # every locked revision checks its baseline, whatever else failed: no parkable diagnostic (a verifier
        # timeout, known or unknown, or an official format check) may hide a changed reference/hidden/truth
        why = _revision_pkg_problem(it, gate)
        if not why and locked_package and not it.state.get("locked_tree_sha"):
            why = "cannot verify the reviewed reference and hidden/truth trees"
        if why:
            v = dict(v, ok=False, errors=[*v.get("errors", []), why])
    v, timeout_only = _repair_pkg_timeout(P, it, out, v)
    write_json(it.p("PKG_check.json"), v)
    if not v["ok"]:
        raw = v.get("errors")
        errs = [str(x) for x in (raw if isinstance(raw, (list, tuple)) else []) if x]
        official_only = bool(errs) and set(errs) <= official_failures
        if it.state.get("thresholds_locked") and not timeout_only:
            # the package the review revision produced is broken: retry the revision (feedback) / drop.  A package
            # that fails only the official repository's static checks (e.g. a statement written before the official
            # layout quotes a bare file name) is a format problem, not a failed revision: park it for repair
            # instead of dropping a reviewed task.
            return _revision_retry(P, it, "package_invalid: " + "; ".join(errs)[:200],
                                   exhausted="parked" if official_only else "dropped")
        return it.finish("parked", "package_invalid")
    repaired = v.get("verifier_timeout_fix")
    if repaired or it.state.get("requires_formal_review_sha"):
        it.state["requires_formal_review_sha"] = calib.pkg_sha(out)
    if repaired:
        it.state["approved_verifier_timeout"] = repaired["new"]
        it.state["require_prepared_receipt"] = True
        P.store.event("verifier_timeout_fixed", item=it.item_id, **repaired)
    reviewed = locked_package or it.state.get("review_round")
    if repaired and reviewed:
        it.state["timeout_fix_requires_review"] = True
    if repaired and repaired.get("archive_epoch") == int(it.state.get("calib_epoch", 0)):
        epoch = _archive_calibration(it)
        it.state.pop("rescore_pending", None)
        P.store.event("calib_archived", item=it.item_id, epoch=epoch, reason="verifier timeout")
    pending = it.state.get("rescore_pending") or {}
    if (repaired and pending.get("reason") == "regate" and pending.get("inputs_sha")
            and pending["inputs_sha"] == _timeout_independent_sha(out)):
        # The calibrated inputs survived this regate. The harness timeout alone needs a fresh review.
        if calib.is_wave_policy(P.cfg):
            runs = read_json(it.p("calib", "runs.json"), [])
            cohort = _source_cohort(P, it, runs, pending)
            sha = calib.pkg_sha(out)
            for run in cohort:
                run.update(rescored_pkg_sha=sha, rescored_epoch=it.state.get("calib_epoch", 0))
            if cohort:
                write_json(it.p("calib", "runs.json"), runs, pool_index=it.pool_index)
        it.state.pop("rescore_pending", None)
    it.state.pop("locked_tree_sha", None)
    it.state.pop("thresholds_locked", None)     # a review revision's lock ends with the new package
    it.state.pop("post_revision", None)
    it.state.pop("post_regate", None)
    if it.state.pop("harden_active", None):    # the hardened version is built: from here it is an ordinary item
        k = int(it.state.get("harden_round", 0))
        kind = difficulty.round_kind(it)
        it.state.pop("harden_kind", None)
        for key in ("harden_base", "harden_built"):
            it.state.pop(key, None)
        difficulty.write_round(it, k, packaged=time.time(), pkg_sha=calib.pkg_sha(it.p("pkg")))
        P.store.event("harden_packaged", item=it.item_id, round=k, rkind=kind)
    next_stage = "S9"
    info = {}
    if repaired and reviewed and it.state.get("calib_label") and not it.state.get("rescore_pending"):
        it.state["review_round"] = review.next_round(it.dir, it.state)
        next_stage = "S9R"
        info["reason"] = "verifier timeout fixed"
    # Remove the ticket in the same atomic state write that commits the destination and epoch.
    it.state.pop("verifier_timeout_pending", None)
    try:
        it.advance("PKG", next_stage, **info)
    except OSError:
        it.load()  # pipeline.bump must persist the last durable state, including its ticket
        raise


def _revision_pkg_problem(it, gate: dict) -> str | None:
    """After a review revision the new package must carry the reviewed package's data / hidden inputs / truth
    (README notes aside), and the verifier must have applied exactly the locked thresholds at run time, in every
    arm's metrics.jsonl of the passing S7 attempt (an arm that stopped before any check may log none)."""
    locked_tree = it.state.get("locked_tree_sha")
    if locked_tree and _locked_tree_sha(it.p("pkg")) != locked_tree:
        return "the revision changed the locked reference solution or package data (including hidden inputs and truth)"
    want = it.state.get("revision_data_hash")
    if want and review.pkg_data_hash(it.p("pkg")) != want:
        return "the revision changed packaged data / hidden inputs / truth; only README format notes may change"
    locked = review.locked_signature(read_json(it.p("thresholds.json"))["thresholds"])
    locked_checks = set(locked)
    logs = sorted(it.p("runs", f"s7-{gate['attempt']}").glob("logs-*/metrics.jsonl"))
    if not any(m.parent.name.startswith("logs-ref") for m in logs):
        return "no reference verifier log of the S7 attempt to check the thresholds applied at run time"
    for m in logs:                        # every arm (ref, mid, naive, exploits, nop): what check() applied
        got = review.runtime_thresholds(m)
        if got is None:
            return f"cannot read runtime thresholds ({m.parent.name})"
        reference = m.parent.name.startswith("logs-ref")
        if (reference and got != locked) or not set(got) <= locked_checks:
            return f"the verifier applied thresholds {got} != locked {locked} ({m.parent.name})"
    return None


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _source_cohort(P, it, runs, ticket):
    sha, epoch = ticket.get("source_sha"), ticket.get("source_epoch")
    eligible = calib.current_runs(runs, P.cfg)
    identified = _identity_runs(eligible, sha, epoch)
    summary = read_json(it.p("calib", "summary.json"), {}) or {}
    if (not sha or epoch is None or not isinstance(summary, dict)
            or (summary.get("item_id"), summary.get("pkg_sha"), summary.get("epoch"), summary.get("policy"))
            != (it.item_id, sha, epoch, calib.policy_tag(P.cfg)) or not isinstance(summary.get("runs"), list)):
        return identified

    # Before per-attempt package hashes, summary.json bound named jobs to a package and epoch.
    keys = ("who", "n", "model", "job_dir", "policy", "epoch", "outcome")
    named = {}
    for row in summary["runs"]:
        if isinstance(row, dict) and isinstance(row.get("job_name"), str):
            named.setdefault(row["job_name"], []).append(row)
    names = [r.get("job_name") for r in runs]
    for run in eligible:
        name = run.get("job_name")
        if (not name or names.count(name) != 1 or len(named.get(name, [])) != 1
                or any(k in run for k in ("pkg_sha", "rescored_pkg_sha"))
                or run.get("item") != it.item_id or run.get("epoch") != epoch
                or run.get("outcome") not in ("pass", "fail", "infra")):
            continue
        if all(run.get(k) is not None and run[k] == named[name][0].get(k) for k in keys):
            identified.append(run)
    return [run for run in eligible if run in identified]


def _rescore_pending(P, it):
    """S9 entry with a pending re-score (a scoring-only review revision, or a shared-verifier regate): re-run the
    packaged verifier on every decisive run's saved deliverable (calib/deliverables/<job>/; a run that produced no
    deliverable at all keeps its fail outcome — the S7 nop gate proves the new grader fails an empty output).  All
    outcomes unchanged -> the calibration stands (S9 relabels from the kept runs).  Any outcome changed, or a
    decisive run without a saved deliverable -> archive the epoch and recalibrate from GLM.  A sandbox failure
    waits (infrastructure, not an attempt)."""
    pend = it.state.get("rescore_pending") or {}
    runs = read_json(it.p("calib", "runs.json"), []) or []
    if pend.get("recalibrate"):
        _archive_calibration(it)
        it.state.pop("rescore_pending", None)
        it.save()
        return None
    cohort = runs
    if calib.is_wave_policy(P.cfg):
        cohort = _source_cohort(P, it, runs, pend)
    decisive = [r for r in cohort if r.get("outcome") in ("pass", "fail")]
    if decisive:
        try:
            res = review.rescore_item(P.cfg, it.dir, cohort)
        except Exception as e:                       # sandbox / docker down: not an attempt
            it.finish("waiting", f"rescore blocked: {str(e)[:200]}")
            return "stop"
        write_json(it.p("calib", "rescore.json"), dict(pend, keep=res["keep"], checked=res["checked"],
                                                       missing=res["missing"], changed=res["changed"],
                                                       details=res["details"], ts=time.time()))
        P.store.event("review_rescore", item=it.item_id, reason=pend.get("reason"), keep=res["keep"],
                      checked=res["checked"], missing=res["missing"], changed=res["changed"])
        it.state.pop("rescore_pending", None)
        if res["keep"] and calib.is_wave_policy(P.cfg):
            sha = calib.pkg_sha(it.p("pkg"))
            for run in cohort:
                if run.get("outcome") not in ("pass", "fail", "infra"):
                    continue
                run.update(rescored_pkg_sha=sha, rescored_epoch=it.state.get("calib_epoch", 0))
            write_json(it.p("calib", "runs.json"), runs, pool_index=it.pool_index)
        if not res["keep"]:
            _archive_calibration(it)
            it.state.pop("calib_label", None)
            it.goto("S9", f"rescore: {len(res['missing'])} deliverable(s) missing, "
                          f"{len(res['changed'])} outcome(s) changed under the new grader; recalibrating")
            return "stop"
    else:
        it.state.pop("rescore_pending", None)
    return None


def _cap_reached(P) -> float | None:
    cap = P.cfg["budget"].get("run_usd_total")
    if cap is not None and calib.actual_spend(P.ledger) >= float(cap):
        return float(cap)
    return None


def job_stage(it):
    """The stage owning the outstanding job while a probe migration drains it."""
    return ((it.state.get("pending_job_finish") or {}).get("stage")
            or it.state.get("probe_migration_job_stage") or it.state.get("stage"))


def _holds_slots(it) -> bool:
    """An item whose rounds can still be running: an item dropped or finished holds none whatever its records say
    (finish_job_stage settles them; a crash may leave one behind).  A parked item does -- a remote_unknown job is
    parked exactly because it is unresolved."""
    return not (it.state.get("status") in ("dropped", "done") or
                it.state.get("status") == "parked" and not _remote_parked(it))


def _occupied_slots(P, item_ids=None, active_items: set[str] | None = None):
    """Harbor jobs holding a calib.max_concurrent_jobs slot: records of the item's current stage (S9 -> calibration
    runs, S9R -> review runs; the stage's watcher is what settles them) without an outcome that are launched,
    reserved (about to launch / recovering), or whose job already exists."""
    out = []
    invalid = []
    if item_ids is None:
        from . import pools
        item_ids = pools.active_item_ids(P)
    if item_ids is not None:
        owners = []
        for iid in item_ids:
            try:
                it = P.store.item(iid)
            except ValueError:
                from .state import Item
                invalid.append(Item(P.store.root, iid))
                continue
            st = job_stage(it)
            if st in ("S9", "S9R") and _holds_slots(it):
                owners.append((it, st))
    else:
        owners = [(it, job_stage(it)) for it in P.store.items(invalid=invalid)
                  if job_stage(it) in ("S9", "S9R") and _holds_slots(it)]
    owners.extend((it, stage) for it in invalid for stage in ("S9", "S9R"))
    for it, st in owners:
        for r in _job_runs(P.cfg, it, st):
            if r.get("outcome") is None and (r.get("state") in ("launched", "reserved") or calib.job_started(r)
                                             or calib.remote_job(r, P.ledger)):
                if active_items is not None:
                    active_items.add(it.item_id)
                out.append((r.get("job_name") or "?", "review" if st == "S9R" else r.get("who")))
    return out


def running_jobs(P) -> list[str]:
    return [name for name, _ in _occupied_slots(P)]


def _slots_full(P, own: str | None = None, who: str | None = None) -> str | None:
    """calib.max_concurrent_jobs (None = no limit): a new S9 / S9R job waits while that many are running; the
    waiting item is stepped again by the next `run` / `calib watch` (reschedulable).  own: the job being
    admitted (not counted against itself).

    With [concurrency] configured the job waits on its provider pool instead (pools.admit: one cap shared with
    S4c / S5G across every worker); who=None asks whether any pool is at its cap."""
    from . import pools
    if pools.enabled(P.cfg):
        pools.check(P)
        if who is None:
            return pools.any_full(P)
        return pools.admit(P, "S9R" if who == "review" else f"S9:{who}", own_job=own)
    n = P.cfg["calib"].get("max_concurrent_jobs")
    role_cap = P.cfg["calib"].get("max_concurrent_jobs_by_who", {}).get(who)
    if n is None and role_cap is None:
        return None
    occupied = [(job, role) for job, role in _occupied_slots(P) if job != own]
    cur = [job for job, _ in occupied]
    if n is not None and len(cur) >= int(n):
        return f"slots full: {len(cur)}/{int(n)} jobs running ({', '.join(cur[:3])})"
    used = sum(role == who for _, role in occupied)
    if role_cap is not None and used >= int(role_cap):
        return f"slots full: {who} {used}/{role_cap} jobs running"
    return None


@contextlib.contextmanager
def slot_lock(P, who: str | None = None):
    """Run-wide admission lock, held only from the slot check through the launch (never around preparation), so
    concurrent `run` / `calib watch` processes cannot both take the last slot.  Taken inside an item lock; nothing
    takes an item lock while holding it.

    With [concurrency] configured and a specific `who` ('glm', 'neon', 'teacher', 'review'), only the pool lock for that
    route is acquired, so launches on different pools (e.g. DeepSeek students, Neon, and Opus teachers/reviews) never block
    each other.  Without `who` (or without [concurrency]), the legacy `.calib-slots.lock` and all calibration pool
    locks are taken in lock order (item lock -> calib slots lock -> pool locks)."""
    import fcntl
    from . import pools
    pool_mode = pools.enabled(P.cfg)
    if not pool_mode and P.cfg["calib"].get("max_concurrent_jobs") is None \
            and not P.cfg["calib"].get("max_concurrent_jobs_by_who"):
        yield
        return
    if pool_mode and who and P.cfg["run"].get("split_locks", False):
        route = "S9R" if who == "review" else f"S9:{who}"
        with pools.hold(P, (route,)):
            yield
        return
    p = Path(P.cfg["run"]["root"]) / ".calib-slots.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            with pools.hold(P, ("S9:glm", "S9:neon", "S9:teacher", "S9R")):
                yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _mark_refused(P, it, rec: dict, stage: str) -> None:
    """A run whose launcher exited because the model relay refused its preflight (calib.relay_preflight_refused):
    tag it so it is no attempt and uses up no infra retry (calib.next_action / S9R count), and the stage waits
    calib.preflight_retry_s before the next launch."""
    if calib.relay_preflight_refused(rec):
        rec.update(preflight_refused=True, refused_ts=time.time(), cost_kind="relay_refused")
        if rec.get("ledger_call"):
            P.ledger.settle(rec["ledger_call"], 0.0, status="error", kind="relay_refused",
                            note="relay preflight refused: no Harbor job, no model call")
        P.store.event("relay_preflight_refused", item=it.item_id, stage=stage, job=rec.get("job_name"))


def _save_run(it, rec):
    runs = read_json(it.p("calib", "runs.json"), [])
    for i, r in enumerate(runs):
        if r.get("job_name") == rec["job_name"]:
            runs[i] = rec
            break
    else:
        runs.append(rec)
    write_json(it.p("calib", "runs.json"), runs, pool_index=it.pool_index)


def _finish_unkept_label(P, it, label):
    pol = calib.policy(P.cfg)
    if pol == "ds4":
        if label == "easy":
            # Richard 2026-12-10: the student solved every run -> dropped (its trajectories stay in calib-jobs)
            return finish_job_stage(P, it, "dropped", "label:easy (ds4: student solved every run)")
        if label == "medium":
            return finish_job_stage(P, it, "dropped", "label:medium (ds4: ds4_keep_medium=false)")
        if label == "teacher_easy":
            return finish_job_stage(P, it, "dropped", "label:teacher_easy (ds4: teacher solved every run)")
    if pol == "frontier":
        if label == "neon_easy":
            return finish_job_stage(P, it, "dropped", "label:neon_easy (frontier: neon pass rate > 50%)")
        if label == "opus_easy":
            return finish_job_stage(P, it, "dropped", "label:opus_easy (frontier: opus pass rate > 50%)")
    if label == "easy":
        reason = "S9b exhausted" if difficulty.variant_enabled(P.cfg, it) else "not kept; S9b variants off"
        return it.finish("done", f"label:easy ({reason})")
    return finish_job_stage(P, it, "dropped", f"label:{label} (not kept; S9b variants off)")


def s9(P, it):
    """Schedule the next calibration run, or label.  Results are attached by `tbsgen calib-ingest`.
    Run records are persisted before every side effect (intent -> reserved -> launched); resume reconciles."""
    with item_lock(it):
        it.load()                       # another process may have moved the item while this one waited
        if it.state.get("stage") != "S9" or it.state.get("status") != "active":
            return None
        return _s9(P, it)


def _s9(P, it):
    c = P.cfg["calib"]
    if it.state.get("rescore_pending"):
        if _rescore_pending(P, it) is not None:
            return None                     # waiting (sandbox trouble) or sent back to S9 to recalibrate
    runs = _job_runs(P.cfg, it, "S9")
    if runs and runs[-1].get("no_model_call"):
        until = float(it.state.get("infra_backoff_until") or 0)
        if until > time.time():
            return it.finish("waiting", "calib:infra_backoff", job=runs[-1].get("job_name"), backoff_until=until)
    if not any(r.get("outcome") is None and not _unstarted(r) for r in runs) and _s9_skip_prior_easy(P, it, runs):
        return None
    if not runs and prereview_flow.start(P, it):
        return
    if calib.is_wave_policy(P.cfg) and _ds4_repackage(P, it, runs):
        # The package the runs must measure is decided before anything is launched: a leftover intent of another
        # policy / package would be launched on the old package first (money spent on the wrong task).
        return None
    runs, drain_err = _drain_finished_local_s9(P, it, runs)
    if drain_err:
        return it.finish("waiting", drain_err)
    _cancel_surplus_teachers(P, it, runs)
    _cancel_surplus_students(P, it, runs)
    _cancel_obsolete_policy_intents(P, it, runs)
    for rec in runs:                                         # reconcile interrupted submissions
        if rec.get("outcome") is None and calib.remote_job(rec, P.ledger):
            if _reconcile_remote(P, it, rec, _save_run) == "remote_unknown":
                return
            continue
        if rec.get("state") == "cancelled_unstarted" and rec.get("outcome") is None:
            rec["state"] = "intent"  # retry the same named job through admission
        if rec.get("outcome") is None and rec.get("state") in ("intent", "reserved"):
            reconcile_started = (
                (rec.get("who") == "teacher" and _teacher_policy_changed(P.cfg))
                or (rec.get("who") in ("glm", "neon", "teacher") and calib.policy(P.cfg) == "frontier")
                or ((rec.get("who") == "neon" or rec.get("policy") == "frontier") and calib.policy(P.cfg) == "sequential")
            ) and calib.job_started(rec)
            if not c.get("allow_submit") and not rec.get("launch_attempted") and not reconcile_started:
                return it.finish("waiting", f"calib {rec['job_name']} in state {rec['state']}; submit disabled")
            started = calib.launch_evidence(c, rec)
            if started is None:
                return it.finish("waiting", "launch_grace", job=rec["job_name"])
            needs_launch = not started and not rec.get("launch_attempted")
            cap = _cap_reached(P) if needs_launch else None
            if cap is not None:
                calib.bind_reservation(rec, P.ledger)
                P.ledger.cancel_unstarted(rec)
                rec.update(state="cancelled_unstarted", ledger_call=None)
                _save_run(it, rec)
                return it.finish("paused", f"budget:run_total_actual ({calib.actual_spend(P.ledger):.2f} >= {cap})",
                                 paused_stage="S9")
            full = _slots_full(P, rec["job_name"], rec["who"]) if rec["state"] == "intent" and needs_launch else None
            if full:
                return it.finish("waiting", f"calib {rec['job_name']} queued: {full}")
            if needs_launch and c.get("prepare_command") and \
                    calib.prepared_dir(P.cfg, rec["who"]):
                prep = calib.ensure_prepared(P.cfg, it.dir, rec["who"])    # an intent written before the hook ran
                if not prep.get("ok"):
                    return it.finish("waiting", f"calib blocked: prepare_command failed "
                                                f"({(prep.get('error') or '')[:120]}); fix and run "
                                                "`tbsgen calib prepare --item ID`")
            with slot_lock(P, rec.get("who")):
                full = _slots_full(P, rec["job_name"], rec["who"]) if rec["state"] == "intent" and needs_launch else None
                if not full:
                    rec = calib.launch(P.cfg, rec, P.ledger, lambda r: _save_run(it, r), started=started)
            if full:
                return it.finish("waiting", f"calib {rec['job_name']} queued: {full}")
            if rec.get("blocked") and rec["state"] in ("intent", "reserved"):
                return it.finish("waiting", f"calib blocked: {rec['blocked']}")
            P.store.event("calib_reconciled", item=it.item_id, job=rec["job_name"], state=rec["state"])
        elif rec.get("outcome") is None and rec.get("state") == "launched":
            why = calib.launcher_failed(rec, c)
            if why:
                _settle_not_launched(P, it, rec, _save_run, why)
            elif calib.launcher_died(rec, c):
                _settle_dead_job(P, it, rec)
        if rec.get("state") == "remote_unknown":
            if calib.is_wave_policy(P.cfg) and _siblings_live(P, it, "S9", rec):
                # one ambiguous run of a wave: the others can still be launched / ingested, so keep going
                continue
            return it.finish("parked", f"remote_unknown: {rec['job_name']}")
    runs = read_json(it.p("calib", "runs.json"), [])
    pending = [r for r in runs if r.get("outcome") is None]
    if calib.is_wave_policy(P.cfg):
        return _s9_ds4(P, it, runs, pending)
    if pending:
        return it.finish("waiting", f"awaiting {pending[-1]['who']} run {pending[-1]['job_name']}")
    if it.state.get("harden_pending") or difficulty.should_harden(P.cfg, it, runs):
        # hardening loop: the student solved this version on its first attempt -> back to S5G (difficulty.py)
        return start_hardening(P, it)
    act, what = calib.next_action(runs, P.cfg, hardened=difficulty.hardened_version(it))
    if act == "run":
        wait = calib.preflight_wait(P.cfg, runs[-1] if runs else None)
        if wait:                        # the relay refused the last run: wait, then launch the same role again
            return it.finish("waiting", wait)
    if act == "label":
        return _s9_label(P, it, what)
    out, ret = _launch_calib_run(P, it, what)
    return ret


DS4_REPACKAGE_TRIES = 2       # PKG trips on one package whose limits never match: park instead of looping


def _package_runs(it, runs):
    return _identity_runs(runs, calib.pkg_sha(it.p("pkg")), it.state.get("calib_epoch", 0))


def _identity_runs(runs, sha, epoch):
    return calib.identity_runs(runs, sha, epoch)


def _cancel_surplus_teachers(P, it, runs):
    for rec in _surplus_teachers(P, it, runs):
        calib.bind_reservation(rec, P.ledger)
        _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")


def _teacher_policy_changed(cfg):
    c = cfg["calib"]
    return calib.policy(cfg) == "ds4" and (not c.get("ds4_teacher_on_medium", True)
                                            or not c.get("ds4_keep_medium", True)
                                            or c.get("ds4_teacher_early_stop", False))


def _wave_early_stop_active(cfg) -> bool:
    c = cfg["calib"]
    pol = calib.policy(cfg)
    if pol == "ds4":
        return (not c.get("ds4_keep_medium", True)) and bool(c.get("ds4_student_early_stop", False))
    if pol == "frontier":
        return bool(c.get("frontier_early_stop", True))
    return False


def _surplus_students(P, it, runs):
    c = P.cfg["calib"]
    pol = calib.policy(P.cfg)
    if pol == "frontier":
        candidates = [r for r in runs if r.get("who") in ("glm", "neon", "teacher") and _unstarted(r)
                      and not calib.remote_job(r, P.ledger) and not
                      (r.get("launch_permit") and not Path(r["launch_permit"]).exists())]
        if not candidates:
            return []
        current = calib.current_runs(_package_runs(it, runs), P.cfg)
        # Any unstarted S9 intent that is no longer current (wrong role/model/agent/effort/package/policy) is surplus.
        obsolete = [r for r in candidates if r not in current]
        unsent = [r for r in current if r in candidates]
        if not unsent:
            return obsolete
        action, what, k = calib.frontier_plan([r for r in current if r not in unsent], P.cfg)
        keep_ids = set()
        if action == "run" and k > 0:
            matching = [r for r in unsent if r.get("who") == what]
            keep_ids = {r.get("job_name") for r in matching[:k]}
        return obsolete + [r for r in unsent if r.get("job_name") not in keep_ids]
    early_stop = (not c.get("ds4_keep_medium", True)) and bool(c.get("ds4_student_early_stop", False))
    batched = c.get("ds4_student_batch_size") is not None
    if pol != "ds4" or (not early_stop and not batched):
        return []
    candidates = [r for r in runs if r.get("who") == "glm" and _unstarted(r)
                  and not calib.remote_job(r, P.ledger) and not
                  (r.get("launch_permit") and not Path(r["launch_permit"]).exists())]
    if not candidates:
        return []
    current = calib.current_runs(_package_runs(it, runs), P.cfg)
    unsent = [r for r in current if r in candidates]
    if not unsent:
        return []
    action, what, k = calib.ds4_plan([r for r in current if r not in unsent], P.cfg)
    if (early_stop and action == "label" and isinstance(what, str) and not what.startswith("parked")
            and what not in calib.keep_labels(P.cfg)):
        return unsent
    if batched:
        allowed = k if (action == "run" and what == "glm") else 0
        if len(unsent) > allowed:
            return unsent[allowed:]
    return []


def _cancel_surplus_students(P, it, runs):
    for rec in _surplus_students(P, it, runs):
        calib.bind_reservation(rec, P.ledger)
        _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")


def _obsolete_policy_intents(P, runs):
    """Unstarted S9 intents incompatible with the active policy when switching away from frontier (e.g. to
    sequential, which never launches neon or frontier-policy intents).  Started jobs are preserved for settlement."""
    if calib.policy(P.cfg) != "sequential":
        return []
    return [r for r in runs if (r.get("who") == "neon" or r.get("policy") == "frontier") and _unstarted(r)
            and not calib.remote_job(r, P.ledger) and not
            (r.get("launch_permit") and not Path(r["launch_permit"]).exists())]


def _started_obsolete_policy_intents(P, runs):
    """Started local frontier/neon intents that must be adopted and settled when switched to sequential."""
    if calib.policy(P.cfg) != "sequential":
        return []
    return [r for r in runs if (r.get("who") == "neon" or r.get("policy") == "frontier")
            and r.get("outcome") is None and r.get("state") in ("intent", "reserved")
            and calib.job_started(r)]


def _cancel_obsolete_policy_intents(P, it, runs):
    for rec in _obsolete_policy_intents(P, runs):
        calib.bind_reservation(rec, P.ledger)
        _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")


def _s9_early_drop_ready(cfg, what, pending, ledger=None) -> bool:
    """True when early-stop decided an unkept drop label (medium/easy/neon_easy/opus_easy) while surplus local runs
    are still live, so S9 can route directly into finish_job_stage -> _abandon_runs to stop them."""
    return (calib.is_wave_policy(cfg)
            and _wave_early_stop_active(cfg)
            and bool(pending)
            and isinstance(what, str)
            and not what.startswith("parked")
            and what not in calib.keep_labels(cfg)
            and all(r.get("who") in ("glm", "teacher", "neon") and not calib.remote_job(r, ledger) for r in pending))


def _ingest_finished_local_s9(P, it, rec):
    """Adopt an unstarted/unadopted finished local S9 run so its ledger_call is bound before ingesting its outcome."""
    jd = Path(rec["job_dir"])
    if rec.get("state") in ("intent", "reserved") or (not rec.get("ledger_call") and rec.get("model")):
        rec.setdefault("item", it.item_id)
        calib.adopt_started(P.cfg, rec, P.ledger, lambda r: _save_run(it, r))
    return _ingest_run(P, it, rec, "S9", jd, after=False)


def _drain_finished_local_s9(P, it, runs):
    """Under wave-policy early-stop, ingest any already-finished local S9 runs before deciding launches,
    cancelling surplus intents, or abandoning running siblings.  Returns (runs, err_reason_or_None)."""
    if not _wave_early_stop_active(P.cfg):
        return runs, None
    ingested = False
    for r in list(runs):
        if r.get("outcome") is not None or calib.remote_job(r, P.ledger):
            continue
        jd = Path(r["job_dir"])
        if (read_json(jd / "result.json", {}) or {}).get("finished_at"):
            try:
                _ingest_finished_local_s9(P, it, r)
                ingested = True
            except Exception as exc:
                P.store.event("ingest_error", item=it.item_id, job=r.get("job_name"), error=str(exc)[:300])
                return runs, f"awaiting ingest of finished run {r['job_name']}"
    if ingested:
        runs = read_json(it.p("calib", "runs.json"), []) or []
    return runs, None


def _ds4_plan_decision(P, it) -> tuple[bool, str | None]:
    """Return (decisive, label) from current-package S9 runs when wave hard-only switches are active.
    Preserves the distinction between a decisive parked:* decision and an undecided plan."""
    c = P.cfg["calib"]
    pol = calib.policy(P.cfg)
    if pol == "ds4" and c.get("ds4_keep_medium", True) and not c.get("ds4_drop_teacher_all_pass", False):
        return False, None
    if pol not in ("ds4", "frontier"):
        return False, None
    s9_runs = _job_runs(P.cfg, it, "S9")
    pkg_runs = _package_runs(it, s9_runs)
    if not pkg_runs:
        return False, None
    act, what, _ = calib.wave_plan(pkg_runs, P.cfg)
    if act == "label" and isinstance(what, str):
        return True, what
    return False, None


def _ds4_current_label(P, it) -> str | None:
    """Return the decisive non-parked ds4_plan label from current-package S9 runs when hard-only switches are active."""
    decisive, what = _ds4_plan_decision(P, it)
    if decisive and what and not what.startswith("parked"):
        return what
    return None


def _ds4_parked_unreviewable(P, it) -> str | None:
    """Return a decisive current-package parked:* label that is not reviewable under current config, else None."""
    decisive, what = _ds4_plan_decision(P, it)
    if decisive and what and what.startswith("parked") and not review.reviewable(P.cfg, what):
        return what
    return None


def _ds4_ineligible_label(P, it) -> str | None:
    """Return an unkept wave-policy label when hard-only switches make an already-labelled S9R item ineligible
    for review/release under current config, else None."""
    c = P.cfg["calib"]
    pol = calib.policy(P.cfg)
    if pol == "ds4" and c.get("ds4_keep_medium", True) and not c.get("ds4_drop_teacher_all_pass", False):
        return None
    if pol not in ("ds4", "frontier"):
        return None
    keep = calib.keep_labels(P.cfg)
    decisive, what = _ds4_plan_decision(P, it)
    if decisive:
        # Decisive current-package plan (kept OR parked:*) takes precedence over any older stored label.
        return what if (what and not what.startswith("parked") and what not in keep) else None
    if pol == "frontier":
        # Never drop an S9R item on an obsolete non-frontier stored label (e.g. ds4 medium); _frontier_needs_recalib
        # routes it back to S9 for fresh frontier verification instead.
        return None
    eff = calib.effective_label(P.cfg, it.state)
    if eff and not eff.startswith("parked") and eff not in keep:
        return eff
    return None


def _frontier_needs_recalib(P, it) -> bool:
    """True when calib.policy = 'frontier' and an item at S9R lacks decisive current-package frontier evidence
    (e.g. switched from ds4/sequential or verifier identity changed), so S9R must return it to S9."""
    if calib.policy(P.cfg) != "frontier":
        return False
    decisive, _ = _ds4_plan_decision(P, it)
    return not decisive


def _current_frontier_cohort(P, it) -> dict | None:
    """Current decisive frontier decision + counted cohort signature, or None when not under a decisive frontier plan."""
    if calib.policy(P.cfg) != "frontier":
        return None
    decisive, what = _ds4_plan_decision(P, it)
    if not decisive or not what:
        return None
    pkg_runs = _package_runs(it, _job_runs(P.cfg, it, "S9"))
    return calib.frontier_cohort_signature(pkg_runs, P.cfg, what)


def _frontier_review_stale(P, it, review_runs: list[dict]) -> bool:
    """True under calib.policy = 'frontier' when an S9R item's decisive kept label or counted evidence cohort
    changed since the current review round was entered/prepared, requiring a fresh review round."""
    if calib.policy(P.cfg) != "frontier":
        return False
    decisive, plan_lbl = _ds4_plan_decision(P, it)
    if not decisive or not plan_lbl or plan_lbl not in calib.keep_labels(P.cfg):
        return False
    cur_cohort = _current_frontier_cohort(P, it)
    if plan_lbl != it.state.get("calib_label"):
        return True
    return any(r.get("outcome") in (None, "done") and r.get("frontier_review_cohort") != cur_cohort
               for r in review_runs)


def _started_frontier_intents(runs):
    return [r for r in runs if r.get("who") in ("glm", "neon", "teacher") and r.get("outcome") is None
            and r.get("state") in ("intent", "reserved") and calib.job_started(r)]


def _surplus_teachers(P, it, runs):
    if not _teacher_policy_changed(P.cfg):
        return []
    candidates = [r for r in runs if r.get("who") == "teacher" and _unstarted(r)
              and not calib.remote_job(r, P.ledger) and not
              (r.get("launch_permit") and not Path(r["launch_permit"]).exists())]
    if not candidates:
        return []
    current = calib.current_runs(_package_runs(it, runs), P.cfg)
    unsent = [r for r in current if r in candidates]
    if unsent:
        action, who, count = calib.ds4_plan([r for r in current if r not in unsent], P.cfg)
        needed = count if (action, who) == ("run", "teacher") else 0
        return unsent[needed:]
    return []


def _started_teacher_intents(runs):
    return [r for r in runs if r.get("who") == "teacher" and r.get("outcome") is None
            and r.get("state") in ("intent", "reserved") and calib.job_started(r)]


def _ds4_repackage(P, it, runs) -> bool:
    """Before any launch: False when pkg/ carries the configured limits; True when the item was moved (back to PKG,
    or parked when the package limits cannot be read / the repackage kept failing).  Unstarted and mismatched runs
    are cancelled instead of being launched on the old package (money spent on the wrong task)."""
    have, want = calib.task_limits(it.p("pkg")), calib.wanted_limits(P.cfg)
    eligible = calib.current_runs(_package_runs(it, runs), P.cfg)
    for rec in runs:
        if rec.get("outcome") is None and rec not in eligible and _unstarted(rec):
            _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
    if have is not None and have == want:
        return False
    if have is None:
        finish_job_stage(P, it, "parked", "calib:pkg_limits_unreadable")
        return True
    live = [r for r in runs if r.get("outcome") is None and calib.remote_job(r, P.ledger)]
    if live:
        it.finish("waiting", f"awaiting {len(live)} remote run(s) under the old package limits, then PKG")
        return True
    tries = int(it.state.get("calib_repackage_tries", 0))
    if tries >= DS4_REPACKAGE_TRIES:
        finish_job_stage(P, it, "parked",
                         f"calib:repackage_failed (task limits {have} -> {want} after {tries} tries)")
        return True
    pol = calib.policy(P.cfg)
    for rec in runs:
        if rec.get("outcome") is not None or (rec.get("limits") == want and rec.get("policy") == pol):
            continue
        if _unstarted(rec):
            _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
        elif calib.pending_launcher(rec, P.ledger):
            it.finish("waiting", f"awaiting {rec['job_name']} under the old package limits, then PKG")
            return True
    it.state["calib_repackage_tries"] = tries + 1
    P.store.event("calib_repackage", item=it.item_id, have=have, want=want, tries=tries + 1)
    it.goto("PKG", f"repackage: task limits {have} -> {want} ({pol})")
    return True


def _s9_skip_prior_easy(P, it, runs) -> bool:
    if not calib.prior_easy_unchanged(it.state, runs, _package_runs(it, runs), P.cfg):
        return False
    it.state["calib_label"] = "easy"
    it.save()
    P.store.event("calib_prior_easy_skipped", item=it.item_id)
    finish_job_stage(P, it, "dropped", "label:easy (ds4: prior easy unchanged; skipped rerun)")
    return True


def _s9_ds4(P, it, runs, pending):
    """Wave-based S9 calibration (calib.policy in ('ds4', 'frontier')): launch the planned wave runs, then label."""
    if not pending and _s9_skip_prior_easy(P, it, runs):
        return None
    pol = calib.policy(P.cfg)
    act, what, k = calib.wave_plan(_package_runs(it, runs), P.cfg)
    if it.state.get("harden_pending"):
        if _frontier_pending_harden_valid(P.cfg, it):
            return start_hardening(P, it)
        # wave policies without a matching frontier hardening transaction clear stale pending starts from other policies
        it.state.pop("harden_pending", None)
        it.state.pop("harden_kind", None)
        it.save()
        P.store.event("calib_harden_ignored", item=it.item_id, reason=f"calib.policy {pol} has no hardening loop")
    if act == "label" and not pending:
        return _s9_label(P, it, what)
    if act == "label":
        if _s9_early_drop_ready(P.cfg, what, pending, P.ledger):
            # Ingest any already-finished local sibling, then abandon still-running ones BEFORE writing summary/label
            # so every finished pass is preserved and the final label/summary reflects settled runs.
            runs, drain_err = _drain_finished_local_s9(P, it, runs)
            if drain_err:
                return it.finish("waiting", f"{drain_err} (then {what})")
            pending = [r for r in runs if r.get("outcome") is None]
            act, what, k = calib.wave_plan(_package_runs(it, runs), P.cfg)
            if act != "label":
                return it.finish("waiting", f"calib {pol}: {act} {what or ''} queued")
            if not pending:
                return _s9_label(P, it, what)
            if not _s9_early_drop_ready(P.cfg, what, pending, P.ledger):
                return it.finish("waiting", f"awaiting {pending[-1]['who']} run {pending[-1]['job_name']} (then {what})")
            _abandon_runs(P, it, "dropped")
            runs = read_json(it.p("calib", "runs.json"), []) or []
            if any(r.get("abandon_pending") and r.get("outcome") is None for r in runs):
                drop_rsn = (f"label:{what} ({pol}: early_stop)" if pol == "frontier"
                            else f"label:{what} (ds4: ds4_keep_medium=false)")
                it.state["pending_job_finish"] = dict(stage="S9", status="dropped",
                                                      reason=drop_rsn, info={}, recompute_ds4=True)
                return it.finish("waiting", "awaiting local launcher termination")
            act, what, _ = calib.wave_plan(_package_runs(it, runs), P.cfg)
            return _s9_label(P, it, what)
        # a park / label decided while runs are still out (e.g. an infra streak): let them finish first
        return it.finish("waiting", f"awaiting {pending[-1]['who']} run {pending[-1]['job_name']} (then {what})")
    if act == "run":
        last = next((r for r in reversed(runs) if r.get("who") == what and r.get("outcome") is not None), None)
        wait = calib.preflight_wait(P.cfg, last)
        if wait and not pending:
            return it.finish("waiting", wait)
        if not wait:
            wave = calib.next_wave(runs)
            launched = 0
            for _ in range(max(k, 0)):
                out, ret = _launch_calib_run(P, it, what, wave=wave)
                it.load()
                if it.state.get("status") not in ("active", "waiting"):
                    # the launch paused the item (budget) or moved it: never downgrade that to "waiting"
                    return ret
                if out != "submitted":
                    if launched or pending:
                        break                   # the rest wait for a slot; the item waits on its running jobs
                    return ret
                launched += 1
            if launched:
                it.state["status"] = "waiting"
                it.save()
                ev_name = "calib_frontier_launched" if pol == "frontier" else "calib_ds4_launched"
                P.store.event(ev_name, item=it.item_id, who=what, n=launched, wave=wave, policy=pol)
    runs = read_json(it.p("calib", "runs.json"), []) or []
    pend = [r for r in runs if r.get("outcome") is None]
    if pend:
        return it.finish("waiting", f"awaiting {len(pend)} run(s): {', '.join(r['job_name'] for r in pend[:4])}")
    return it.finish("waiting", f"calib {pol}: {act} {what or ''} queued")


def _write_calib_summary(P, it, runs, label):
    """calib/summary.json + one line in <run>/calib-index.jsonl: every run (who, model, outcome, minutes, cost,
    job dir) and the label, so the trajectories of this calibration can be found without the item state."""
    keep = ("who", "n", "model", "job_name", "outcome", "result_type", "minutes", "cost_usd", "cost_kind", "job_dir",
            "policy", "epoch")
    rows = [{k: r.get(k) for k in keep} | {"reward": (r.get("trial") or {}).get("reward")}
            for r in runs if not r.get("obsolete_probe_job")]
    doc = dict(item_id=it.item_id, label=label, policy=calib.policy_tag(P.cfg),
               epoch=int(it.state.get("calib_epoch", 0)), counts=it.state.get("calib_counts"), runs=rows,
               pkg_sha=calib.pkg_sha(it.p("pkg")) if it.p("pkg").is_dir() else None, ts=time.time())
    write_json(it.p("calib", "summary.json"), doc)
    try:
        with open(P.store.root / "calib-index.jsonl", "a") as fh:
            fh.write(json.dumps(doc, default=str) + "\n")
    except OSError as e:
        P.store.event("calib_index_failed", item=it.item_id, error=str(e)[:200])


def _s9_label(P, it, what):
    if calib.is_wave_policy(P.cfg):
        runs = read_json(it.p("calib", "runs.json"), []) or []
        try:
            runs = _package_runs(it, runs)
            cnt = calib.wave_counts(runs, P.cfg)
            it.state["calib_counts"] = calib.wave_summary(cnt, P.cfg, what)
        except calib._Park:
            pass
        _write_calib_summary(P, it, runs, what)
        if what not in calib.keep_labels(P.cfg) and not what.startswith("parked"):
            if difficulty.frontier_should_harden(P.cfg, it, what, runs):
                return start_hardening(P, it, trigger_who=("neon" if what == "neon_easy" else "teacher"))
            it.state["calib_label"] = what
            it.save()
            return _finish_unkept_label(P, it, what)     # wave policies: unkept drops bypass review overrides
        # wave policies have their own scale and no S9b variant loop: kept labels are reviewed below
        it.state["calib_label"] = what
        it.save()
        return _outcome_label(P, it, what)
    it.state["calib_label"] = what
    it.save()
    if what == "easy" and difficulty.variant_rounds_left(P.cfg, it):
        # S9b: the student passed both decisive runs -> re-author a harder variant of this task and re-calibrate
        # it instead of discarding the version (difficulty.start_hardening, kind="variant"; own depth + budget)
        return start_hardening(P, it, kind=difficulty.KIND_VARIANT)
    return _outcome_label(P, it, what)


def _outcome_label(P, it, what):
    """Route a decided label: review at S9R when it is kept (calib.keep_labels; under ds4 hard / medium / frontier),
    else S10 / parked / dropped."""
    keep = calib.keep_labels(P.cfg)
    if it.state.get("timeout_fix_requires_review"):
        it.state["review_round"] = review.next_round(it.dir, it.state)
        return it.goto("S9R", f"label:{what}; verifier timeout fixed")
    if not P.cfg.get("review", {}).get("enabled"):
        scopes = _probe_scopes(it)
        if scopes or what == "frontier":
            why = review_gate(P, it, scopes)
            if why and scopes:
                return _park_unreviewed(P, it, scopes)
            if why:
                return finish_job_stage(P, it, "parked", f"frontier:unreviewed ({why})")
            if what == "frontier" or what in keep:
                return it.advance("S9", "S10", label=what)
    if review.reviewable(P.cfg, what):
        # S9R: kept labels must pass the review before S10; parked:teacher_failed is reviewed as a diagnosis.
        # A fresh round number per version: review job names / verdict records never collide with an earlier
        # version's (a hardened / variant version is reviewed again under its own round).
        it.state["review_round"] = review.next_round(it.dir, it.state)
        return it.goto("S9R", f"label:{what}")
    if what.startswith("parked"):
        return finish_job_stage(P, it, "parked", what)
    if what in keep:
        return it.advance("S9", "S10", label=what)
    return _finish_unkept_label(P, it, what)


def _launch_calib_run(P, it, what, *, wave=None):
    """Prepare and launch the next run of `what` (glm / neon / teacher).  Returns ("submitted", result) when a job was
    submitted (result: the item's waiting state), else ("stop", result) -- the caller returns result.  wave: the
    launch wave the run belongs to (wave policies launch several runs at once)."""
    c = P.cfg["calib"]
    runs = read_json(it.p("calib", "runs.json"), [])
    n = max((int(r.get("n") or 0) for r in runs if r["who"] == what), default=0) + 1
    full = _slots_full(P, who=what) if c.get("allow_submit") else None
    if full:
        # checked before anything is prepared or persisted: the next step starts this run from scratch (same n)
        return "stop", it.finish("waiting", f"calib {what} run {n} queued: {full}")
    if c.get("prepare_command") and calib.prepared_dir(P.cfg, what):
        # environment-preparation hook: build the run-ready copy of pkg/ before the job config points at it
        prep = calib.ensure_prepared(P.cfg, it.dir, what)
        if not prep.get("reused"):
            P.store.event("calib_prepared", item=it.item_id, who=what, ok=prep.get("ok"), sec=prep.get("sec"),
                          error=(prep.get("error") or "")[:300])
        if not prep.get("ok"):
            return "stop", it.finish("waiting", f"calib blocked: prepare_command failed ({(prep.get('error') or '')[:120]}); "
                                        "fix and run `tbsgen calib prepare --item ID`")
    stale = calib.stale_prepared(P.cfg, it.dir, what, int(it.state.get("calib_epoch", 0)))
    if stale:
        return "stop", it.finish("waiting", f"calib blocked: {stale}")
    rec = calib.prepare(P.cfg, it.dir, what, n, epoch=int(it.state.get("calib_epoch", 0)))
    if wave is not None:
        rec["wave"] = wave
    if rec.get("blocked"):
        return "stop", it.finish("waiting", f"calib blocked: {rec['blocked']}")
    if not c.get("allow_submit"):
        rec["launch_permit"] = calib.new_permit(Path(rec["config"]).parent)
        _save_run(it, rec)
        P.store.event("calib_submit_prepared", item=it.item_id, who=what, config=rec["config"])
        return "stop", it.finish("waiting", f"prepared {what} run {n}; submit disabled (calib.allow_submit=false)")
    cap = P.cfg["budget"].get("run_usd_total")
    if cap is not None and calib.actual_spend(P.ledger) >= float(cap):
        # reservations only gate admission; a single Harbor run has no hard cost ceiling, so once settled
        # actual spend reaches the cap no further run is started (review #6)
        return "stop", it.finish("paused", f"budget:run_total_actual ({calib.actual_spend(P.ledger):.2f} >= {cap})")
    it.state.pop("infra_backoff_until", None)     # a new scheduled run ends the no-model backoff
    with slot_lock(P, what):
        full = _slots_full(P, rec["job_name"], rec["who"])
        if not full:
            _save_run(it, rec)                               # intent persisted before reserve/launch (review #3)
            rec = calib.launch(P.cfg, rec, P.ledger, lambda r: _save_run(it, r))
    if full:
        # nothing persisted: the next step prepares this run again (same n; the prepared copy is reused)
        return "stop", it.finish("waiting", f"calib {what} run {n} queued: {full}")
    P.store.event("calib_submitted" if rec.get("submitted") else "calib_launch_failed", item=it.item_id, who=what,
                  config=rec["config"], state=rec["state"])
    if rec.get("state") == "remote_unknown":
        return "stop", it.finish("parked", f"remote_unknown: {rec['job_name']}")
    if rec.get("launch_uncertain") and rec["state"] == "reserved":
        return "stop", it.finish("waiting", "launch_grace", job=rec["job_name"])
    if rec.get("submitted"):
        return "submitted", it.finish("waiting", f"submitted {what} run {n}: {rec['job_name']}")
    return "stop", it.goto("S9", f"launch failed: {rec.get('error', '')[:120]}")


def ingest(P, it, job_dir: str | None = None) -> dict:
    """Attach a finished Harbor job to its pending run.  The job must be that run's own job (job name, task path,
    agent model all match) and each run is consumed once; repairs a crash between saving runs.json and the item
    state (review #3/#4)."""
    with it.operator_lock():
        stage = "S9R" if job_stage(it) == "S9R" else "S9"
        runs = _job_runs(P.cfg, it, stage)
        rec = _pick_pending(runs, job_dir)
        if rec is None:
            if runs and runs[-1].get("outcome") is not None and it.state.get("status") == "waiting":
                _after_ingest(P, it, runs[-1], stage)
                return dict(recovered=True, job_name=runs[-1]["job_name"])
            raise ValueError(f"no pending {'review' if stage == 'S9R' else 'calibration'} run for this item")
        jd = Path(job_dir or rec["job_dir"])
        if calib.remote_job(rec, P.ledger):
            if _remote_parked(it):
                raise ValueError("remote_unknown requires calib resolve-remote")
            save = _save_review if stage == "S9R" else _save_run
            action = _reconcile_remote(P, it, rec, save)
            if action == "remote_unknown":
                raise ValueError("remote_unknown requires calib resolve-remote")
            if action == "waiting" and not (read_json(jd / "result.json", {}) or {}).get("finished_at"):
                raise ValueError(f"job not finished yet: {jd}")
        return _ingest_run(P, it, rec, stage, jd)


def _pick_pending(runs, job_dir: str | None):
    """The pending run an ingest / launch refers to.  A job dir given on the command line names the run whose own job
    it is (calib.policy ds4 keeps several runs out at once); without one the first pending run is used."""
    pend = [r for r in runs if calib.pending_launcher(r)]
    if job_dir:
        want = Path(job_dir).resolve()
        for r in pend:
            if r.get("job_dir") and Path(r["job_dir"]).resolve() == want:
                return r
        for r in pend:
            if r.get("job_name") and (want.name == r["job_name"] or r["job_name"] in want.name):
                return r
        # no run owns this directory: fall back to the first pending one, whose identity check reports the mismatch
    return pend[0] if pend else None


def manual_launch(P, it, job, attempt):
    """Start the current manual job under admission locks, then wait outside both locks."""
    import subprocess
    from .budget import BudgetStop

    if not it.p("state.json").is_file():
        raise ValueError(f"unknown item: {it.item_id}")
    with it.operator_lock(), slot_lock(P):
        stage = it.state["stage"]
        if stage not in ("S9", "S9R") or it.state["status"] not in ("active", "waiting"):
            raise ValueError("item has no current open attempt")
        review_job = stage == "S9R"
        directory = "review" if review_job else "calib"
        runs = _job_runs(P.cfg, it, stage) or []
        if not review_job:
            runs, drain_err = _drain_finished_local_s9(P, it, runs)
            if drain_err:
                raise ValueError(drain_err)
            _cancel_surplus_teachers(P, it, runs)
            _cancel_surplus_students(P, it, runs)
            _cancel_obsolete_policy_intents(P, it, runs)
        else:
            cur_rnd = int(it.state.get("review_round") or 1)
            rnd_runs = [r for r in runs if r.get("n") == cur_rnd]
            if (_ds4_ineligible_label(P, it) or _ds4_parked_unreviewable(P, it)
                    or _frontier_needs_recalib(P, it) or _frontier_review_stale(P, it, rnd_runs)):
                for r in rnd_runs:
                    if _unstarted(r) and not calib.remote_job(r, P.ledger) and not (
                            r.get("launch_permit") and not Path(r["launch_permit"]).exists()):
                        calib.bind_reservation(r, P.ledger)
                        _cancel_probe_job(P, it, r, _save_review, kind="cancelled_unstarted")
                pol = calib.policy(P.cfg)
                if _frontier_needs_recalib(P, it):
                    raise ValueError("item requires current frontier calibration before review")
                if _frontier_review_stale(P, it, rnd_runs):
                    raise ValueError("review was prepared for a different frontier decision/cohort")
                raise ValueError(f"item is ineligible for review under {pol} policy")
        rec = next((r for r in runs if r.get("job_name") == job), runs[-1] if runs else {})
        if (rec.get("job_name") != job or rec.get("attempt", rec.get("n")) != attempt
                or rec.get("outcome") is not None or rec.get("state") not in ("intent", "reserved")
                or rec.get("launch_attempted") or calib.job_started(rec) or calib.remote_job(rec, P.ledger)
                or it.state.get("calib_epoch", 0) != rec.get("calib_epoch" if review_job else "epoch", 0)):
            raise ValueError("job is not the current open attempt")
        if not review_job and calib.is_wave_policy(P.cfg) and not calib.current_runs(_package_runs(it, [rec]), P.cfg):
            _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
            raise ValueError(f"job is not a current {calib.policy(P.cfg)} attempt")
        if (not review_job and calib.policy(P.cfg) == "sequential"
                and (rec.get("who") == "neon" or rec.get("policy") == "frontier")):
            _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
            raise ValueError("job is not a current sequential attempt")
        if review_job and (not P.cfg["review"]["enabled"] or rec["n"] != (it.state.get("review_round") or 1)):
            raise ValueError("review is no longer current")
        if legacy_report_id(it) or (review_job and (review.job_contract(rec) != review.CURRENT_CONTRACT
                or set(_probe_scopes(it)) - set(rec.get("suspected_scopes", [])))):
            raise ValueError("attempt requires an updated gate or review")
        permit = rec.get("launch_permit")
        if permit and not Path(permit).is_file():
            raise ValueError("launch permit already revoked or claimed")
        cfg = review.review_cfg(P.cfg) if review_job else P.cfg
        c = cfg["calib"]
        conf = read_json(Path(rec["config"]))
        if not isinstance(conf, dict):
            raise ValueError("prepared job config is missing or unreadable")
        if review_job:
            from .models import ModelError
            try:
                calib.check_review_agent(cfg, rec, conf)
            except ModelError as e:
                # same outcome as the automatic path (pipeline: model:config pause), persisted under the item lock
                it.finish("paused", f"model:{e.cls}", paused_stage=stage)
                P.store.event("stage_error", item=it.item_id, stage=stage, cls=e.cls, err=str(e)[:300])
                raise ValueError(str(e)) from e
            stale = review.bind_launch_snapshot(it.dir, rec, conf)
        else:
            stale = calib.bind_launch_task(cfg, it.dir, rec, conf)
        if stale:
            raise ValueError(stale)
        if calib.apply_current_effort(cfg, rec["who"], conf):   # prepared before an effort change
            write_json(Path(rec["config"]), conf)
        why = calib.network_problem(cfg, Path(rec["task"]), conf) or _slots_full(P, job, rec["who"])
        if why or _cap_reached(P) is not None:
            raise ValueError(why or "run budget exhausted")
        save = _save_review if review_job else _save_run
        if not permit:  # upgrade a prepared intent from before manual launch permits
            permit = rec["launch_permit"] = calib.new_permit(Path(rec["config"]).parent)
        calib.bind_reservation(rec, P.ledger)
        rec["command"] = calib.manual_command(it.dir, job, attempt, P.cfg.get("config_path"))
        log = it.p(directory, job + ".log").resolve()
        root = calib.role(c, rec["who"], "harbor_root")
        launcher = calib.role_launcher(c, rec["who"])
        argv = [f"./{launcher}", "run", rec["config"]] if root and launcher else [
            "harbor", "run", "--config", rec["config"], "--yes"]
        rec.update(state="reserved", launch_attempted=time.time(), log=str(log), tmux=None,
                   remote_route=calib.is_remote_launcher(c, launcher if root else None))
        save(it, rec)
        try:
            rec["ledger_call"] = P.ledger.reserve_job(
                rec, lambda r: save(it, r), rec["model"], stage, it.item_id, float(c["est_usd_per_run"]), send=True)
        except BudgetStop:
            if rec["state"] == "reserved":
                rec.pop("launch_attempted")
                rec["state"] = "intent"
                save(it, rec)
            raise
        calib.apply_review_budget(cfg, rec, P.ledger, rec["ledger_call"], conf)
        try:
            Path(permit).rename(permit + ".claimed")
        except FileNotFoundError:
            raise ValueError("launch permit already revoked or claimed") from None
        rec.update(state="launched", submitted=True)
        save(it, rec)
        # The wrapper records the exit even if the operator's CLI is interrupted.
        try:
            wrapper = ["sh", "-c", '"$@"; rc=$?; echo "$rc" > "$0"; exit "$rc"', str(log) + ".exit"]
            argv = calib.review_launcher_argv(cfg, rec, P.ledger, argv)
            with log.open("w") as output:
                process = subprocess.Popen(wrapper + argv, cwd=root if root and launcher else None,
                                           stdout=output, stderr=subprocess.STDOUT)
        except OSError as exc:
            _settle_not_launched(P, it, rec, save, f"could not start launcher: {exc}", confirmed=True)
            raise
        rec["manual_launcher_pid"] = process.pid
        save(it, rec)
    return process.wait()


def _check_remote_not_started(P, jd, rec, force_local_gone):
    exit_file = Path(rec["log"] + ".exit") if rec.get("log") else None
    exited = exit_file and exit_file.exists()
    alive = calib.session_alive(P.cfg["calib"], rec)
    if alive is True:
        raise ValueError("cannot confirm not-started while the local launcher is alive")
    if alive is None and not force_local_gone:
        raise ValueError("cannot determine local session status: confirm it is gone and use --force-local-gone")
    if exit_file and not exited and exit_file.exists():
        raise ValueError("launcher exited during the check: verify the remote job again")
    if (jd / "config.json").exists() or (jd / "result.json").exists() or any(jd.glob("*/result.json")):
        raise ValueError("cannot confirm not-started with a top-level result, job config or trial results")
    # A tmux client can still create the session after the probe. Race its atomic claim.
    if permit := rec.get("launch_permit"):
        try:
            Path(permit).rename(permit + ".revoked")
        except FileNotFoundError:
            if Path(permit + ".claimed").is_file():
                raise ValueError("permit already claimed: the launch may be running") from None
            if not Path(permit + ".revoked").is_file():
                raise ValueError("cannot confirm launch permit was revoked") from None


def resolve_remote(P, it, job, *, synced, ended_without_result=False, remote_task=None, force_local_gone=False):
    """Resolve a parked run or restore a waiting remote run's missing identity mapping."""
    if not it.p("state.json").is_file():
        raise ValueError(f"unknown item: {it.item_id}")
    with it.operator_lock():
        stage = job_stage(it)
        if stage in ("S4c", "S5G"):
            return _resolve_remote_agent(P, it, stage, job, synced, ended_without_result, remote_task, force_local_gone)
        if stage not in ("S9", "S9R"):
            raise ValueError("no pending remote run for this item")
        runs = _job_runs(P.cfg, it, stage)
        rec = next((r for r in runs if r.get("job_name") == job), None)
        if (rec and rec.get("outcome") is not None and _remote_parked(it)
                and it.state["reason"] == f"remote_unknown: {job}"):
            # Resolution committed to runs.json before the item transition.
            _after_ingest(P, it, rec, stage)
            return dict(job_name=job, recovered=True)
        if not rec or rec.get("outcome") is not None:
            raise ValueError(f"no remote_unknown run named {job} for this item")
        jd = Path(rec["job_dir"])
        if rec.get("state") != "remote_unknown":
            if not (synced and remote_task and rec.get("state") == "launched" and it.state["status"] == "waiting"
                    and rec.get("remote_route") and not rec.get("remote_marker") and not calib.has_remote_marker(rec)):
                raise ValueError(f"no remote_unknown run named {job} for this item")
            tasks = (read_json(jd / "config.json", {}) or {}).get("tasks") or [{}]
            if remote_task != tasks[0].get("path") or remote_task == rec.get("task"):
                raise ValueError("job identity mismatch: --remote-task must match the job's remote task path")
        save = _save_review if stage == "S9R" else _save_run
        if synced or ended_without_result:
            trials, complete = calib.remote_trial_set(jd, stage, contract=review.job_contract(rec))
            if synced and not complete:
                raise ValueError(f"incomplete remote trial set: {jd}; use --ended-without-result (--died) "
                                 "if fully synced and ended")
            calib.restore_remote_marker(jd, rec, remote_task, review=stage == "S9R", partial=not trials)
            if trials:
                settlement = None if complete else _unfinished_job_cost(P, rec, jd, confirmed=True)
                return _ingest_run(P, it, rec, stage, jd, trial_dirs=trials, settlement=settlement, confirmed_sync=True)
            calib.check_job_identity(jd, rec, review=stage == "S9R", partial=True)
            _settle_dead_job(P, it, rec, save, confirmed=True)
        else:
            _check_remote_not_started(P, jd, rec, force_local_gone)
            _settle_not_launched(P, it, rec, save, "operator confirmed remote job did not start", confirmed=True)
        _after_ingest(P, it, rec, stage)
        return dict(job_name=job, cost_usd=rec["cost_usd"], cost_kind=rec["cost_kind"])


def _resolve_remote_agent(P, it, stage, job, synced, ended_without_result, remote_task, force_local_gone):
    from . import codeagent, stages_a
    path = it.p(stage, "run.json")
    rec = codeagent.read_agent_run(P.cfg, it, stage) or {}
    if (rec.get("job_name") != job or
            (rec.get("state") != "remote_unknown" and it.state.get("reason") != f"remote_unknown: {job}")):
        raise ValueError(f"no remote_unknown run named {job} for this item")
    jd = Path(rec["job_dir"])
    with stages_a._agent_slot_lock(P):
        if rec.get("state") == "remote_unknown":
            if synced or ended_without_result:
                complete = codeagent.complete_remote_agent(P.cfg, rec, final=True)
                if synced and not complete:
                    raise ValueError(f"incomplete remote trial set: {jd}")
                if ended_without_result and complete:
                    raise ValueError("job has a complete result: use --synced")
                calib.restore_remote_marker(jd, rec, remote_task, review=False, partial=not synced)
            if synced:
                calib.check_job_identity(jd, rec)
                rec = codeagent.collect_agent(P.cfg, path, rec, P.ledger)
            elif ended_without_result:
                calib.check_job_identity(jd, rec, partial=True)
                verdict = failclass.classify(jd, rec)
                if verdict.kind == failclass.NO_MODEL_CALL:
                    # no agent files / usage / reported cost: the reservation is not a model charge
                    usd, kind, usage = 0.0, "not_started", None
                else:
                    usd, kind, usage = _unfinished_job_cost(P, rec, jd, confirmed=True)
                if rec.get("ledger_call"):
                    P.ledger.settle(rec["ledger_call"], usd, status="error", kind=kind, usage=usage,
                                    note=f"remote agent ended without a complete result ({failclass.note(verdict)})")
                rec.update(state="finished", outcome="no_result", finished_ts=time.time(), cost_usd=usd, cost_kind=kind,
                           failure_class=verdict.kind, error_signature=verdict.signature,
                           error_signature_short=verdict.short)
                calib.archive_run_marker(rec)
                write_json(path, rec, pool_index=it.pool_index)
            else:
                _check_remote_not_started(P, jd, rec, force_local_gone)
                rec["ledger_call"] = P.ledger.cancel_unstarted_job(
                    it.item_id, stage, rec.get("reservation_key") or json.dumps([it.item_id, stage, job]),
                    rec.get("ledger_call"), "not_launched")
                calib.archive_run_marker(rec)
                rec.update(state="launch_failed", not_started=True, cost_kind="not_launched", cost_usd=0.0)
                write_json(path, rec, pool_index=it.pool_index)
        elif rec.get("state") not in ("launch_failed", "finished"):
            raise ValueError(f"no remote_unknown run named {job} for this item")
        if rec.get("not_started"):
            stages_a._withdraw_admission(P, it, stage, job=job, why="not_launched")
            stages_a._record_nostart(it, stage, job)
    finish = it.state.pop("pending_job_finish", None)
    if finish:
        finish_job_stage(P, it, finish["status"], finish["reason"], **finish["info"])
    elif rec.get("not_started"):
        stages_a._launch_failed(it, stage)
    else:
        it.goto(stage, "remote agent result collected")
    return dict(job_name=job, cost_usd=rec["cost_usd"], cost_kind=rec["cost_kind"])


def _after_ingest(P, it, rec, stage):
    calib.archive_run_marker(rec)
    if _remote_parked(it) and any(r.get("state") == "remote_unknown" and r.get("outcome") is None
                                  for r in _job_runs(P.cfg, it, stage)):
        return
    if it.state.get("probe_migration_job_stage") == stage and any(
            r.get("outcome") is None for r in _job_runs(P.cfg, it, stage)):
        if it.state["status"] != "paused":
            it.state["status"] = "waiting"
            it.state.pop("reason", None)
        it.save()
        return
    finish = it.state.pop("pending_job_finish", None)
    migrating = it.state.pop("probe_migration_job_stage", None)
    parked = _remote_parked(it)
    if parked:
        it.state.pop("reason", None)
    # A drop from the parked job takes precedence over the deferred item transition.
    if stage == "S9R" and (parked or migrating or finish and calib.remote_job(rec, P.ledger)) and _received_drop(it, rec):
        return _route_review(P, it, rec, rec["n"])
    if finish:
        if finish.get("recompute_ds4") and stage == "S9":
            s9_runs = _job_runs(P.cfg, it, "S9")
            if any(r.get("outcome") is None for r in s9_runs):
                it.state["pending_job_finish"] = finish
                it.save()
                return
            act, what, _ = calib.wave_plan(_package_runs(it, s9_runs), P.cfg)
            if act == "label":
                return _s9_label(P, it, what)
            paused = it.state.get("status") == "paused"
            it.state.update(stage="S9", status="paused" if paused else "active")
            it.save()
            return
        return finish_job_stage(P, it, finish["status"], finish["reason"], **finish["info"])
    # a budget-paused item was drained by its watcher, not resumed: the next `run` / `resume` decides about it
    paused = it.state.get("status") == "paused"
    it.state.update(stage="S6A_run" if migrating else stage, status="paused" if paused else "active")
    it.save()


def _ingest_run(P, it, rec, stage, jd, *, trial_dirs=None, settlement=None, confirmed_sync=False, after=True):
    remote = calib.remote_job(rec, P.ledger)
    if stage == "S9R" and (jd / "tbsgen-remote.json").is_file():
        remote = True  # --job-dir can supply a synced directory outside the launcher's default location.
    if remote and trial_dirs is None:
        trial_dirs, complete = calib.remote_trial_set(jd, stage, contract=review.job_contract(rec))
        if not complete:
            raise ValueError(f"incomplete remote trial set: {jd}")
    if not remote and not (read_json(jd / "result.json", {}) or {}).get("finished_at"):
        raise ValueError(f"job not finished yet: {jd}")
    calib.check_job_identity(jd, rec, review=stage == "S9R")
    if stage == "S9R":
        final_sync = confirmed_sync or bool(rec.get("log") and Path(rec["log"] + ".exit").exists())
        return _ingest_review(P, it, rec, jd, remote=remote, trial_dirs=trial_dirs, settlement=settlement,
                              final_sync=final_sync)
    runs = read_json(it.p("calib", "runs.json"), [])
    used = {r.get("trial", {}).get("job_dir") for r in runs if r.get("outcome") is not None}
    if str(jd.resolve()) in used:
        raise ValueError(f"job dir already consumed: {jd}")
    try:
        trials = calib.collect(jd, rec.get("model"), P.cfg["models"].get("prices", {}),
                               trial_dirs=trial_dirs, require_metrics=remote)
    except FileNotFoundError as e:
        if not remote:
            raise
        _park_missing_trial(P, it, rec, _save_run, e)
    if not trials:
        raise ValueError("no trial results in job dir")
    t = dict(calib.final_trial(jd, trials, duration_matters=rec.get("policy") not in ("ds4", "frontier")),
             job_dir=str(jd.resolve()))
    usd, kind, usage = settlement or calib.job_cost(trials)
    verdict = failclass.classify(jd, rec, trials=trials)
    rec.update(failure_class=verdict.kind, error_signature=verdict.signature,
               error_signature_short=verdict.short, deterministic=failclass.repeat_is_deterministic(verdict))
    if t["outcome"] == "infra" and t["result_type"] != "ambiguous_retry" and verdict.kind == failclass.NO_MODEL_CALL:
        # provably no model call: settle 0 instead of the reservation, and do not count it in the infra streak
        usd, kind, usage = 0.0, "not_started", None
        rec["no_model_call"] = True
        it.state["infra_backoff_until"] = time.time() + float(P.cfg["calib"].get("infra_backoff_s") or 600)
    rec.update(outcome=t["outcome"], result_type=t["result_type"], minutes=t["minutes"], trial=t,
               cost_usd=usd, cost_kind=kind, n_trials=len(trials), ingested_ts=time.time(),
               trial_verifier_timeouts={r["trial"]: r.get("exception") in _VERIFIER_TIMEOUT_EXCEPTIONS for r in trials})
    if remote:
        calib.bind_started_call(P.cfg, rec, P.ledger)
        rec["state"] = "launched"
    if rec.get("ledger_call"):
        # unknown cost: the reservation stands in (cost_kind "reservation"), but actual_spend() does not count it
        P.ledger.settle(rec["ledger_call"], usd, kind=kind, usage=usage,
                        note=f"S9 cost {kind}, outcome={t['outcome']}, result_type={t['result_type']}")
    _save_run(it, rec)
    if after:
        _after_ingest(P, it, rec, "S9")
    return t


def _oracle_gate_ok(it) -> bool:
    """The last S7 gate report of the current version passed the oracle (reference) gate."""
    g = passed_gate_report(it.p("gates"), it.state).get("gates", {})
    return g.get("oracle") is True


def _probe_scopes(it):
    return review.suspected_scopes(passed_gate_report(it.p("gates"), it.state))


def _park_unreviewed(P, it, scopes):
    why = "parked:probe_unreviewed"
    return finish_job_stage(P, it, "parked", why, detail={"suspected_scopes": scopes})


FORMAL_REVIEW_REASONS = ("formal review required", "verifier timeout fixed: fresh review required")


def formal_review_park(it):
    return (it.state["status"] == "parked" and it.state["stage"] in ("S9R", "S10")
            and str(it.state.get("reason", "")).startswith(FORMAL_REVIEW_REASONS))


def resume_formal_review(cfg, it):
    """Resume a parked release only when a fresh round can review the package it must release."""
    if not cfg["review"]["enabled"] or not formal_review_park(it):
        return False
    required = it.state.get("requires_formal_review_sha")
    models = cfg["review"].get("release_models")
    if required and required != calib.pkg_sha(it.p("pkg")):
        return False
    if models is not None and review.review_cfg(cfg)["calib"]["teacher_model"] not in models:
        return False
    if it.state["stage"] == "S10":
        it.state["review_round"] = review.next_round(it.dir, it.state)
    it.goto("S9R", "resuming formal review")
    return True


def _current_review(it, sha):
    v = read_json(it.p("review", "verdict.json"), None)
    if not v:
        return None, "no review verdict"
    if (v.get("round") is None or v["round"] != it.state.get("review_round")
            or v.get("calib_epoch", 0) != it.state.get("calib_epoch", 0)):
        return None, "review verdict of another round / calibration epoch"
    if v.get("pkg_sha") != sha:
        return None, "package changed after the review"
    return v, None


def _completed_review_job(it, verdict):
    for job in read_json(it.p("review/runs.json"), []):
        if (job.get("job_name") and job["job_name"] == verdict.get("job") and job.get("outcome") == "done"
                and job.get("n") == verdict["round"] and job.get("pkg_sha") == verdict["pkg_sha"]
                and job.get("calib_epoch", 0) == verdict.get("calib_epoch", 0)):
            return job
    return None


def review_gate(P, it, scopes=None, current=None) -> str | None:
    """Why S10 must not release this item yet (None = may release): with review on and a reviewable label, the
    current package, calibration epoch and review round need a recorded pass.  Frontier tasks also need a confirmed reference."""
    scopes = _probe_scopes(it) if scopes is None else scopes
    frontier = it.state.get("calib_label") == "frontier"
    required = it.state.get("requires_formal_review_sha")
    if not (frontier or scopes or required or it.state.get("timeout_fix_requires_review")
            or review.reviewable(P.cfg, it.state.get("calib_label"))):
        return None
    v, why = current or _current_review(it, calib.pkg_sha(it.p("pkg")))
    if why:
        return why
    if required and required != v["pkg_sha"]:
        return "formal review required for a different package"
    norm = v.get("_normalized") or {}
    if norm.get("verdict") != "pass":
        return f"review verdict {norm.get('verdict')}"
    if required or scopes or v.get("probe_findings"):
        job = _completed_review_job(it, v)
        if job is None:
            return "verdict of another review job" if required else "probe verdict of another review job"
        if required:
            bound = _bound_verdict(it, job, v["round"])
            if (not bound or not job.get("model") or bound.get("model") != job["model"]
                    or v.get("model") != job["model"]):
                return "formal verdict missing its completed review job or reviewer model"
            if (not job.get("review_task_sha") or bound.get("review_task_sha") != job["review_task_sha"]
                    or v.get("review_task_sha") != job["review_task_sha"]):
                return "formal verdict lacks a verified review task snapshot"
            models = P.cfg["review"].get("release_models")
            if models is not None and job["model"] not in models:
                return f"review model {job['model']} is not in review.release_models"
            if _job_judgment(bound, job)["verdict"] != "pass":
                return "completed formal review did not pass"
        if _job_judgment(v, job)["verdict"] != "pass":
            return "invalid verdict for the submitted review contract"
        if _needs_new_review(job, v, scopes, P.cfg["review"]["enabled"]):
            return "probe findings require a new review"
    if it.state.get("calib_label") == "frontier":
        fp = review.frontier_problems(norm, _oracle_gate_ok(it))
        if fp:
            return "frontier not confirmed: " + "; ".join(fp)[:200]
    if calib.policy(P.cfg) == "frontier":
        cur_cohort = _current_frontier_cohort(P, it)
        if cur_cohort is not None and v.get("frontier_review_cohort") != cur_cohort:
            return "frontier review does not match current decision/cohort"
    return None


def _needs_ds4_rescore(P, it):
    runs = _job_runs(P.cfg, it, "S9")
    return calib.wave_plan(_package_runs(it, runs), P.cfg) != ("label", it.state.get("calib_label"), 0)


def _return_to_calibration(P, it):
    pol = calib.policy(P.cfg)
    withdraw(P, it.item_id, f"current {pol} evidence required")
    it.state.pop("calib_label", None)
    it.state.pop("calib_counts", None)
    return it.goto("S9", f"current {pol} evidence required")


def s10(P, it):
    from . import diversity
    from .stages_a import _agent_slot_lock
    # Serialize the inventory read and manifest append with other S10 and S5G admissions in this run.
    with item_lock(it), _agent_slot_lock(P):
        it.load()
        if it.state["stage"] != "S10" or it.state["status"] not in ("active", "done"):
            return
        # A version already released (manifest append done, crash before "done") keeps its release: the diversity
        # decision is taken once per item, before the first append, not re-taken against a later inventory.
        scopes = _probe_scopes(it)
        previous = _live_release(P, it.item_id)
        label = it.state.get("calib_label")
        if calib.is_wave_policy(P.cfg):
            if _needs_ds4_rescore(P, it):
                return _return_to_calibration(P, it)
        if calib.is_wave_policy(P.cfg) and label not in calib.keep_labels(P.cfg):
            withdraw(P, it.item_id, f"S10 ineligible {calib.policy(P.cfg)} label: {label}")
            return _finish_unkept_label(P, it, label)
        why = None if previous else diversity.admission(P, it, "S10")
        if why:
            withdraw(P, it.item_id, why)
            return finish_job_stage(P, it, "parked", why)
        released = _release_reviewed(P, it, previous, scopes)
    if it.state.get("status") == "done" and it.state.get("image_tag"):
        from . import taskimage
        try:
            taskimage.gc(P.cfg, item_id=it.item_id, step_locked=True)
        except (OSError, ValueError) as e:
            P.store.event("taskimage_gc_failed", item=it.item_id, error=str(e))
    return released


def _release_reviewed(P, it, previous, scopes):
    sha = calib.pkg_sha(it.p("pkg"))
    if "requires_formal_review_sha" not in it.state:
        # Older versions already in calibration or at release will not revisit PKG/S9P.
        epoch = it.state.get("calib_epoch", 0)
        if it.state.get("require_prepared_receipt") or any(it.p("prereview").glob(f"e{epoch}-r*.json")):
            it.state["requires_formal_review_sha"] = sha
            it.save()
    current = _current_review(it, sha)
    why = review_gate(P, it, scopes, current)
    if why and it.state.get("requires_formal_review_sha"):
        withdraw(P, it.item_id, f"S10 formal review gate: {why}")
        return finish_job_stage(P, it, "parked", f"formal review required: {why}")
    if why and not P.cfg["review"]["enabled"]:
        if scopes:
            return _park_unreviewed(P, it, scopes)
        return finish_job_stage(P, it, "parked", f"frontier:unreviewed ({why})")
    if why:
        # a release whose current package / epoch / round has no confirming pass must not stay published while the
        # review runs again (no-op when the item was never released)
        withdraw(P, it.item_id, f"S10 review gate: {why}")
        it.state["review_round"] = review.next_round(it.dir, it.state)
        return it.goto("S9R", f"S10 review gate: {why}")
    epoch = it.state.get("calib_epoch", 0)
    runs = read_json(it.p("calib", "runs.json"), [])
    evidence = runs
    if calib.is_wave_policy(P.cfg):
        evidence = calib.current_runs(_package_runs(it, runs), P.cfg)
        counts = calib.wave_counts(evidence, P.cfg)
        runs = (counts["neon"] + counts["tea"]) if calib.policy(P.cfg) == "frontier" else (counts["glm"] + counts["tea"])
    summ = [x for x in calib.run_summary(runs) if x["outcome"] is not None]
    rv, _ = current
    nv = (rv or {}).get("_normalized") or {}
    rev = None if rv is None else dict(
        verdict=nv.get("verdict"), round=rv["round"], revisions=it.state.get("review_revisions", 0),
        minor=[dict(id=i.get("id"), category=i.get("category"), title=i.get("title"))
               for i in nv.get("issues") or [] if i.get("severity") == "minor"],
        label_trustworthy=(nv.get("label_assessment") or {}).get("trustworthy"))
    if rv is not None:
        job = _completed_review_job(it, rv)
        if job and job.get("model"):
            rev["model"] = job["model"]
    if rv is None and not P.cfg["review"]["enabled"]:
        rev = dict(status="not_reviewed", reason="review_disabled")
    label = it.state.get("calib_label")
    extra = {}
    if label == "frontier":
        # a separate release channel: no model solved it (no passing trajectory); consumers keep it apart
        ev_runs = runs if calib.policy(P.cfg) == "frontier" else evidence
        extra = dict(frontier=calib.frontier_evidence(ev_runs, P.cfg),
                     reference_check=nv.get("reference_check") or {})
    record = dict(item_id=it.item_id, pkg=str(it.p("pkg")), label=label,
                  channel="frontier" if label == "frontier" else "main", **extra,
                  calib_runs=summ, result_types=[x["result_type"] for x in summ],
                  pkg_sha=sha, calib_epoch=epoch, review=rev, difficulty=_difficulty_summary(it))
    if calib.is_wave_policy(P.cfg):
        record["calib_counts"] = calib.wave_summary(counts, P.cfg, label)
    elif it.state.get("calib_counts"):
        record["calib_counts"] = it.state["calib_counts"]
    checked = it.state
    if it.load().state != checked:
        return
    if previous and "pkg_sha" not in previous and previous.get("pkg"):
        previous_pkg = Path(previous["pkg"])
        if "legacy_release_sha" in it.state:
            previous = dict(previous, pkg_sha=it.state["legacy_release_sha"])
        elif previous_pkg.is_dir():
            previous = dict(previous, pkg_sha=calib.pkg_sha(previous_pkg))
    if previous and all(previous.get(k) == v for k, v in record.items()):
        return it.advance("S10", None, status="done")
    rel = P.store.root / "release"
    rel.mkdir(exist_ok=True)
    _append_manifest(rel / "manifest.jsonl", dict(record, ts=time.time()))
    it.state.pop("legacy_release_sha", None)
    it.state.pop("timeout_fix_requires_review", None)
    it.advance("S10", None, status="done")


def _unfinished_job_cost(P, rec, jd, *, confirmed):
    """Recover costs from every trial, including trials missing their verdict artifacts."""
    costs = []
    for trial in sorted(jd.glob("*/")):
        if not confirmed and not (trial / "result.json").is_file():
            continue
        try:
            cost = calib.trial_cost(trial, rec.get("model"), P.cfg["models"].get("prices", {}))
        except (OSError, ValueError, TypeError, AttributeError):
            cost = {}
        if cost.get("cost_usd") is not None or not confirmed:
            costs.append(cost)
    return calib.job_cost(costs)


def _settle_dead_job(P, it, rec: dict, save=_save_run, *, confirmed=False):
    """The Harbor job of a launched run ended without a complete result: an infra run. Its cost is what
    the trials written so far show (tokens), else unknown (reservation kept, not counted as actual spend)."""
    if not confirmed and calib.remote_job(rec, P.ledger):
        return _reconcile_remote(P, it, rec, save)
    verdict = failclass.classify(Path(rec["job_dir"]), rec)
    if verdict.kind == failclass.NO_MODEL_CALL:
        usd, kind, usage = 0.0, "not_started", None
    else:
        usd, kind, usage = _unfinished_job_cost(P, rec, Path(rec["job_dir"]), confirmed=confirmed)
    if rec.get("ledger_call"):
        P.ledger.settle(rec["ledger_call"], usd, status="error", kind=kind, usage=usage,
                        note="harbor job ended without a complete result")
    exf = Path(rec.get("log", "") + ".exit")
    ex = exf.read_text().strip() if exf.exists() else "none recorded"
    rec.update(state="died", outcome="infra", result_type="infra", cost_usd=usd, cost_kind=kind,
               failure_class=verdict.kind, error_signature=verdict.signature,
               error_signature_short=verdict.short, deterministic=failclass.repeat_is_deterministic(verdict),
               error=f"launcher exit {ex}; harbor job ended without a complete result")
    if verdict.kind == failclass.NO_MODEL_CALL and (rec.get("ledger_stage") or "S9") == "S9":
        rec["no_model_call"] = True
        it.state["infra_backoff_until"] = time.time() + float(P.cfg["calib"].get("infra_backoff_s") or 600)
    save(it, rec)
    P.store.event("calib_job_died", item=it.item_id, job=rec["job_name"], cost_kind=kind)


def rewake(cfg: dict, it, P=None) -> bool:
    """Under the item lock: re-read the item and, if still reschedulable, make it active (recorded in history)."""
    with item_lock(it):
        it.load()
        if not reschedulable(cfg, it, P):
            return False
        it.state["history"].append(dict(stage=it.state["stage"], result="rewake", prev_reason=it.state.get("reason"),
                                        ts=time.time()))
        it.state["status"] = "active"
        it.save()
        return True


def reschedulable(cfg: dict, it, P=None) -> bool:
    """An S9 item that is waiting although no job of it is running: prepared-only intents (allow_submit was
    off), a blocked prepare / launch, or a reserved run.  With calib.allow_submit=true `run` steps it again.
    P (pipeline): the ds4 check of a free slot needs the run-wide slot view; without it only a fully idle item
    (no pending launcher) is reschedulable."""
    stage = it.state.get("stage")
    if stage not in ("S9", "S9R") or it.state.get("status") != "waiting":
        return False
    if it.state.get("pending_job_finish"):
        return False  # the watcher completes the saved terminal transition after settlement
    disabled = stage == "S9R" and not cfg["review"]["enabled"]
    runs = _job_runs(cfg, it, stage) or []
    if (P is not None and stage == "S9" and not cfg["calib"].get("allow_submit")
            and ((_teacher_policy_changed(cfg)
                  and (_started_teacher_intents(runs) or _surplus_teachers(P, it, runs) or _surplus_students(P, it, runs)))
                 or (calib.policy(cfg) == "frontier"
                     and (_started_frontier_intents(runs) or _surplus_students(P, it, runs)))
                 or (calib.policy(cfg) == "sequential"
                     and (_obsolete_policy_intents(P, runs) or _started_obsolete_policy_intents(P, runs))))):
        return True
    if P is not None and stage == "S9R" and (
            _ds4_ineligible_label(P, it) or _ds4_parked_unreviewable(P, it)
            or _frontier_needs_recalib(P, it) or _frontier_review_stale(P, it, [
                r for r in runs if r.get("n") == int(it.state.get("review_round") or 1)])):
        pending_r = [r for r in runs if r.get("outcome") is None]
        if not any(calib.remote_job(r, P.ledger) for r in pending_r):
            return True
    if not disabled and not cfg["calib"].get("allow_submit") and not any(
            r.get("launch_attempted") and r.get("state") in ("intent", "reserved") for r in runs):
        if P is not None and stage == "S9" and (
                (calib.policy(cfg) == "ds4" and not cfg["calib"].get("ds4_keep_medium", True))
                or calib.policy(cfg) == "frontier"):
            act, who, k = calib.wave_plan(_package_runs(it, runs), cfg)
            pending = [r for r in runs if r.get("outcome") is None]
            if not pending and act == "label" and isinstance(who, str):
                if calib.policy(cfg) == "frontier" or (not who.startswith("parked") and who not in calib.keep_labels(cfg)):
                    return True
            # After frozen migration cancels an obsolete frontier intent, wake S9 once to prepare a fresh manual command.
            if not pending and calib.policy(cfg) == "frontier" and act == "run" and k > 0:
                return True
            if _wave_early_stop_active(cfg) and act == "label" and _s9_early_drop_ready(cfg, who, pending, P.ledger):
                return True
        return False
    if not disabled and runs and calib.preflight_wait(cfg, runs[-1]):
        return False
    if not any(calib.pending_launcher(r) for r in runs):
        return True
    # wave policies launch per slot: while some runs of the wave are still out, a free slot goes to the runs the
    # plan still needs (wave_plan: ("run", who, k) with k > 0 while the plan has more launches); also wake items
    # whose early-stop already fixed a dropped label while surplus local runs are still live.
    if stage == "S9" and P is not None and calib.is_wave_policy(cfg):
        act, who, k = calib.wave_plan(_package_runs(it, runs), cfg)
        if act == "run" and k > 0:
            # only the route the plan launches next: a full Opus pool must not hold back a student/neon run
            return _slots_full(P, who=who) is None
        pending = [r for r in runs if r.get("outcome") is None]
        if act == "label" and _s9_early_drop_ready(cfg, who, pending, P.ledger):
            return True
    return False


def paused_jobs(P, it):
    stage = job_stage(it)
    if it.state.get("status") != "paused" or stage not in ("S9", "S9R"):
        return False
    runs = _job_runs(P.cfg, it, stage)
    if any(calib.pending_launcher(r, P.ledger, include_attempted=True) for r in runs):
        return True
    return (stage == "S9" and not P.cfg["calib"].get("allow_submit")
            and (bool(_surplus_students(P, it, runs))
                 or (calib.policy(P.cfg) == "frontier" and bool(_started_frontier_intents(runs)))
                 or (calib.policy(P.cfg) == "sequential"
                     and bool(_obsolete_policy_intents(P, runs) or _started_obsolete_policy_intents(P, runs)))))


def poll_calibration(P, it):
    """One watcher pass.  A budget-paused item keeps its runs live, so it is drained here too (its finished jobs are
    ingested / settled; its status stays paused until `run` resumes it)."""
    with item_lock(it):
        it.load()
        stage = job_stage(it)
        if stage not in ("S9", "S9R") or not (it.state["status"] in ("waiting", "paused") or _remote_parked(it)):
            return None
        runs = _job_runs(P.cfg, it, stage)
        if stage == "S9" and it.state["status"] in ("waiting", "paused") and not P.cfg["calib"].get("allow_submit"):
            if _teacher_policy_changed(P.cfg):
                return _poll_frozen_teachers(P, it, runs)
            if calib.policy(P.cfg) == "frontier":
                return _poll_frozen_frontier(P, it, runs)
            if calib.policy(P.cfg) == "sequential" and (
                    _obsolete_policy_intents(P, runs) or _started_obsolete_policy_intents(P, runs)):
                return _poll_frozen_sequential_migration(P, it, runs)
        return _poll_job_runs(P, it, stage, runs)


def _poll_frozen_sequential_migration(P, it, runs):
    """Reconcile obsolete frontier/neon intents after switching to sequential while allow_submit=false: cancel
    unstarted intents, adopt started local jobs, and settle without launching new frontier runs."""
    result = None
    error = None
    for rec in _obsolete_policy_intents(P, runs):
        try:
            calib.bind_reservation(rec, P.ledger)
            _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
            result = dict(item=it.item_id, action="reconciled")
        except Exception as exc:
            detail = dict(item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
            P.store.event("ingest_error", **detail)
            error = dict(action="ingest_error", **detail)
    for rec in _started_obsolete_policy_intents(P, runs):
        try:
            calib.adopt_started(P.cfg, rec, P.ledger, lambda r: _save_run(it, r))
            result = dict(item=it.item_id, action="reconciled")
        except Exception as exc:
            detail = dict(item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
            P.store.event("ingest_error", **detail)
            error = dict(action="ingest_error", **detail)
    cur_runs = _job_runs(P.cfg, it, "S9")
    return _poll_job_runs(P, it, "S9", cur_runs) or error or result


def _poll_frozen_frontier(P, it, runs):
    """Reconcile frontier S9 items while allow_submit=false: cancel surplus/unavailable intents, adopt started local
    intents, ingest finished runs, and finalize terminal labels/parks without starting new jobs."""
    result = None
    error = None
    for rec in _surplus_students(P, it, runs):
        try:
            calib.bind_reservation(rec, P.ledger)
            _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
            result = dict(item=it.item_id, action="reconciled")
        except Exception as exc:
            detail = dict(item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
            P.store.event("ingest_error", **detail)
            error = dict(action="ingest_error", **detail)
    for rec in _started_frontier_intents(runs):
        try:
            calib.adopt_started(P.cfg, rec, P.ledger, lambda r: _save_run(it, r))
            result = dict(item=it.item_id, action="reconciled")
        except Exception as exc:
            detail = dict(item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
            P.store.event("ingest_error", **detail)
            error = dict(action="ingest_error", **detail)
    cur_runs = _job_runs(P.cfg, it, "S9")
    result = _poll_job_runs(P, it, "S9", cur_runs) or result
    it.load()
    cur_runs = _job_runs(P.cfg, it, "S9")
    for rec in _surplus_students(P, it, cur_runs):
        try:
            calib.bind_reservation(rec, P.ledger)
            _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
            result = dict(item=it.item_id, action="reconciled")
        except Exception as exc:
            detail = dict(item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
            P.store.event("ingest_error", **detail)
            error = dict(action="ingest_error", **detail)
    it.load()
    cur_runs = _job_runs(P.cfg, it, "S9")
    if (it.state.get("status") == "waiting" and not it.state.get("probe_migration_job_stage")
            and not it.state.get("pending_job_finish")
            and not any(r.get("outcome") is None for r in cur_runs)):
        act, what, _ = calib.frontier_plan(_package_runs(it, cur_runs), P.cfg)
        if act == "label" and isinstance(what, str):
            _s9_label(P, it, what)
            action_name = ("parked" if what.startswith("parked")
                           else ("kept" if what in calib.keep_labels(P.cfg) else "dropped"))
            result = dict(item=it.item_id, action=action_name)
    return error or result


def _poll_frozen_teachers(P, it, runs):
    surplus = _surplus_teachers(P, it, runs)
    surplus_s = _surplus_students(P, it, runs)
    result = None
    error = None
    for rec in surplus_s:
        try:
            calib.bind_reservation(rec, P.ledger)
            _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
            result = dict(item=it.item_id, action="reconciled")
        except Exception as exc:
            detail = dict(item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
            P.store.event("ingest_error", **detail)
            error = dict(action="ingest_error", **detail)
    for rec in runs:
        if rec.get("who") != "teacher" or rec.get("outcome") is not None:
            continue
        try:
            if rec in surplus:
                calib.bind_reservation(rec, P.ledger)
                _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
            elif rec.get("state") in ("intent", "reserved") and calib.job_started(rec):
                calib.adopt_started(P.cfg, rec, P.ledger, lambda r: _save_run(it, r))
            else:
                action = _poll_job_runs(P, it, "S9", [rec])
                if action and action["action"] == "ingest_error":
                    raise ValueError(action["error"])
                result = action or result
                continue
            result = dict(item=it.item_id, action="reconciled")
        except Exception as exc:
            detail = dict(item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
            P.store.event("ingest_error", **detail)
            error = dict(action="ingest_error", **detail)
    students = [r for r in runs if r.get("who") != "teacher"]
    if students or not (result or error):
        # Preserve pending terminal transitions when every teacher is finished.
        pending = students if any(r.get("outcome") is None for r in runs) else runs
        result = _poll_job_runs(P, it, "S9", pending) or result
    # Under ds4_keep_medium=False, recheck surplus student cancellation after student/teacher ingests, and
    # finalize an unkept waiting drop when zero pending runs remain (never mid-regate or with pending_job_finish).
    if calib.policy(P.cfg) == "ds4" and not P.cfg["calib"].get("ds4_keep_medium", True):
        it.load()
        cur_runs = _job_runs(P.cfg, it, "S9")
        for rec in _surplus_students(P, it, cur_runs):
            try:
                calib.bind_reservation(rec, P.ledger)
                _cancel_probe_job(P, it, rec, _save_run, kind="cancelled_unstarted")
                result = dict(item=it.item_id, action="reconciled")
            except Exception as exc:
                detail = dict(item=it.item_id, job=rec.get("job_name"), error=str(exc)[:300])
                P.store.event("ingest_error", **detail)
                error = dict(action="ingest_error", **detail)
        it.load()
        cur_runs = _job_runs(P.cfg, it, "S9")
        if (it.state.get("status") == "waiting" and not it.state.get("probe_migration_job_stage")
                and not it.state.get("pending_job_finish")
                and not any(r.get("outcome") is None for r in cur_runs)):
            act, what, _ = calib.ds4_plan(_package_runs(it, cur_runs), P.cfg)
            if act == "label" and isinstance(what, str) and not what.startswith("parked") and what not in calib.keep_labels(P.cfg):
                _s9_label(P, it, what)
                result = dict(item=it.item_id, action="dropped")
    return error or result


def _poll_job_runs(P, it, stage, runs):
    live = [r for r in runs if calib.pending_launcher(
        r, P.ledger, include_attempted=it.state["status"] == "paused" or r.get("abandon_pending"))
        or (r.get("outcome") is None and r.get("abandon_pending") and not calib.remote_job(r, P.ledger))]
    # several runs can be out at once (calib.policy ds4): ingest the finished jobs first, so a finished job does
    # not hold its slot behind an earlier one -- least of all behind an ambiguous remote run, which is handled
    # only after every finished sibling has been collected
    paused = it.state.get("status") == "paused"
    done = [r for r in live if r.get("state") != "remote_unknown"
            and not (paused and calib.remote_job(r, P.ledger))
            and (read_json(Path(r["job_dir"]) / "result.json", {}) or {}).get("finished_at")]
    cur = (done[0] if done else None) or next(
        (r for r in live if r.get("state") == "remote_unknown"), None) or (live[0] if live else None)
    if (_remote_parked(it) or paused) and not done:
        remote_runs = ([r for r in live if calib.remote_job(r, P.ledger)] if paused else
                       [r for r in live if r.get("state") == "remote_unknown"])
        for cur in remote_runs:
            save = _save_run if stage == "S9" else _save_review
            cfg = review.review_cfg(P.cfg) if stage == "S9R" else P.cfg
            action = calib.reconcile_remote(cfg, cur, P.ledger, lambda r: save(it, r))
            if action not in ("not_started", "awaiting_ingest"):
                if calib.remember_remote_marker(cur):
                    save(it, cur)
                continue
            # the launcher's end is proven: unpark and let this tick attach / reschedule through the normal path
            if action == "not_started":
                it.state["infra_backoff_until"] = time.time() + float(P.cfg["calib"].get("infra_backoff_s") or 600)
            if not paused and not any(r is not cur and r.get("state") == "remote_unknown" for r in live):
                it.state["status"] = "active"
                it.state.pop("reason", None)
            it.save()
            P.store.event("remote_unknown_reconciled", item=it.item_id, stage=stage, job=cur["job_name"],
                          action=action)
            if action == "awaiting_ingest":
                try:
                    t = _ingest_run(P, it, cur, stage, Path(cur["job_dir"]))
                    return dict(item=it.item_id, action="reconciled_ingest", job=cur["job_name"],
                                outcome=t.get("outcome"), result_type=t.get("result_type"))
                except ValueError as e:
                    return dict(item=it.item_id, action="ingest_error", job=cur["job_name"], error=str(e)[:300])
            if it.state.get("probe_migration_job_stage") == stage:
                _after_ingest(P, it, cur, stage)
            return dict(item=it.item_id, action="reconciled", job=cur["job_name"], result=action)
        cur = next((r for r in live if not calib.remote_job(r, P.ledger)), None)
        if not paused or cur is None:
            return None
    if cur is None:
        if runs and runs[-1].get("outcome") is not None and (
                it.state.get("pending_job_finish") or it.state.get("probe_migration_job_stage")):
            _after_ingest(P, it, runs[-1], stage)
            return dict(item=it.item_id, action="recovered", job=runs[-1]["job_name"])
        return None
    remote = calib.remote_job(cur, P.ledger)
    if remote:
        save = _save_run if stage == "S9" else _save_review
        action = _reconcile_remote(P, it, cur, save)
        if action == "remote_unknown":
            return dict(item=it.item_id, action=action, job=cur["job_name"])
        if action != "awaiting_ingest":
            return None
    jd = Path(cur["job_dir"])
    if remote or (read_json(jd / "result.json", {}) or {}).get("finished_at"):
        try:
            if (not remote and stage == "S9" and cur.get("abandon_pending")
                    and (cur.get("state") in ("intent", "reserved") or (not cur.get("ledger_call") and cur.get("model")))):
                cur.setdefault("item", it.item_id)
                calib.adopt_started(P.cfg, cur, P.ledger, lambda r: _save_run(it, r))
            t = _ingest_run(P, it, cur, stage, jd)
            return dict(item=it.item_id, action="ingest", job=cur["job_name"], outcome=t.get("outcome"),
                        result_type=t.get("result_type"))
        except (ValueError, OSError) as e:
            return dict(item=it.item_id, action="ingest_error", job=cur["job_name"], error=str(e)[:300])
    c = P.cfg["calib"]
    kind = "launcher_failed" if calib.launcher_failed(cur, c) else \
        "job_died" if calib.launcher_died(cur, c) else None
    if kind is None and it.state.get("status") == "paused":
        for sibling in live:
            if sibling is cur:
                continue
            if calib.launcher_failed(sibling, c):
                cur, kind = sibling, "launcher_failed"
                break
            if calib.launcher_died(sibling, c):
                cur, kind = sibling, "job_died"
                break
    if kind is None:
        return None
    if cur.get("abandon_pending"):
        save = _save_run if stage == "S9" else _save_review
        _abandon_run(P, it, cur, save, stage, "abandoned")
        if cur.get("outcome") is not None:
            _after_ingest(P, it, cur, stage)
    elif it.state.get("status") == "paused":
        save = _save_run if stage == "S9" else _save_review
        jd = Path(cur["job_dir"])
        if kind == "launcher_failed" and not (jd / "config.json").exists() and not any(jd.glob("*/result.json")):
            _settle_not_launched(P, it, cur, save, "launcher ended without a job")
        else:
            _settle_dead_job(P, it, cur, save=save)
        it.save()
    elif it.state.get("probe_migration_job_stage"):
        save = _save_run if stage == "S9" else _save_review
        job_dir = Path(cur["job_dir"])
        if ((job_dir / "config.json").exists() or (job_dir / "result.json").exists()
                or any(job_dir.glob("*/result.json"))):
            _settle_dead_job(P, it, cur, save=save)
        else:
            _cancel_probe_job(P, it, cur, save)
        if cur.get("outcome") is not None:
            _after_ingest(P, it, cur, stage)
    else:
        it.state["status"] = "active"       # s9() / s9r() reconcile the dead launch
        it.save()
    return dict(item=it.item_id, action=kind, job=cur["job_name"])


def watch_tick(P, only: list[str] | None = None, max_steps: int = 50) -> dict:
    """One pass of `tbsgen calib watch`: attach every finished Harbor job of an S9-waiting item (calib-ingest),
    flag launchers that died without a job, then step the S9 items (label, or launch the next run: GLM ->
    teacher).  Returns what it did and the S9 items still open."""
    from .state import StepLockTimeout
    did = []
    busy = set()
    for it in P.store.items():
        if only and it.item_id not in only:
            continue
        stage = job_stage(it)
        formal = formal_review_park(it) and P.cfg["review"]["enabled"]
        if not formal and not paused_jobs(P, it) and not (stage in ("S9", "S9R") and (it.state.get("status") == "waiting" or _remote_parked(it))):
            continue
        try:
            with it.step_lock(timeout=60):
                if formal:
                    if resume_formal_review(P.cfg, it.load()):
                        did.append(dict(item=it.item_id, action="resume_formal_review"))
                    continue
                action = poll_calibration(P, it)
        except StepLockTimeout as exc:
            P.store.event("calib_watch_busy", item=it.item_id, reason=str(exc))
            busy.add(it.item_id)
            continue
        if action:
            did.append(action)
    s9 = [i.item_id for i in P.store.items() if i.item_id not in busy and (not only or i.item_id in only) and
          (i.state.get("stage") in ("S9", "S9R") or (_in_revision(i) and i.state.get("status") == "active") or
           _in_hardening(i))]
    if s9:
        P.run(max_steps=max_steps, only=s9)
    open_ = {}
    for i in P.store.items():
        if (not only or i.item_id in only) and (
                (i.state.get("status") in ("waiting", "active") and
                 (job_stage(i) in ("S9", "S9R") or _in_revision(i) or _in_hardening(i))) or
                paused_jobs(P, i) or harden_needs_step(i)):
            open_[i.item_id] = dict(stage=i.state["stage"], status=i.state["status"], reason=i.state.get("reason"))
    done = {i.item_id: dict(stage=i.state["stage"], status=i.state["status"], label=i.state.get("calib_label"))
            for i in P.store.items() if i.item_id in s9 and i.item_id not in open_}
    return dict(actions=did, open=open_, settled=done, ts=time.time())


def _in_hardening(it) -> bool:
    """A hardening round in progress (S5G..PKG of the new version) or an unfinished hardening transaction."""
    return bool(it.state.get("harden_active") or harden_needs_step(it))


def _in_revision(it) -> bool:
    return bool(it.state.get("prereview_pending") or it.state.get("review_revisions") or
                it.state.get("thresholds_locked") or it.state.get("review_revision_pending") or
                str(it.state.get("repair_from", "")).startswith("review:"))


# ------------------------------------------------------------------ S9R review
def _save_review(it, rec):
    runs = read_json(it.p("review", "runs.json"), [])
    for i, r in enumerate(runs):
        if r.get("job_name") == rec["job_name"]:
            runs[i] = rec
            break
    else:
        runs.append(rec)
    write_json(it.p("review", "runs.json"), runs, pool_index=it.pool_index)


def s9r(P, it):
    """S9R: launch the review agent for this round, or route its verdict.  Results are attached by
    `tbsgen calib-ingest` / `tbsgen calib watch` (same job lifecycle as S9: intent -> reserved -> launched)."""
    with item_lock(it):
        it.load()
        if it.state.get("stage") != "S9R" or it.state.get("status") != "active":
            return None
        return _s9r(P, it)


def _s9r(P, it):
    rcfg = review.review_cfg(P.cfg)
    c = rcfg["calib"]
    rv = P.cfg.get("review") or {}
    rnd = int(it.state.get("review_round") or 1)
    save = lambda r: _save_review(it, r)  # noqa: E731
    runs = [r for r in _job_runs(P.cfg, it, "S9R") if r.get("n") == rnd]
    sha, epoch = calib.pkg_sha(it.p("pkg")), int(it.state.get("calib_epoch", 0))
    scopes = _probe_scopes(it)
    review_disabled = not rv.get("enabled")
    ineligible_ds4 = _ds4_ineligible_label(P, it)
    parked_ds4 = None if ineligible_ds4 else _ds4_parked_unreviewable(P, it)
    recalib_frontier = False if (ineligible_ds4 or parked_ds4) else _frontier_needs_recalib(P, it)
    stale_frontier_rev = (False if (ineligible_ds4 or parked_ds4 or recalib_frontier)
                          else _frontier_review_stale(P, it, runs))
    stop_s9r_ds4 = ineligible_ds4 or parked_ds4 or recalib_frontier or stale_frontier_rev
    if not (recalib_frontier or stale_frontier_rev):
        for rec in runs:
            if _received_drop(it, rec):
                return _route_review(P, it, rec, rnd)
    for rec in runs:                                     # reconcile interrupted submissions / dead launches
        if rec.get("state") == "cancelled_unstarted" and rec.get("outcome") is None:
            rec["state"] = "intent"  # retry the same named job through admission
        if rec.get("outcome") is None and calib.remote_job(rec, P.ledger):
            if _reconcile_remote(P, it, rec, _save_review) == "remote_unknown":
                return
            continue
        if rec.get("outcome") is None and rec.get("state") in ("intent", "reserved"):
            started = calib.job_started(rec)
            if not started and not rec.get("launch_attempted"):
                if (review_disabled or stop_s9r_ds4 or review.job_contract(rec) != review.CURRENT_CONTRACT
                        or set(scopes) - set(rec.get("suspected_scopes", []))):
                    _cancel_probe_job(P, it, rec, _save_review, kind="cancelled_unstarted")
                    if rec.get("state") == "remote_unknown":
                        return
                    continue
            elif review_disabled or stop_s9r_ds4:
                # A manual job needs adoption. An uncertain launcher must be drained without resubmitting it.
                if started:
                    calib.adopt_started(rcfg, rec, P.ledger, save)
                else:
                    rec.update(state="launched", recovered=True)
                    save(rec)
                continue
            if not c.get("allow_submit") and not rec.get("launch_attempted"):
                return it.finish("waiting", f"review {rec['job_name']} in state {rec['state']}; submit disabled")
            started = calib.launch_evidence(c, rec)
            if started is None:
                return it.finish("waiting", "launch_grace", job=rec["job_name"])
            needs_launch = not started and not rec.get("launch_attempted")
            why = review.route_problem(P.cfg) if needs_launch else None
            if why:
                return it.finish("waiting", f"review blocked: {why}")
            cap = _cap_reached(P) if needs_launch else None
            if cap is not None:
                calib.bind_reservation(rec, P.ledger)
                P.ledger.cancel_unstarted(rec)
                rec.update(state="cancelled_unstarted", ledger_call=None)
                save(rec)
                return it.finish("paused", f"budget:run_total_actual ({calib.actual_spend(P.ledger):.2f} >= {cap})",
                                 paused_stage="S9R")
            with slot_lock(P, "review"):
                full = _slots_full(P, rec["job_name"], "review") if rec["state"] == "intent" and needs_launch else None
                if not full:
                    rec = calib.launch(rcfg, rec, P.ledger, save, started=started)
            if full:
                return it.finish("waiting", f"review {rec['job_name']} queued: {full}")
            if rec.get("blocked") and rec["state"] in ("intent", "reserved"):
                return it.finish("waiting", f"review blocked: {rec['blocked']}")
        elif rec.get("outcome") is None and rec.get("state") == "launched":
            why = calib.launcher_failed(rec, c)
            if why:
                _settle_not_launched(P, it, rec, _save_review, why)
            elif calib.launcher_died(rec, c):
                _settle_dead_job(P, it, rec, _save_review)
        if rec.get("state") == "remote_unknown":
            return it.finish("parked", f"remote_unknown: {rec['job_name']}")
    all_rnd = [r for r in read_json(it.p("review", "runs.json"), []) if r.get("n") == rnd]
    pending = [r for r in all_rnd if r.get("outcome") is None]
    pol = calib.policy(P.cfg)
    if ineligible_ds4:
        if any(calib.remote_job(r, P.ledger) for r in pending):
            return it.finish("waiting", f"awaiting remote review run before {pol} drop ({ineligible_ds4})")
        it.state["calib_label"] = ineligible_ds4
        it.save()
        return _finish_unkept_label(P, it, ineligible_ds4)
    if parked_ds4:
        if any(calib.remote_job(r, P.ledger) for r in pending):
            return it.finish("waiting", f"awaiting remote review run before {pol} park ({parked_ds4})")
        it.state["calib_label"] = parked_ds4
        it.save()
        return finish_job_stage(P, it, "parked", parked_ds4)
    if recalib_frontier:
        if any(calib.remote_job(r, P.ledger) for r in pending):
            return it.finish("waiting", "awaiting remote review run before returning to S9 (frontier)")
        if pending:
            _abandon_runs(P, it, "active")
            all_rnd = [r for r in read_json(it.p("review", "runs.json"), []) if r.get("n") == rnd]
            if any(r.get("outcome") is None for r in all_rnd):
                return it.finish("waiting", "awaiting local review launcher termination before returning to S9 (frontier)")
        return _return_to_calibration(P, it)
    decisive_ds4, plan_lbl = _ds4_plan_decision(P, it)
    if stale_frontier_rev and decisive_ds4 and plan_lbl:
        if any(calib.remote_job(r, P.ledger) for r in pending):
            return it.finish("waiting", "awaiting remote review run before fresh frontier review round")
        if pending:
            _abandon_runs(P, it, "active")
            all_rnd = [r for r in read_json(it.p("review", "runs.json"), []) if r.get("n") == rnd]
            if any(r.get("outcome") is None for r in all_rnd):
                return it.finish("waiting", "awaiting local review termination before fresh frontier review round")
        pkg_runs = _package_runs(it, _job_runs(P.cfg, it, "S9"))
        it.state["calib_label"] = plan_lbl
        it.state["calib_counts"] = calib.wave_summary(calib.wave_counts(pkg_runs, P.cfg), P.cfg, plan_lbl)
        it.state["review_round"] = review.next_round(it.dir, it.state)
        return it.goto("S9R", f"frontier decision/cohort changed -> fresh review ({plan_lbl})")
    if decisive_ds4 and plan_lbl and plan_lbl != it.state.get("calib_label") and (
            plan_lbl in calib.keep_labels(P.cfg) or plan_lbl.startswith("parked")):
        it.state["calib_label"] = plan_lbl
        it.save()
    if pending:
        return it.finish("waiting", f"awaiting review run {pending[-1]['job_name']}")
    # a verdict counts only for the package and calibration epoch it was submitted with
    runs = [r for r in all_rnd if r.get("pkg_sha") == sha and int(r.get("calib_epoch") or 0) == epoch]
    for rec in runs:
        reconsider = rec.get("outcome") == "invalid" or review_disabled and rec.get("obsolete_probe_review")
        if reconsider and review.job_contract(rec) != review.CURRENT_CONTRACT:
            v = _bound_verdict(it, rec, rnd)
            if v:
                norm = _job_judgment(v, rec)
                if norm["verdict"]:
                    rec.pop("obsolete_probe_review", None)
                    rec.update(outcome="done", verdict=norm["verdict"])
                    if _needs_new_review(rec, dict(v, _normalized=norm), scopes, rv.get("enabled")):
                        rec.update(outcome="infra", obsolete_probe_review=True)
                    save(rec)
    done = [r for r in runs if r.get("outcome") == "done"]
    if done:
        return _route_review(P, it, done[-1], rnd)
    if review_disabled:
        if it.state.get("timeout_fix_requires_review"):
            return finish_job_stage(P, it, "parked", "verifier timeout fixed: fresh review required")
        if it.state.get("requires_formal_review_sha"):
            return finish_job_stage(P, it, "parked", "formal review required for this package")
        if scopes:
            return _park_unreviewed(P, it, scopes)
        label = it.state.get("calib_label") or ""
        if label.startswith("parked"):
            return finish_job_stage(P, it, "parked", label)
        if label != "frontier" and label not in calib.keep_labels(P.cfg):
            return _finish_unkept_label(P, it, label)
        return it.advance("S9R", "S10", label=label)
    # a run the model relay refused at its preflight is no attempt and uses up no retry (calib.relay_preflight_refused)
    n_infra = sum(1 for r in runs if r.get("outcome") == "infra" and not r.get("preflight_refused")
                  and not r.get("obsolete_probe_review") and not r.get("obsolete_probe_job")
                  and not r.get("retry_reopened"))
    n_invalid = sum(1 for r in runs if r.get("outcome") == "invalid")
    if n_infra + n_invalid > int(rv.get("infra_retries", 2)):
        if n_invalid:
            # the reviewer kept breaking the verdict contract: no usable judgment -> drop (no operator exit unless
            # review.allow_human)
            why = f"r{rnd}: {n_infra} infra, {n_invalid} invalid verdicts"
            if rv.get("allow_human"):
                return finish_job_stage(P, it, "parked", f"review:human ({why})")
            return finish_job_stage(P, it, "dropped", f"review:invalid {why}")
        why = f"review:infra ({n_infra} infra, {n_invalid} invalid verdicts)"
        if runs[-1].get("error") == review.LAUNCHER_NO_HASH:
            why += " " + review.LAUNCHER_NO_HASH
        return finish_job_stage(P, it, "parked", why)
    wait = calib.preflight_wait(P.cfg, all_rnd[-1] if all_rnd else None)
    if wait:                            # the relay refused the last review run: wait, then launch the next attempt
        return it.finish("waiting", wait)
    full = _slots_full(P, who="review") if c.get("allow_submit") else None
    if full:
        # checked before the review task is built or anything persisted: the next step starts it from scratch
        return it.finish("waiting", f"review round {rnd} queued: {full}")
    task = review.build_task(P.cfg, it.dir, it.state, rnd)
    rec = review.prepare(P.cfg, it.dir, task, rnd, len(all_rnd) + 1, epoch=epoch)
    if calib.policy(P.cfg) == "frontier":
        cohort = _current_frontier_cohort(P, it)
        if cohort is not None:
            rec["frontier_review_cohort"] = cohort
    if rec.get("blocked"):
        return it.finish("waiting", f"review blocked: {rec['blocked']}")
    if not c.get("allow_submit"):
        rec["launch_permit"] = calib.new_permit(Path(rec["config"]).parent)
        save(rec)
        P.store.event("review_prepared", item=it.item_id, round=rnd, config=rec["config"])
        return it.finish("waiting", f"prepared review round {rnd}; submit disabled (calib.allow_submit=false)")
    cap = _cap_reached(P)
    if cap is not None:
        return it.finish("paused", f"budget:run_total_actual ({calib.actual_spend(P.ledger):.2f} >= {cap})",
                         paused_stage="S9R")
    with slot_lock(P, "review"):
        full = _slots_full(P, rec["job_name"], "review")
        if not full:
            save(rec)
            rec = calib.launch(rcfg, rec, P.ledger, save)
    if full:
        return it.finish("waiting", f"review round {rnd} queued: {full}")
    P.store.event("review_submitted" if rec.get("submitted") else "review_launch_failed", item=it.item_id,
                  round=rnd, state=rec["state"])
    if rec.get("state") == "remote_unknown":
        return it.finish("parked", f"remote_unknown: {rec['job_name']}")
    if rec.get("launch_uncertain") and rec["state"] == "reserved":
        return it.finish("waiting", "launch_grace", job=rec["job_name"])
    if rec.get("submitted"):
        return it.finish("waiting", f"submitted review round {rnd}: {rec['job_name']}")
    return it.goto("S9R", f"review launch failed: {rec.get('error', '')[:120]}")


def _park_missing_trial(P, it, rec, save, error):
    # The synced directory can be replaced after the completeness check, during classification.
    cfg = review.review_cfg(P.cfg) if save is _save_review else P.cfg
    calib.bind_started_call(cfg, rec, P.ledger)
    rec.update(state="remote_unknown", submitted=True)
    save(it, rec)
    if it.state.get("status") != "paused":
        it.finish("parked", f"remote_unknown: {rec['job_name']}")
    raise ValueError(f"incomplete remote trial set: missing {error.filename}") from error


def _ingest_review(P, it, rec, jd, *, remote, trial_dirs=None, settlement=None, final_sync=False):
    assigned = rec.get("suspected_scopes", [])
    try:
        res = review.classify(jd, rec.get("model"), P.cfg["models"].get("prices", {}),
                              allowed_verdicts=rec.get("allowed_verdicts"), allow_human=True,
                              suspected_scopes=assigned, contract=review.job_contract(rec), require_verified=remote,
                              trial_dirs=trial_dirs)
        remote_problem = review.remote_hash_problem(rec, trial_dirs) if remote else None
        if remote_problem == review.LAUNCHER_NO_HASH and not final_sync:
            raise ValueError(f"incomplete remote trial set: waiting for launcher hash: {jd}")
    except FileNotFoundError as e:
        if not remote:
            raise
        _park_missing_trial(P, it, rec, _save_review, e)
    usd, kind, usage = settlement or (res["cost_usd"], res["cost_kind"], res["usage"])
    rec.update(outcome="invalid" if (res["outcome"] == "done" and (res["verdict"] or {}).get("verdict") is None)
               else res["outcome"],
               minutes=res["minutes"], cost_usd=usd, cost_kind=kind,
               trial=res["trial"], n_trials=res["n_trials"], usage=usage, repros=res["repros"])
    # In-flight legacy jobs can verify the embedded package against their recorded package hash.
    # New jobs also verify the complete review task, which is required for a new-flow release.
    why = remote_problem or review.snapshot_problem(rec)
    if why:
        rec.update(outcome="infra", error=why)
    elif res["verdict"] is not None:
        d = it.p("review", f"r{rec['n']}")
        d.mkdir(parents=True, exist_ok=True)
        raw = res["verdict_raw"]
        write_json(d / "verdict.raw.json", raw)
        body = dict(raw if isinstance(raw, dict) else {"_raw": raw}, _normalized=res["verdict"],
                    verifier_reward=res["verifier_reward"], model=rec.get("model"),
                    review_task_sha=rec.get("review_task_sha"),
                    pkg_sha=rec.get("pkg_sha"), calib_epoch=rec.get("calib_epoch", 0), job=rec["job_name"],
                    **({"frontier_review_cohort": rec["frontier_review_cohort"]}
                       if rec.get("frontier_review_cohort") is not None else {}))
        jf = d / f"{rec['job_name']}.verdict.json"           # one immutable verdict per job
        if not jf.exists():
            write_json(jf, body)
        write_json(d / "verdict.json", body)                  # latest of the round (records for the next round)
        rec["verdict"] = res["verdict"]["verdict"]
        if rec["verdict"] not in (None, "drop") and _needs_new_review(
                rec, body, _probe_scopes(it), P.cfg["review"]["enabled"]):
            rec.update(outcome="infra", obsolete_probe_review=True)
    if remote:
        calib.bind_started_call(review.review_cfg(P.cfg), rec, P.ledger)
        rec["state"] = "launched"
    if rec.get("ledger_call"):
        P.ledger.settle(rec["ledger_call"], usd, kind=kind, usage=usage,
                        note=f"S9R review r{rec['n']} outcome={rec['outcome']} verdict={rec.get('verdict')}")
    _save_review(it, rec)
    _after_ingest(P, it, rec, "S9R")
    outcome = "infra" if why or rec.get("obsolete_probe_review") else res["outcome"]
    return dict(outcome=outcome, verdict=rec.get("verdict"), job_name=rec["job_name"])


def _append_manifest(path: Path, record: dict) -> None:
    with path.open("a+b") as f:
        prefix = b""
        if f.tell():
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                prefix = b"\n"
        f.write(prefix + json.dumps(record).encode() + b"\n")


def _live_release(P, item_id: str) -> dict | None:
    m = P.store.root / "release" / "manifest.jsonl"
    if not m.exists():
        return None
    live = None
    for line in m.read_text().splitlines():
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if o.get("item_id") == item_id:
            live = None if o.get("withdrawn") else o
    return live


def _released(P, item_id: str) -> bool:
    return _live_release(P, item_id) is not None


def withdraw(P, item_id: str, reason: str) -> bool:
    """Append a withdrawal line for a released item (the manifest is append-only; the last line per item wins)."""
    if not _released(P, item_id):
        return False
    _append_manifest(P.store.root / "release" / "manifest.jsonl",
                     dict(item_id=item_id, withdrawn=True, reason=reason, ts=time.time()))
    P.store.event("release_withdrawn", item=item_id, reason=reason)
    return True


# Official static checks whose failure is a statement / packaging-format problem a person can repair without
# touching the task's science: parking (not dropping) a reviewed task is limited to these.  Semantic checks (reward
# range, verifier wiring, network, resources, ...) and any check that could not run keep the normal retry/drop.
OFFICIAL_FORMAT_CHECKS = ("check-task-absolute-path", "check-instruction-suffix", "check-task-readme", "check-canary")


def _official_format_only(error: str) -> bool:
    name, _, msg = str(error).partition(": ")
    return name in OFFICIAL_FORMAT_CHECKS and not msg.startswith("could not run")


def _revision_retry(P, it, why: str, exhausted: str = "dropped"):
    """A review revision failed to clear a locked-threshold gate (S6B reference / S7 gate / PKG checks): retry the
    revision with the failure fed back while revision rounds remain; otherwise drop the item.  review.allow_human
    (off by default) restores the old operator park instead."""
    rv = P.cfg.get("review") or {}
    if rv.get("allow_human"):
        return finish_job_stage(P, it, "parked", f"review:human ({why})")
    n = int(it.state.get("review_revisions", 0))
    rnd = int(it.state.get("review_round") or 1)
    verdict = read_json(it.p("review", "verdict.json"), {}) or {}
    routed = verdict.get("round") == rnd and (verdict.get("_normalized") or {}).get("verdict") == "revise"
    if it.state.get("post_revision") and n < int(rv.get("max_revisions", 3)) and routed:
        it.state["revision_feedback"] = str(why)[:2000]
        it.state["repair_from"] = f"review:r{rnd}"
        return it.goto("S8", f"review revision retry: {why[:160]}")
    if exhausted == "parked":
        return finish_job_stage(P, it, "parked", f"review:official_checks ({why[:300]})")
    return finish_job_stage(P, it, "dropped", f"review:gate_failed ({why[:300]})")


def _bound_verdict(it, rec, rnd):
    v = read_json(it.p("review", f"r{rnd}", f"{rec.get('job_name')}.verdict.json"), {}) or {}
    if (v.get("job") == rec.get("job_name") and v.get("pkg_sha") == rec.get("pkg_sha")
            and v.get("calib_epoch", 0) == rec.get("calib_epoch", 0) and isinstance(v.get("_normalized"), dict)):
        return v
    return None


def _job_judgment(v, rec):
    reward = v.get("verifier_reward")
    if reward is None and v["_normalized"].get("verdict") is None:
        # Older records did not persist the verifier reward separately. Only reconsider a rejected
        # non-drop verdict if the trial that actually produced it passed its bundled verifier.
        trial = rec.get("trial") or {}
        matched = trial.get("trial") and trial["trial"] == trial.get("verdict_trial")
        reward = trial.get("reward") if matched and trial.get("reward") is not None else 0
    # For older jobs the bundled verifier already checked membership. A reward of one
    # (or its persisted human verdict) is evidence of opt-in under that job's contract.
    legacy_human = reward == 1 or v["_normalized"].get("verdict") == "human"
    return review.normalize(v, reward=reward, allow_human=legacy_human, allowed_verdicts=rec.get("allowed_verdicts"),
                            suspected_scopes=rec.get("suspected_scopes", []), contract=review.job_contract(rec),
                            repros=rec.get("repros"))


def _needs_new_review(rec, verdict, scopes, review_enabled):
    """A valid judgment whose job did not require the evidence now needed."""
    routed = verdict["_normalized"].get("verdict")
    if routed in (None, "drop"):
        return False
    assigned = rec.get("suspected_scopes", [])
    contract = review.CURRENT_CONTRACT
    if not review_enabled and routed == "pass" and (scopes or verdict.get("probe_findings")):
        contract = review.job_contract(rec)
        if contract not in ("s9r-v4", "s9r-v5", *review.JOURNAL_CONTRACTS):
            return True
    return bool(review.finding_errors(verdict, set(assigned) | set(scopes), contract, repros=rec.get("repros")))


def _route_review(P, it, rec: dict, rnd: int):
    """pass -> S10 (kept label) / stays parked (parked label); revise -> S8 review revision while rounds remain
    (review.max_revisions, default 3; after that drop); drop -> dropped.  An invalid verdict (malformed, blocking
    issue without a fix_kind, bound to another job / package / epoch) re-runs the review within the round, up to
    review.infra_retries invalid verdicts; after that the item is dropped (or parked behind review.allow_human)."""
    rv = P.cfg.get("review") or {}
    v = _bound_verdict(it, rec, rnd)
    if not v:
        return _review_invalid(P, it, rnd, rec, f"verdict of job {rec.get('job_name')} missing or bound to "
                                                 f"another job / package / epoch")
    norm = _job_judgment(v, rec)
    if norm["verdict"] not in (None, "drop") and _needs_new_review(
            rec, dict(v, _normalized=norm), _probe_scopes(it), rv.get("enabled")):
        _save_review(it, dict(rec, outcome="infra", obsolete_probe_review=True))
        return it.goto("S9R", "review contract changed; re-running")
    verdict = norm["verdict"]
    if verdict is None:
        return _review_invalid(P, it, rnd, rec, "; ".join(norm.get("problems") or ["invalid verdict"])[:400])
    if rec.get("outcome") != "done" or rec.get("verdict") != verdict:
        _save_review(it, dict(rec, outcome="done", verdict=verdict))
    # the current verdict (S10's review gate checks round, calibration epoch and package hash)
    write_json(it.p("review", "verdict.json"), dict(
        v, _normalized=norm, round=rnd, model=rec.get("model"),
        calib_epoch=int(rec.get("calib_epoch") or 0),
        pkg_sha=rec.get("pkg_sha"), job=rec.get("job_name"),
        **({"frontier_review_cohort": rec["frontier_review_cohort"]}
           if rec.get("frontier_review_cohort") is not None else {}),
    ))
    if calib.policy(P.cfg) == "frontier":
        cur_cohort = _current_frontier_cohort(P, it)
        if cur_cohort is None:
            return _return_to_calibration(P, it)
        if rec.get("frontier_review_cohort") != cur_cohort or cur_cohort["label"] != it.state.get("calib_label"):
            pkg_runs = _package_runs(it, _job_runs(P.cfg, it, "S9"))
            plan_lbl = cur_cohort["label"]
            it.state["calib_label"] = plan_lbl
            it.state["calib_counts"] = calib.wave_summary(calib.wave_counts(pkg_runs, P.cfg), P.cfg, plan_lbl)
            it.state["review_round"] = review.next_round(it.dir, it.state)
            return it.goto("S9R", f"frontier decision/cohort changed -> fresh review ({plan_lbl})")
    if (verdict == "pass" and calib.policy(P.cfg) == "ds4" and it.state.get("calib_label") in calib.DS4_LEGACY
            and _needs_ds4_rescore(P, it)):
        return _return_to_calibration(P, it)
    if calib.migrate_label(P.cfg, it.state) != it.state.get("calib_label"):
        it.save()
        P.store.event("calib_label_migrated", item=it.item_id, label=it.state.get("calib_label"))
    cur_ds4 = _ds4_current_label(P, it)
    if cur_ds4 and cur_ds4 in calib.keep_labels(P.cfg) and cur_ds4 != it.state.get("calib_label"):
        it.state["calib_label"] = cur_ds4
        it.save()
    label = it.state.get("calib_label") or ""
    kept = label in calib.keep_labels(P.cfg)
    fp = None
    if label == "frontier" and verdict == "pass":
        fp = review.frontier_problems(norm, _oracle_gate_ok(it))
        kept = not fp
    it.state["review_verdict"] = verdict
    P.store.event("review_verdict", item=it.item_id, round=rnd, verdict=verdict, raw=norm.get("raw_verdict"),
                  blocking=norm.get("blocking"), minor=norm.get("minor"), label=label,
                  problems=(norm.get("problems") or [])[:6])
    if verdict == "pass":
        if kept:
            return it.advance("S9R", "S10", review="pass", round=rnd)
        if fp:
            withdraw(P, it.item_id, f"review r{rnd}: frontier not confirmed")
            P.store.event("frontier_unconfirmed", item=it.item_id, round=rnd, why=fp[:8])
            return finish_job_stage(P, it, "parked", f"frontier:unconfirmed (review r{rnd}: pass; {'; '.join(fp)[:300]})")
        if rec.get("pkg_sha") == calib.pkg_sha(it.p("pkg")) and not label.startswith("parked"):
            # The verdict passes the package that is still current: a narrowed calib.keep_labels (or an older
            # label rule) must not drop an item the reviewer approved.  Park it for the operator instead.
            return finish_job_stage(P, it, "parked", f"{label} (review r{rnd}: pass, kept label set changed)")
        if not rv.get("enabled") and not label.startswith("parked"):
            return _finish_unkept_label(P, it, label)
        return finish_job_stage(P, it, "parked", f"{label} (review r{rnd}: pass)")
    withdraw(P, it.item_id, f"review r{rnd}: {verdict}")
    if verdict == "human":                  # only reachable behind review.allow_human (explicit opt-in)
        return finish_job_stage(P, it, "parked", f"review:human r{rnd} ({','.join(norm.get('blocking') or [])})")
    if verdict == "revise" and int(it.state.get("review_revisions", 0)) >= int(rv.get("max_revisions", 3)):
        return finish_job_stage(P, it, "dropped", f"review:drop r{rnd} (revision limit {rv.get('max_revisions', 3)}: "
                                    f"{','.join(norm.get('blocking') or [])})")
    if verdict == "revise":
        it.state["repair_from"] = f"review:r{rnd}"
        return it.goto("S8", f"review r{rnd}: revise ({','.join(norm.get('blocking') or [])})")
    return finish_job_stage(P, it, "dropped", f"review:drop r{rnd} ({','.join(norm.get('blocking') or [])})")


def _review_invalid(P, it, rnd: int, rec: dict, why: str) -> dict:
    """An invalid verdict is not a judgment about the task: re-run the review within the round.  After
    review.infra_retries invalid verdicts the item is dropped (review.allow_human parks it for an operator)."""
    rv = P.cfg.get("review") or {}
    if rec.get("outcome") == "done":
        # mark the run itself invalid, so S9R does not route the same verdict again (and the retry budget counts)
        rec = dict(rec, outcome="invalid", invalid_why=why[:300])
        _save_review(it, rec)
    n_bad = sum(1 for r in read_json(it.p("review", "runs.json"), [])
                if r.get("n") == rnd and r.get("outcome") == "invalid" and r.get("job_name") != rec.get("job_name"))
    if n_bad + 1 > int(rv.get("infra_retries", 2)):
        if rv.get("allow_human"):
            return finish_job_stage(P, it, "parked", f"review:human (r{rnd}: {n_bad + 1} invalid verdicts; last: {why[:200]})")
        return finish_job_stage(P, it, "dropped", f"review:invalid r{rnd} ({n_bad + 1} invalid verdicts; last: {why[:200]})")
    P.store.event("review_verdict_invalid", item=it.item_id, round=rnd, job=rec.get("job_name"), why=why[:400])
    return it.goto("S9R", f"review r{rnd} verdict invalid ({why[:160]}); re-running")


def _move_records(src: Path, dst: Path) -> None:
    """Move the calibration record files of src into dst; never overwrite (a clash keeps both, suffixed)."""
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name != ".lock":
            t = dst / p.name
            k = 1
            while t.exists():
                t = dst / f"{p.name}.{k}"
                k += 1
            shutil.move(str(p), str(t))


def _archive_calibration(it) -> int:
    """Close the current calibration epoch: its records move to calib/epoch-<k>/ (job dirs stay where they are);
    the next S9 starts from GLM with job names suffixed -e<k+1>."""
    e = int(it.state.get("calib_epoch", 0))
    d = it.p("calib", f"epoch-{e}")
    d.mkdir(parents=True, exist_ok=True)
    _move_records(it.p("calib"), d)
    it.state.setdefault("calib_history", []).append(dict(
        epoch=e, label=it.state.get("calib_label"), review_verdict=it.state.get("review_verdict"),
        review_round=it.state.get("review_round"), archived=str(d), ts=time.time()))
    it.state["calib_epoch"] = e + 1
    it.state.pop("calib_label", None)
    return e + 1


def _s8_review(P, it):
    """S8 for a review verdict "revise": one local edit of the statement / format notes (via the generator) /
    test and scoring scripts.  Thresholds and the reference are locked (review.revision_review; S6B keeps
    thresholds.json; the regenerated data must hash the same as before apart from README* notes).  A revision that
    changes only the grader (tests/test_outputs.py, tests/measure.py) is scoring-only: the calibration is kept and
    re-scored with the new grader at S9 (review.rescore_pending) instead of being archived; anything else archives
    it and goes back to S6A_run (re-measure) -> S6B (locked) -> S6C -> S7 -> PKG -> S9 (from GLM) -> S9R.
    Crash-safe: an accepted patch is saved before it is applied, and a pending revision is completed (idempotently)
    on resume without another model call."""
    with item_lock(it):
        it.load()
        if it.state.get("stage") != "S8" or it.state.get("status") != "active":
            return None
        return _s8_review_locked_(P, it)


def _request_revision_patch(P, it, user, *, record_cost=None, on_reserved=None, cached_prefix=None):
    options = dict(retry_thinking=False, require_price=True, on_reserved=on_reserved) if record_cost else {}
    if cached_prefix:
        options["cached_prefix"] = cached_prefix
    r = P.client("repair").chat(SYSTEM, user, stage="S8", item=it.item_id,
                                max_tokens=P.cfg["gen"].get("s6a_max_tokens"), **options)
    if record_cost:
        record_cost(r.usd)
    save_raw(it, "S8", r)
    if it.state.get("prereview_pending") and r.stop_reason in ("max_tokens", "refusal"):
        return {}
    return parse_files(r.text, truncated=r.stop_reason == "max_tokens")


def _s8_review_locked_(P, it):
    rv = P.cfg.get("review") or {}
    if it.state.get("review_revision_pending"):
        return _finish_revision(P, it, it.state["review_revision_pending"])
    n = int(it.state.get("review_revisions", 0))
    if n >= int(rv.get("max_revisions", 3)):
        if rv.get("allow_human"):
            return it.finish("parked", f"review:human (revision limit {n})")
        return it.finish("dropped", f"review:drop (revision limit {n}: {rv.get('max_revisions', 3)})")
    rnd = int(it.state.get("review_round") or 1)
    verdict = read_json(it.p("review", "verdict.json"), {}) or {}        # the routed verdict (bound in S9R)
    norm = verdict.get("_normalized") or {}
    # the package hash may differ from the reviewed one after a failed gate forced a rebuild (S6B/S7/PKG checks);
    # the round and the routed revise verdict still bind the revision, and PKG checks the data hash
    if verdict.get("round") != rnd or norm.get("verdict") != "revise":
        return it.finish("parked", f"review:error (no routed revise verdict for r{rnd} and the current package)")
    issues = [i for i in norm["issues"] if i["severity"] == "blocking"] + \
             [i for i in norm["issues"] if i["severity"] == "minor"]
    feedback = it.state.get("revision_feedback")
    if feedback:
        issues = [dict(id="IF", category="c", severity="blocking", fix_kind="local", title="the last revision failed",
                       evidence=[feedback], fix="fix the failure it caused (see the S6B/S7/PKG records)")] + issues
    spec = read_json(it.p("_spec", "spec.json"))
    task = it.p("task")
    th = read_json(it.p("thresholds.json"))["thresholds"]
    thresholds = json.dumps({k: {"direction": v["direction"], "threshold": v["threshold"]} for k, v in th.items()})
    files = review.files_for_revision(it.dir)
    options = {}
    if n and P.cfg["gen"].get("prompt_cache", False):
        options["cached_prefix"] = f"Fixed thresholds: {thresholds}\nCurrent files:\n{files}\n"
        thresholds = files = "(shown above)"
    user = S8_REVIEW.format(issues=json.dumps(issues, indent=1, ensure_ascii=False)[:30000],
                            thresholds=thresholds, files=files, allowed=", ".join(review.REVISION_PATHS)
                                                                     + ", baselines/exploit_*.py, "
                                                                     + review.GATING_PATH,
                            gating=json.dumps(bool(spec.get("resource_metric_gating"))))
    user += quote_block(spec.get("generator_assumptions", []))     # a revision may rewrite instruction.md too
    patch = _request_revision_patch(P, it, user, **options)
    chk = review.revision_review(task, patch, spec["depgraph"], th)
    d = it.p("repair", f"review-{n + 1}")
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "patch.json", patch)                  # never written as files before the paths are checked
    write_json(d / "review.json", dict(chk, review_round=rnd, issues=[i.get("id") for i in issues],
                                       gate_feedback=feedback))
    if not chk["ok"] or not patch:
        # a rejected patch spends its revision round: retry while rounds remain, else drop (allow_human parks)
        it.state["review_revisions"] = n + 1
        it.state["revision_feedback"] = "the last revision patch was rejected: " + \
            "; ".join(chk["reasons"] or ["empty patch"])[:400]
        it.state["repair_from"] = f"review:r{rnd}"
        it.save()
        if n + 1 >= int(rv.get("max_revisions", 3)):
            if rv.get("allow_human"):
                return it.finish("parked", "review:human (revision rejected: " +
                                 "; ".join(chk["reasons"] or ["empty patch"])[:300] + ")")
            return it.finish("dropped", "review:drop (revision rejected: " +
                             "; ".join(chk["reasons"] or ["empty patch"])[:300] + ")")
        return it.goto("S8", f"review r{rnd}: revision rejected, retrying")
    for rel, body in patch.items():                      # paths are in review.REVISION_PATHS here
        (d / "patch" / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / "patch" / rel).write_text(body)
        if (task / rel).exists():
            (d / "before" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(task / rel, d / "before" / rel)
    shutil.copy2(it.p("thresholds.json"), d / "thresholds.locked.json")
    # the reviewed package's data / hidden inputs / truth: the revised package must carry the same (PKG checks)
    # a retry after a failed revision (thresholds still locked) keeps the hash recorded before the first attempt:
    # pkg/ may already hold the rejected attempt's data, which must never become the new baseline
    data = (it.state.get("revision_data_hash") if it.state.get("thresholds_locked") else None) or \
        review.pkg_data_hash(it.p("pkg"))
    rescore = bool(rv.get("rescore_scoring_only", True)) and review.scoring_only(patch)
    if it.state.get("thresholds_locked"):
        lock = it.state.get("locked_tree_sha")
    else:
        lock = _baseline_locked_tree_sha(it, calib.pkg_sha(it.p("pkg")))
    pend = dict(n=n + 1, dir=str(d), round=rnd, epoch=int(it.state.get("calib_epoch", 0)) + 1, data_hash=data,
                locked_tree_sha=lock,
                archive=not rescore, files=sorted(patch))
    it.state.pop("revision_feedback", None)
    it.state["review_revision_pending"] = pend
    it.save()
    return _finish_revision(P, it, pend)


def _finish_revision(P, it, pend: dict):
    report_id = legacy_report_id(it)
    d = Path(pend["dir"])
    patch = read_json(d / "patch.json", {}) or {}
    gating = patch.pop(review.GATING_PATH, None)
    if gating is not None:                              # spec flag, never a task file (idempotent)
        spec = read_json(it.p("_spec", "spec.json"))
        spec["resource_metric_gating"] = gating.strip().lower() == "true"
        write_json(it.p("_spec", "spec.json"), spec)
    repair.apply(it.p("task"), patch)                   # idempotent (whole-file writes)
    if pend.get("archive", True):
        if int(it.state.get("calib_epoch", 0)) < pend["epoch"]:
            _archive_calibration(it)
        else:                                           # crashed after the epoch moved: finish moving the files
            _move_records(it.p("calib"), it.p("calib", f"epoch-{pend['epoch'] - 1}"))
    elif not it.state.get("rescore_pending"):
        # scoring-only revision: the statement, data, thresholds and reference are untouched, so the calibration
        # stands until S9 re-scores the saved deliverables with the new grader (review.rescore_item)
        it.state["rescore_pending"] = dict(reason="scoring-only revision", source_sha=calib.pkg_sha(it.p("pkg")),
                                           source_epoch=it.state.get("calib_epoch", 0), round=pend["round"], n=pend["n"],
                                           files=pend.get("files") or sorted(patch), ts=time.time())
    it.state["thresholds_locked"] = True
    it.state["review_revisions"] = pend["n"]
    it.state["revision_data_hash"] = pend.get("data_hash")
    it.state["locked_tree_sha"] = pend.get("locked_tree_sha")
    it.state["post_revision"] = True
    it.state.pop("repair_from", None)
    it.state.pop("review_revision_pending", None)
    P.store.event("review_revision_applied", item=it.item_id, round=pend["round"], files=sorted(patch),
                  calib_epoch=it.state.get("calib_epoch", 0), scoring_only=not pend.get("archive", True))
    if report_id:
        return _regate(P, it, "probe_policy_migration", False, report_id)
    it.goto("S6A_run", f"review revision {pend['n']} (r{pend['round']})")      # one atomic save


# ------------------------------------------------------------------ hardening loop (difficulty.py)
def _difficulty_summary(it) -> dict | None:
    d = read_json(it.p("_spec", difficulty.DESIGN_FILE), None)
    prov = read_json(it.p("_spec", "provenance.json"), {}) or {}
    if not isinstance(d, dict) and not it.state.get("harden_round"):
        return None
    return dict(profile=prov.get("difficulty_profile"),
                weakness_ids=[lv.get("weakness_id") for lv in (d or {}).get("levers") or [] if isinstance(lv, dict)],
                harden_round=int(it.state.get("harden_round", 0)), harden_kind=it.state.get("harden_kind"),
                harden_reverted=it.state.get("harden_reverted"),
                variant_round=int(it.state.get("variant_round", 0) or 0),
                variant_exhausted=bool(it.state.get("variant_exhausted")))


def _first_student_pass(runs: list[dict], cfg: dict, who: str | None = None) -> dict | None:
    real = difficulty.decisive(runs, cfg) or []
    if who is not None:
        return next((r for r in real if r["who"] == who and r["outcome"] == "pass"), None)
    if calib.policy(cfg) == "frontier":
        return (next((r for r in real if r["who"] == "neon" and r["outcome"] == "pass"), None)
                or next((r for r in real if r["who"] == "teacher" and r["outcome"] == "pass"), None))
    return next((r for r in real if r["who"] == "glm" and r["outcome"] == "pass"), None)


def _last_student_pass(runs: list[dict], cfg: dict, who: str | None = None) -> dict | None:
    """The last decisive student pass (an S9b variant round: the run that made the version easy)."""
    real = difficulty.decisive(runs, cfg) or []
    if who is not None:
        return next((r for r in reversed(real) if r["who"] == who and r["outcome"] == "pass"), None)
    if calib.policy(cfg) == "frontier":
        return (next((r for r in reversed(real) if r["who"] == "neon" and r["outcome"] == "pass"), None)
                or next((r for r in reversed(real) if r["who"] == "teacher" and r["outcome"] == "pass"), None))
    return next((r for r in reversed(real) if r["who"] == "glm" and r["outcome"] == "pass"), None)


def _s5g_base(it, k: int) -> dict:
    """S5G spend and job count before hardening round k (the round's own allowance starts from here)."""
    charges = dict(read_json(it.p("S5G", "spent.json"), {}) or {})
    rec = read_json(it.p("S5G", "run.json"), None) or {}
    if rec.get("job_name") and rec["job_name"] not in charges and rec.get("launch_attempted"):
        b = rec.get("budget") or {}
        usd = rec.get("cost_usd")
        charges[rec["job_name"]] = dict(usd=float(usd) if usd is not None else float(b.get("max_usd") or 0.0),
                                        sec=60.0 * float(rec["minutes"]) if rec.get("minutes") is not None else 0.0)
    from .stages_a import _jobs_used
    return dict(round=k, usd=sum(c["usd"] for c in charges.values()), sec=sum(c["sec"] for c in charges.values()),
                jobs=_jobs_used(it, "S5G"))


def start_hardening(P, it, operator: str | None = None, kind: str = "harden", trigger_who: str | None = None):
    """Send the current version back to S5G for a hardening round (kind="harden": the student solved it on its
    first attempt; kind="variant": S9b, the student passed both decisive runs and the item was labelled easy).
    Crash-safe and idempotent: the round number, the kind, the trigger and the epoch are persisted
    (state.harden_pending) before anything moves; an item with a pending round is scheduled whatever its stage /
    status (pipeline.runnable) and finishes the same round without another model call.  Steps: feedback the author
    may see (harden/round-k/feedback.json: the student's own summary, minutes, per-metric aggregate margins),
    snapshot of the version (harden/round-k/prev), round record, release withdrawal, archive of this calibration
    epoch (never pooled with the next version), reset of the per-version build state, -> S5G (a new authoring job
    with the previous version and the feedback; its own allowance)."""
    st = it.state
    pend = st.get("harden_pending")
    if not pend:
        runs = read_json(it.p("calib", "runs.json"), []) or []
        trig_runs = calib.current_runs(_package_runs(it, runs), P.cfg) if calib.is_wave_policy(P.cfg) else runs
        # a variant round feeds the author the decisive run that solved it; a hardening round its first attempt
        trig = (_last_student_pass(trig_runs, P.cfg, who=trigger_who) if kind == difficulty.KIND_VARIANT
                else _first_student_pass(trig_runs, P.cfg, who=trigger_who))
        if trig is None:
            raise ValueError("hardening needs a passing student run in the current calibration")
        k = int(st.get("harden_round", 0)) + 1
        th = (read_json(it.p("thresholds.json"), {}) or {}).get("thresholds") or {}
        rd = it.p("harden", f"round-{k}")
        rd.mkdir(parents=True, exist_ok=True)
        write_json(rd / "feedback.json", difficulty.feedback(trig, th))
        pend = dict(round=k, kind=kind, policy=calib.policy(P.cfg), manual=bool(operator),
                    trigger=trig["job_name"], epoch=int(st.get("calib_epoch", 0)),
                    operator=operator, from_stage=st.get("stage"), from_status=st.get("status"),
                    base=_s5g_base(it, k), ts=time.time())
        st["harden_pending"] = pend
        it.save()
    kind = str(pend.get("kind") or "harden")
    k = int(pend["round"])
    rd = it.p("harden", f"round-{k}")
    difficulty.snapshot_version(it, rd / "prev")
    rec = read_json(rd / "record.json", {}) or {}
    if "prev_task_sha" not in rec:                     # written once, before the epoch is archived
        runs = read_json(it.p("calib", "runs.json"), []) or []
        difficulty.write_round(
            it, k, round=k, kind=kind, trigger=pend["trigger"], operator=pend.get("operator"),
            prev_review_round=int(st.get("review_round") or 0),    # reviews above this round belong to the new build
            prev_task_sha=difficulty.task_sha(it.p("task")), prev_science_sha=difficulty.science_sha(it.p("task")),
            prev_pkg_sha=calib.pkg_sha(it.p("pkg")) if it.p("pkg").exists() else None,
            prev_gates_attempt=passed_gate_attempt(st),
            prev_label=st.get("calib_label"), archived_epoch=pend["epoch"],
            prev_runs=[{x: r.get(x) for x in ("job_name", "who", "outcome", "minutes", "cost_usd")} for r in runs],
            started=time.time())
    withdraw(P, it.item_id, f"hardening round {k}")     # no-op unless released
    if int(st.get("calib_epoch", 0)) == int(pend["epoch"]):
        _archive_calibration(it)                         # only while the epoch is still current (idempotent)
    for p in it.p("calib").glob("prepare*.json") if it.p("calib").exists() else []:
        p.unlink()                                       # the prepared sandbox copy is of the old package
    for d in ("gates", "runs"):                         # the previous version's copies are in round-k/prev
        if it.p(d).exists():
            shutil.rmtree(it.p(d))
    for f in difficulty.STALE_FILES:
        if it.p(f).is_file():
            it.p(f).unlink()
    for key in ("thresholds_locked", "repair_rounds", "back_to_spec", "ref_rewrite", "avoid_mid_drop", "regen_6a",
                "s6a_feedback", "repair_from", "calib_label", "calib_counts", "rescore_pending", "post_revision",
                "post_regate", "difficulty_reauthored", "harden_built", "harden_pending",
                "image_retry_used", "dockerfile_lint_repaired", "dockerfile_build_repaired"):
        st.pop(key, None)
    st.setdefault("attempts", {}).pop("S7", None)
    st["gates_attempt"] = None
    st["regen_6c"] = True
    st["harden_round"] = k
    st["harden_kind"] = kind
    st["harden_active"] = True
    st["harden_base"] = pend["base"]
    st["S5G_rerun"] = True
    if kind == difficulty.KIND_VARIANT:
        st["variant_round"] = int(st.get("variant_round", 0) or 0) + 1   # its own counter (state.harden_round is
        # the shared attempt index that names harden/round-k); budget tagging and the depth check use this one
    st.setdefault("history", []).append(dict(stage=st.get("stage"), result=kind, to="S5G", round=k,
                                             trigger=pend["trigger"], ts=time.time()))
    st.update(stage="S5G", status="active")
    st.pop("reason", None)
    it.save()
    P.store.event("harden_start", item=it.item_id, round=k, rkind=kind, trigger=pend["trigger"],
                  operator=pend.get("operator"))
    return None


HARDEN_REVERT_STAGES = {"S5", "S5G", "S6I", "S6A", "S6A_run", "S6B", "S6M", "S6C", "S7", "S8", "PKG"}


def _review_of_version(it) -> list[dict]:
    """Review runs of the version a round is building (a round that reached PKG and failed): those of a review round
    above the one the replaced version had (the round record's prev_review_round).  The replaced version's own
    reviews, and any earlier version's, never block its revert.  Legacy round records (no prev_review_round) fall
    back to the package hash."""
    k = int(it.state.get("harden_round", 0) or 0)
    rec = (read_json(it.p("harden", f"round-{k}", "record.json"), {}) or {}) if k else {}
    prev = rec.get("prev_review_round")
    if prev is None:
        return review.runs_of_version(it.dir, it.state)
    runs = read_json(it.p("review", "runs.json"), []) or []
    return [r for r in runs if int(r.get("n") or 0) > int(prev)]


def _frontier_pending_harden_valid(cfg: dict, it) -> bool:
    """True iff `it.state['harden_pending']` belongs to the frontier policy (either automatic frontier_harden_easy
    or an already-started manual `harden_cmd` transaction under frontier, so a withdrawn release is never stranded)."""
    if calib.policy(cfg) != "frontier":
        return False
    pend = it.state.get("harden_pending")
    if not isinstance(pend, dict) or pend.get("policy") != "frontier":
        return False
    if (pend.get("kind") or difficulty.KIND_HARDEN) != difficulty.KIND_HARDEN:
        return False
    return difficulty.frontier_harden_enabled(cfg, it) or bool(pend.get("manual"))


def harden_needs_step(it, cfg=None) -> bool:
    """An unfinished hardening / S9b variant transaction (start or revert) that must be completed whatever the
    item's status.  Same eligibility as harden_revert (a version that never reached S9: no review runs of it).
    Wave policies without matching frontier hardening clear leftover sequential pending starts in S9."""
    st = it.state
    if _remote_parked(it):
        return False
    if cfg is not None and calib.is_wave_policy(cfg) and st.get("harden_pending"):
        if not _frontier_pending_harden_valid(cfg, it):
            return bool(st.get("harden_running") or st.get("harden_started"))
    if st.get("harden_pending") or st.get("harden_revert_pending"):
        return True
    if st.get("stage") == "S6I" and st.get("reason") == "parked:infra":
        return False
    return bool(st.get("harden_active") and st.get("status") in ("dropped", "parked") and
                st.get("stage") in HARDEN_REVERT_STAGES and not _review_of_version(it))


def harden_step(P, it) -> None:
    """Complete a pending hardening start or revert (pipeline.step calls this before the stage handler)."""
    with item_lock(it):
        it.load()
        if it.state.get("harden_pending"):
            start_hardening(P, it)
        elif harden_needs_step(it, P.cfg):
            harden_revert(P, it, locked=True)


def harden_revert(P, it, locked: bool = False) -> bool:
    """A hardened version that could not be built (dropped / parked before S9, never reviewed): put the previous
    version back (files from harden/round-k/prev, calibration records from its archived epoch), stop hardening
    this item and continue its calibration under the original rule.  The failed version's files go to
    harden/round-k/failed/; its own calibration records (if any) stay archived.  A replayable transaction:
    state.harden_revert_pending fixes the round and both epochs before anything moves, every step is idempotent."""
    if not locked:
        with item_lock(it):
            it.load()
            return harden_revert(P, it, locked=True)
    st = it.state
    pend = st.get("harden_revert_pending")
    if not pend:
        if not st.get("harden_active") or st.get("status") not in ("dropped", "parked") or \
                st.get("stage") not in HARDEN_REVERT_STAGES:
            return False
        k = int(st.get("harden_round", 0))
        rd = it.p("harden", f"round-{k}")
        rec = read_json(rd / "record.json", {}) or {}
        if not (rd / "prev" / "DONE").exists() or rec.get("archived_epoch") is None or _review_of_version(it):
            return False
        pend = dict(round=k, kind=difficulty.round_kind(it), why=f"{st.get('stage')}:{st.get('reason')}",
                    prev_epoch=int(rec["archived_epoch"]), failed_epoch=int(st.get("calib_epoch", 0)), ts=time.time(),
                    infra=difficulty.revert_infra(it, st.get("stage"), st.get("reason")))
        st["harden_revert_pending"] = pend
        it.save()
    kind = str(pend.get("kind") or "harden")
    k = int(pend["round"])
    rd = it.p("harden", f"round-{k}")
    difficulty.restore_version(it, rd / "prev", rd / "failed")
    record = read_json(rd / "record.json", {})
    if "prev_gates_attempt" in record:
        st["gates_attempt"] = record["prev_gates_attempt"]
    else:
        st.pop("gates_attempt", None)  # An older snapshot uses its passing history entry.
    from . import taskimage
    restored = read_json(it.p("S6I_image.json"), {})
    restored_spec = read_json(it.p("_spec", "spec.json"), {})
    for key in taskimage.STATE_FIELDS:
        st.pop(key, None)
    if restored_spec.get("image_kind"):
        st["image_kind"] = restored_spec["image_kind"]
    if restored.get("ok"):
        st.update({key: restored[key] for key in taskimage.STATE_FIELDS if key in restored})
    if not pend.get("failed_archived"):
        if int(st.get("calib_epoch", 0)) == pend["failed_epoch"]:
            _archive_calibration(it)                    # the failed version's own records (normally none)
        pend["failed_archived"] = True
        it.save()
    _move_records(it.p("calib", f"epoch-{pend['prev_epoch']}"), it.p("calib"))
    # Under wave policies (frontier / ds4), _package_runs binds runs to the active calib_epoch (kept monotonic so
    # archive directories never collide); re-bind restored runs from prev_epoch without mutating sequential records.
    if calib.is_wave_policy(P.cfg):
        restored_runs = read_json(it.p("calib", "runs.json"), None)
        if isinstance(restored_runs, list):
            cur_epoch = int(st.get("calib_epoch", 0))
            changed = False
            for r in restored_runs:
                if not isinstance(r, dict):
                    continue
                if r.get("epoch") == pend["prev_epoch"]:
                    r["epoch"] = cur_epoch
                    changed = True
                if r.get("rescored_epoch") == pend["prev_epoch"]:
                    r["rescored_epoch"] = cur_epoch
                    changed = True
            if changed:
                write_json(it.p("calib", "runs.json"), restored_runs, pool_index=it.pool_index)
    for p in it.p("calib").glob("prepare*.json"):
        p.unlink()                                       # a prepared sandbox copy may be of the hardened version
    for key in ("harden_active", "calib_label", "thresholds_locked", "repair_from", "rescore_pending", "harden_base",
                "harden_built", "regen_6c", "harden_revert_pending", "harden_kind"):
        st.pop(key, None)
    infra = pend.get("infra")
    if not infra:
        # a real round failed: no more rounds of this kind, the original rule decides (S9b: label easy, exhausted)
        st["variant_exhausted" if kind == difficulty.KIND_VARIANT else "harden_exhausted"] = True
    # an infra revert does not use up the depth; the attempts cap bounds the retries (rounds_left_kind)
    if not any(r.get("round") == k for r in st.get("harden_reverted") or []):
        st.setdefault("harden_reverted", []).append(dict(round=k, kind=kind, why=pend["why"], infra=infra,
                                                         ts=time.time()))
    st.setdefault("history", []).append(dict(stage=st.get("stage"), result="harden_revert", to="S9", round=k,
                                             reason=pend["why"], infra=infra, kind=kind, ts=time.time()))
    st.update(stage="S9", status="active")
    st.pop("reason", None)
    it.save()
    difficulty.write_round(it, k, reverted=dict(why=pend["why"], infra=infra, ts=time.time()))
    P.store.event("harden_reverted", item=it.item_id, round=k, rkind=kind, why=pend["why"], infra=infra,
                  rounds_used=difficulty.rounds_used_kind(it, kind),
                  attempts=difficulty.attempts_used(it, kind))
    return True


def harden_authored(P, it) -> None:
    """S5G finished a hardening round: record the new version's cost in the round record."""
    k = int(it.state.get("harden_round", 0))
    if not k or not it.state.get("harden_active"):
        return
    r = read_json(it.p("S5G_result.json"), {}) or {}
    rec = read_json(it.p("harden", f"round-{k}", "record.json"), {}) or {}
    jobs = list(rec.get("author_jobs") or [])
    if r.get("job") not in [j.get("job") for j in jobs]:
        jobs.append(dict(job=r.get("job"), cost_usd=r.get("cost_usd"), minutes=r.get("minutes")))
    it.state["harden_built"] = True
    difficulty.write_round(it, k, author_jobs=jobs, author_cost_usd=round(sum(float(j.get("cost_usd") or 0)
                                                                              for j in jobs), 4),
                           new_task_sha=difficulty.task_sha(it.p("task")), authored=time.time())
    P.store.event("harden_authored", item=it.item_id, round=k, rkind=difficulty.round_kind(it),
                  job=r.get("job"),
                  cost_usd=r.get("cost_usd"))


def harden_reclassify(P, it, apply: bool = False) -> dict:
    """`tbsgen harden-reclassify`: re-judge the item's earlier reverts that were counted as real rounds with the
    current difficulty.revert_infra rule (its round's failed/S5G_result.json + the recorded stage:reason).  A revert
    that is infrastructure under the current rule gets its infra reason (state.harden_reverted, the round record),
    and a kind's exhausted flag is cleared when no real revert of that kind remains.  Nothing else changes: no
    round starts here (use `tbsgen harden` / `tbsgen variant`).  Dry run unless apply."""
    with it.operator_lock():
        st = it.state
        changed = []
        for r in st.get("harden_reverted") or []:
            if r.get("infra"):
                continue
            stage, _, why = str(r.get("why") or "").partition(":")
            res = read_json(it.p("harden", f"round-{r['round']}", "failed", "S5G_result.json"), {}) or {}
            infra = difficulty.revert_infra_result(res, stage, why)
            if infra:
                changed.append(dict(round=r["round"], kind=r.get("kind") or difficulty.KIND_HARDEN, why=r.get("why"),
                                    infra=infra))
        out = dict(item=it.item_id, reclassified=changed, cleared=[])
        if not changed:
            return out
        by_round = {c["round"]: c for c in changed}
        reverted = [dict(r, infra=by_round[r["round"]]["infra"], reclassified=time.time()) if r["round"] in by_round
                    else r for r in st.get("harden_reverted") or []]
        for kind, flag in ((difficulty.KIND_HARDEN, "harden_exhausted"), (difficulty.KIND_VARIANT, "variant_exhausted")):
            real = [r for r in reverted if (r.get("kind") or difficulty.KIND_HARDEN) == kind and not r.get("infra")]
            if st.get(flag) and not real and any(c["kind"] == kind for c in changed):
                out["cleared"].append(flag)
        if not apply:
            return dict(out, dry_run=True)
        st["harden_reverted"] = reverted
        for flag in out["cleared"]:
            st.pop(flag, None)
        it.save()
        for c in changed:
            rec = read_json(it.p("harden", f"round-{c['round']}", "record.json"), {}) or {}
            difficulty.write_round(it, c["round"], reverted=dict(rec.get("reverted") or {}, infra=c["infra"],
                                                                 reclassified=time.time()))
        P.store.event("harden_reclassified", item=it.item_id, rounds=[c["round"] for c in changed],
                      cleared=out["cleared"])
    return out


def harden_cancel(P, it, reason: str, apply: bool = False) -> dict:
    """`tbsgen harden-cancel`: withdraw a hardening / S9b round whose new version has not been authored yet (the
    item waits at S5G and no authoring job of the round is reserved, running or unresolved): the previous version
    and its calibration records come back (the harden_revert transaction, recorded as a real round so the loop does
    not start it again) and S9 continues under calib.next_action.  A round whose authoring job runs or finished is
    left alone.  Dry run unless apply."""
    with it.operator_lock():
        st = it.state
        k = int(st.get("harden_round", 0) or 0)
        out = dict(item=it.item_id, round=k, kind=difficulty.round_kind(it))
        why, rec = None, {}
        if st.get("harden_pending") or st.get("harden_revert_pending"):
            why = "an unfinished hardening start / revert (let the pipeline finish it)"
        elif not st.get("harden_active") or not k:
            why = "no hardening round in progress"
        elif st.get("stage") != "S5G" or st.get("status") not in ("active", "waiting", "paused"):
            why = f"the round is past authoring ({st.get('stage')}/{st.get('status')})"
        elif st.get("harden_built"):
            why = "the round's new version was already authored"
        else:
            rd = it.p("harden", f"round-{k}")
            rec = read_json(rd / "record.json", {}) or {}
            run = read_json(it.p("S5G", "run.json"), {}) or {}
            if not (rd / "prev" / "DONE").exists() or rec.get("archived_epoch") is None:
                why = "no complete snapshot of the previous version"
            elif rec.get("author_jobs"):
                why = "an authoring job of this round already finished"
            elif run.get("harden_round") == k and run.get("state") in ("reserved", "launched", "remote_unknown"):
                why = f"the round's authoring job is {run.get('state')} ({run.get('job_name')})"
        if why:
            return dict(out, skipped=why)
        if not apply:
            return dict(out, dry_run=True)
        st["harden_revert_pending"] = dict(round=k, kind=difficulty.round_kind(it), why=f"operator_cancel:{reason}",
                                           prev_epoch=int(rec["archived_epoch"]),
                                           failed_epoch=int(st.get("calib_epoch", 0)), ts=time.time(), infra=None,
                                           cancelled=True)
        st.pop("S5G_rerun", None)
        it.save()
        harden_revert(P, it, locked=True)
        P.store.event("harden_cancelled", item=it.item_id, round=k, rkind=out["kind"], reason=reason)
    return dict(out, cancelled=True, stage=it.state.get("stage"), status=it.state.get("status"))


def harden_cmd(P, it, reason: str) -> dict:
    """`tbsgen harden --item ID`: start a hardening round for an item whose current calibration has a passing
    student run (e.g. one already labelled easy before the loop existed).  The calibration epoch is archived."""
    with it.operator_lock():
        st = it.state
        if st.get("harden_pending"):                 # an interrupted start: finish the same round
            start_hardening(P, it)
            return dict(item=it.item_id, stage=it.state["stage"], round=it.state.get("harden_round"), resumed=True)
        if st.get("stage") not in ("S9", "S9R", "S10") or st.get("status") not in ("active", "done", "waiting",
                                                                                     "parked"):
            raise ValueError(f"harden: item at {st.get('stage')}/{st.get('status')}")
        if not difficulty.harden_enabled(P.cfg, it):
            raise ValueError("harden: not a code-grounded item, or difficulty.harden is off / excludes it")
        if not difficulty.rounds_left(P.cfg, it):
            raise ValueError("harden: no hardening rounds left")
        runs = read_json(it.p("calib", "runs.json"), []) or []
        if any(r.get("outcome") is None for r in runs):
            raise ValueError("harden: a calibration run is still pending")
        rev_runs = read_json(it.p("review", "runs.json"), []) or []
        if any(r.get("outcome") is None for r in rev_runs):
            raise ValueError("harden: a review run is still pending")
        if st.get("rescore_pending") or st.get("thresholds_locked") or st.get("review_revision_pending"):
            raise ValueError("harden: finish the pending re-score / revision / regate first")
        # a reviewed item is fine: start_hardening records prev_review_round, the new version gets a fresh review
        # round at its label (review.next_round) and a failed build reverts to the reviewed version (as S9b does)
        trig_runs = calib.current_runs(_package_runs(it, runs), P.cfg) if calib.is_wave_policy(P.cfg) else runs
        if _first_student_pass(trig_runs, P.cfg) is None:
            raise ValueError("harden: no passing student run in the current calibration")
        start_hardening(P, it, operator=reason)
    return dict(item=it.item_id, stage=it.state["stage"], round=it.state.get("harden_round"))


def variant_cmd(P, it, reason: str) -> dict:
    """`tbsgen variant --item ID`: start an S9b variant round on an item the calibration labelled easy (the student
    passed every decisive run), e.g. a version finished `label:easy` before S9b existed.  Idempotent: an interrupted
    start is finished, a variant round already in progress is reported as such (state.harden_active + kind).  Works
    for an S9R-reviewed item: the new version gets a fresh review round (review.next_round at its label), so its
    review job names and verdicts never collide with the earlier version's."""
    with it.operator_lock():
        st = it.state
        if st.get("harden_pending") or st.get("harden_active"):
            if not st.get("harden_pending") and difficulty.round_kind(it) != difficulty.KIND_VARIANT:
                raise ValueError("variant: a first-pass hardening round is in progress")
            if st.get("harden_pending"):
                start_hardening(P, it)               # finish an interrupted start (kind is in the pending record)
            if st.get("variant_reopened"):
                return dict(item=it.item_id, stage=it.state["stage"], round=it.state.get("harden_round"),
                            kind="variant", variant_round=it.state.get("variant_round"),
                            skipped="already re-opened for S9b")
            return dict(item=it.item_id, stage=it.state["stage"], round=it.state.get("harden_round"), kind="variant",
                        resumed=True, variant_round=it.state.get("variant_round"))
        if st.get("stage") not in ("S9", "S9R", "S10") or st.get("status") not in ("active", "done", "waiting",
                                                                                "parked"):
            raise ValueError(f"variant: item at {st.get('stage')}/{st.get('status')}")
        if not difficulty.variant_enabled(P.cfg, it):
            raise ValueError("variant: S9b off (calib.variant_depth), not code-grounded, or excluded")
        if not difficulty.variant_rounds_left(P.cfg, it):
            raise ValueError("variant: no S9b rounds left")
        if st.get("variant_reopened"):
            return dict(item=it.item_id, stage=st.get("stage"), round=it.state.get("harden_round"),
                        variant_round=it.state.get("variant_round"), skipped="already re-opened for S9b")
        runs = read_json(it.p("calib", "runs.json"), []) or []
        if any(r.get("outcome") is None for r in runs):
            raise ValueError("variant: a calibration run is still pending")
        if st.get("rescore_pending") or st.get("thresholds_locked") or st.get("review_revision_pending"):
            raise ValueError("variant: finish the pending re-score / revision / regate first")
        dec = difficulty.decisive(runs, P.cfg) or []
        act, what = calib.next_action(runs, P.cfg, hardened=difficulty.hardened_version(it))
        if (act, what) != ("label", "easy"):
            raise ValueError(f"variant: the current calibration is not easy ({act}: {what}); "
                             "a version needs both decisive student passes (or a quick pass)")
        glm = [r for r in dec if r.get("who") == "glm"]
        if not glm or any(r.get("outcome") != "pass" for r in glm):
            raise ValueError("variant: the student did not pass every decisive run (not an easy version)")
        start_hardening(P, it, operator=reason, kind=difficulty.KIND_VARIANT)
        it.state["variant_reopened"] = True
        it.save()
        P.store.event("s9b_reopen", item=it.item_id, round=it.state.get("harden_round"),
                      variant_round=it.state.get("variant_round"), reason=reason)
    return dict(item=it.item_id, stage=it.state["stage"], round=it.state.get("harden_round"),
                variant_round=it.state.get("variant_round"), kind=difficulty.KIND_VARIANT)
