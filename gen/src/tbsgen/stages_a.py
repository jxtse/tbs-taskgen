"""Stage handlers S1-S6B.  Each handler gets (P, item) and returns via item.advance / item.goto / item.finish.
P is the Pipeline (cfg, store, ledger, clients).  Handlers write outputs before committing state."""
from __future__ import annotations

import contextlib
import hashlib
import time
import json
import os
import shutil
import re
from pathlib import Path

from . import blocklist, codegate, failclass, intake, pools, runner, screen_jev, taskimage
from .budget import BudgetStop
from .config import resolve_role
from .models import ModelResult, ModelError, extract_json, parse_files  # noqa: F401
from .prompts import METRICS_API, PROMPT_VERSION, S5_SPEC, S6A_GEN, S6A_REWRITE, S6M_MID, SYSTEM
from .spec import crashed_runs, image_prompt, prepare_authored_spec, s6b_decision, set_thresholds, validate_spec
from .state import read_json, write_json


def s1(P, it):
    c = read_json(it.p("S1_candidate.json"))
    if not c:
        return it.finish("dropped", "no_candidate")
    it.advance("S1", codegate.after_s1(P.cfg))


def s2a(P, it):
    """Code-grounded pre-screen (before any full-text download): any code signal, else drop no_code_signal."""
    c = read_json(it.p("S1_candidate.json")) or {}
    sig = codegate.s2a_signals(c, P.cfg)
    write_json(it.p("S2a_code_signal.json"), dict(sig, ts=time.time()))
    if not sig["any"]:
        if sig.get("openalex_fulltext_error"):     # OpenAlex unreachable / rate-limited: undecided, retry later
            return it.finish("paused", "code:openalex_unavailable", paused_stage="S2a")
        return it.finish("dropped", "no_code_signal")
    it.advance("S2a", "S2", signals=[k for k in ("meta", "retrieval", "pwc", "openalex_fulltext") if sig.get(k)])


def s3b(P, it):
    """Code-grounded confirmation on the full text: the authors' own code exists and resolves on its host."""
    c = read_json(it.p("S1_candidate.json")) or {}
    # S2a's findings (e.g. a PwC archive repo) are evidence for S3b too
    sig = read_json(it.p("S2a_code_signal.json"), {}) or {}
    cs = dict(c.get("code_signals") or {})
    for k in ("pwc", "pwc_mentioned"):
        cs[k] = sorted(set(cs.get(k) or []) | set(sig.get(k) or []))
    c = dict(c, code_signals=cs)
    txt = it.p("fulltext.txt").read_text(errors="replace")
    jev = None
    if resolve_role(P.cfg, "code_owner") == "jev":
        client = P.jev_client()

        def jev(link):
            try:
                return codegate.jev_own(client, it, c, link)
            except (ModelError, BudgetStop) as e:
                if isinstance(e, BudgetStop) and e.reason.startswith("window:"):
                    raise
                P.store.event("code_owner_jev_unavailable", item=it.item_id, err=str(e)[:200])
                return None
    rec = codegate.s3b_record(txt, c, P.cfg, jev=jev)
    write_json(it.p("S3b_code.json"), rec)
    if rec.get("pause"):          # host / Jev could not answer now: retry later (`tbsgen resume --reason code:`)
        return it.finish("paused", f"code:{rec['pause']}", paused_stage="S3b")
    if not rec["keep"]:
        return it.finish("dropped", rec["reason"])
    p = rec["primary"]
    it.advance("S3b", _code_next_after_s3b(P), repo=p.get("url"),
               license=p.get("license"), language=p.get("language"))


def screen_paper(P, it, c: dict, stage: str, fulltext_head: str | None = None) -> dict | None:
    """S2 decision for one paper with the configured screen (rules or Jev).  Returns the S2_screen.json record,
    or None when Jev is unavailable and screen.jev.on_unavailable="park" (the item is then paused with a
    model:jev_unavailable reason, which `tbsgen resume` reactivates)."""
    if resolve_role(P.cfg, "screen") != "jev":
        return intake.screen(c, P.cfg, fulltext_head=fulltext_head)
    if not c.get("abstract") and fulltext_head is None:
        return dict(intake.screen(c, P.cfg), method="jev")          # deferred: S4 asks Jev on the full text
    try:
        return screen_jev.cached_call(P.jev_client(), it, c, P.cfg, stage=stage, fulltext_head=fulltext_head)
    except (ModelError, BudgetStop) as e:
        if isinstance(e, BudgetStop) and e.reason.startswith("window:"):
            raise
        why = f"{getattr(e, 'cls', None) or 'budget'}:{getattr(e, 'reason', '') or ''}".rstrip(":")
        P.store.event("screen_jev_unavailable", item=it.item_id, stage=stage, why=why, err=str(e)[:200])
        if P.cfg["screen"]["jev"].get("on_unavailable", "rules") == "park":
            it.finish("paused", f"model:jev_unavailable:{why}", paused_stage=stage)
            return None
        rec = intake.screen(c, P.cfg, fulltext_head=fulltext_head)
        return dict(rec, method=rec["method"] + "-fallback", fallback_reason=why)


def s2(P, it):
    c = read_json(it.p("S1_candidate.json")) or {}
    rules = P.cfg["screen"].get("blocklist")
    c.setdefault("item_id", it.item_id)
    rule = blocklist.match(c, rules)
    if rule is not None:                    # full text unobtainable: drop before spending a screen call —
        d = blocklist.decide(P.store, P.cfg, c, rules, rule, P.store.event)  # unless it is a recheck trial
        if d["action"] == "block":
            rec = blocklist.screen_record(c, d["rule"])
            write_json(it.p("S2_screen.json"), rec)
            return it.finish("dropped", rec["reason"])
        if d["action"] == "trial":
            it.state["blocklist_trial"] = d["rule"].get("name") or d["rule"].get("doi_prefix")
            it.save()
    rec = screen_paper(P, it, c, "S2")
    if rec is None:
        return
    write_json(it.p("S2_screen.json"), rec)
    if not rec["keep"]:
        if it.state.get("blocklist_trial"):
            blocklist.resolve(P.store, it, void=f"S2 screen: {rec['reason']}")   # never reached the download
        return it.finish("dropped", rec["reason"])
    it.advance("S2", "S3", score=rec["score"], screen=rec["method"], uncertain=bool(rec.get("uncertain")))


def s3(P, it):
    c = read_json(it.p("S1_candidate.json")) or {}
    txt, rec = intake.fetch_fulltext(c, P.cfg, P.fulltext_fetcher())
    write_json(it.p("S3_fulltext.json"), rec)
    if txt is None:
        from . import fulltext
        entry = fulltext.queue_entry(c, subscribers=[[str(P.store.root.resolve()), it.item_id]],
                                     failed_channels=sorted(failed_channels(rec)),
                                     queued_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        # 1. intent record, 2. park, 3. queue.  A crash between 2 and 3 is repaired by `tbsgen fetch`, which
        # first re-queues every item parked with fulltext_unavailable from its S3_queue.json (fulltext.reconcile).
        write_json(it.p("S3_queue.json"), dict(entry, route="tbsgen fetch", errors=rec.get("errors"),
                                               skipped=rec.get("skipped"), next_stage=codegate.after_s3(P.cfg)))
        it.finish("parked", "fulltext_unavailable")
        if entry["ident"]:
            fulltext.enqueue(fulltext.queue_path(P.cfg), entry)
    else:
        it.p("fulltext.txt").write_text(txt)
        it.advance("S3", codegate.after_s3(P.cfg), source=rec.get("source"), chars=len(txt))
    if it.state.get("blocklist_trial"):
        blocklist.reevaluate(P.store, P.cfg, P.store.event)


def failed_channels(rec: dict) -> set[str]:
    """Channels that made a request and got a definitive non-text answer (not skipped / capped)."""
    return {t.split(":", 1)[0] for t in rec.get("tried") or [] if not t.startswith("cache:")}


def s4(P, it):
    c = read_json(it.p("S1_candidate.json"))
    if read_json(it.p("S2_screen.json"), {}).get("deferred"):
        rec = screen_paper(P, it, c, "S4", fulltext_head=it.p("fulltext.txt").read_text()[:4000])
        if rec is None:
            return
        write_json(it.p("S2_screen.json"), dict(rec, rescreened_at="S4"))
        if not rec["keep"]:
            return it.finish("dropped", rec["reason"])
    fulltext = it.p("fulltext.txt").read_text()
    rec = intake.probe(c, fulltext, read_json(it.p("S2_screen.json"), {}), P.cfg, P.tbs_index())
    if rec["feasible"] and resolve_role(P.cfg, "probe") == "jev":
        try:
            j = screen_jev.s4_feasibility(P.jev_client(), it, c, fulltext, P.cfg)
        except (ModelError, BudgetStop) as e:
            if isinstance(e, BudgetStop) and e.reason.startswith("window:"):
                raise
            why = f"{getattr(e, 'cls', None) or 'budget'}:{getattr(e, 'reason', '') or ''}".rstrip(":")
            P.store.event("probe_jev_unavailable", item=it.item_id, stage="S4", why=why, err=str(e)[:200])
            if (P.cfg["probe"].get("jev") or {}).get("on_unavailable", "rules") == "park":
                return it.finish("paused", f"model:jev_unavailable:{why}", paused_stage="S4")
            j = dict(feasible=True, reasons=[], score=None, unavailable=why)
        rec["jev"] = {k: v for k, v in j.items() if k != "cached"}
        rec["method"] = rec["method"] + " + jev"
        if not j["feasible"]:
            rec["reasons"] = rec["reasons"] + j["reasons"]
            rec["feasible"] = False
    write_json(it.p("S4_probe.json"), rec)
    if not rec["feasible"]:
        return it.finish("dropped", ",".join(rec["reasons"]))
    it.advance("S4", "S4c" if codegate.grounded(P.cfg) and codegate.ccfg(P.cfg).get("runnability", True) else "S5")


def s5(P, it):
    if _agent_reauthor(P, it, "back_to_spec"):
        return
    c = read_json(it.p("S1_candidate.json"))
    client = P.client("spec")
    excerpt = it.p("fulltext.txt").read_text()[: P.cfg["spec"]["excerpt_chars"]]
    probe = {k: v for k, v in read_json(it.p("S4_probe.json"), {}).items() if k != "decontam"}
    avoid = it.state.get("avoid_mid_drop", [])
    lo, hi = P.cfg["spec"].get("expert_hours", [2, 6])
    user = S5_SPEC.format(doi=c.get("doi"), excerpt=excerpt, probe=json.dumps(probe),
                          forms=P.cfg["spec"]["allowed_forms"], hours_lo=lo, hours_hi=hi)
    if avoid:
        user += f"\nA previous spec used mid_drop {avoid}: it did not separate reference and mid. Choose another."
    errs = ["not run"]
    for _ in range(1 + P.cfg["spec"]["spec_retries"]):
        r = client.chat(SYSTEM, user, stage="S5", item=it.item_id, max_tokens=P.cfg["spec"].get("max_tokens"))
        save_raw(it, "S5", r)
        try:
            spec = extract_json(r.text)
        except ValueError as e:
            errs = [f"unparseable: {e}"]
            continue
        if isinstance(spec, dict):
            spec["prompt_version"] = PROMPT_VERSION
        errs = validate_spec(spec, P.cfg)
        if not errs:
            break
        user += f"\nYour previous answer failed validation: {errs}. Fix and return the full JSON."
    write_json(it.p("_spec", "spec_errors.json"), errs)
    if errs:
        return it.finish("dropped", "spec_invalid")
    for k in ("depgraph",):
        write_json(it.p("_spec", f"{k}.json"), spec[k])
    write_json(it.p("_spec", "spec.json"), spec)
    write_json(it.p("_spec", "coverage.json"), dict(form=spec.get("form"), domain=spec.get("domain"),
                                                    field=spec.get("field"), competencies=spec.get("competencies")))
    write_json(it.p("_spec", "provenance.json"), dict(doi=c.get("doi"), title=c.get("title"),
                                                      target=c.get("_target"), prompt_version=PROMPT_VERSION,
                                                      fulltext=read_json(it.p("S3_fulltext.json")),
                                                      fulltext_sha=hashlib.sha256(excerpt.encode()).hexdigest()[:16]))
    it.advance("S5", "S6A", form=spec.get("form"))


def _write_files(root: Path, files: dict[str, str], allowed_prefixes: tuple[str, ...]):
    bad = [f for f in files if not f.startswith(allowed_prefixes) or ".." in f]
    for rel, body in files.items():
        if rel in bad:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return bad


def save_raw(it, stage: str, r) -> Path:
    """Keep every raw model response (debugging truncation / parse failures needs the text, not just usage)."""
    n = it.bump(f"raw:{stage}")
    p = it.p("raw", f"{stage}-{n}.txt")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# stop_reason={r.stop_reason} usage={json.dumps(r.usage)}\n" + (r.text or ""))
    return p


def chat_files(P, it, role: str, stage: str, user: str, need: set[str], max_tokens: int | None = None,
               need_prefix: tuple[str, ...] = ()) -> tuple[dict, list[dict]]:
    """One multi-file call; if required files are missing (typically stop_reason=max_tokens), at most
    `continue_calls` continuation calls that show the files already received and ask only for the missing ones."""
    client = P.client(role)
    r = client.chat(SYSTEM, user, stage=stage, item=it.item_id, max_tokens=max_tokens)
    save_raw(it, stage, r)
    files = parse_files(r.text, truncated=r.stop_reason == "max_tokens")
    log = [dict(stop=r.stop_reason, out_tok=r.usage.get("output_tokens"), got=sorted(files))]

    def missing():
        m = need - set(files)
        if need_prefix and not any(f.startswith(need_prefix) for f in files):
            m |= {need_prefix[0] + "*"}
        return m

    continuations = P.cfg["gen"].get("continue_calls", 1)
    for _ in range(continuations):
        if not missing():
            break
        shown = "\n".join(f"=== FILE: {k} ===\n{v}" for k, v in files.items())
        cont_tail = ("\n\nYour previous answer was cut off or incomplete.  Files already received (fixed, do NOT "
                     "repeat them):\n" + shown + "\n=== END ===\n\nNow write ONLY these missing files, consistent with the "
                     f"files above: {sorted(missing())}.  Keep code compact.  Format: === FILE: <path> === blocks, then "
                     "=== END ===")
        cache = continuations > 1 and stage == "S6C" and P.cfg["gen"].get("prompt_cache", False)
        r = client.chat(SYSTEM, cont_tail if cache else user + cont_tail, stage=stage, item=it.item_id,
                        max_tokens=max_tokens, **({"cached_prefix": user} if cache else {}))
        save_raw(it, stage, r)
        more = parse_files(r.text, truncated=r.stop_reason == "max_tokens")
        files.update({k: v for k, v in more.items() if k not in files})
        log.append(dict(stop=r.stop_reason, out_tok=r.usage.get("output_tokens"), got=sorted(more), cont=True))
    return files, log


def s6a(P, it):
    if it.state.get("regen_6a") and _agent_reauthor(P, it, "regenerate_reference"):
        return
    spec = read_json(it.p("_spec", "spec.json"))
    task = it.p("task")
    if not (task / "generator" / "generate.py").exists() or it.state.get("regen_6a"):
        need = {"generator/generate.py", "solution/solve.py", "tests/measure.py", "baselines/mid.py",
                "baselines/naive.py"}
        user = S6A_GEN.format(spec=json.dumps(spec, indent=1), metrics_api=METRICS_API)
        fb = it.state.get("s6a_feedback")
        if fb:
            user += S6A_REWRITE.format(ratios=json.dumps(fb.get("ratios")))
        files, log = chat_files(P, it, "gen", "S6A", user, need, max_tokens=P.cfg["gen"].get("s6a_max_tokens"))
        write_json(it.p("S6A_calls.json"), log)
        if not need <= set(files):
            write_json(it.p("S6A_error.json"), dict(missing=sorted(need - set(files)), got=sorted(files), calls=log))
            return it.finish("dropped", "s6a_missing_files")
        _write_files(task, files, ("generator/", "solution/", "tests/", "baselines/"))
        it.state.pop("regen_6a", None)
        it.state.pop("s6a_feedback", None)
        it.save()
    it.advance("S6A", "S6A_run")


def _format_warning(public, formats):
    declared = {ext.lower().lstrip(".") for ext in formats}
    observed = set()
    for path in public.rglob("*"):
        if path.is_file() and path.suffix:
            name = path.name.lower()
            matches = [ext for ext in declared if name.endswith("." + ext)]
            observed.add(max(matches, key=len) if matches else path.suffix[1:].lower())
    if declared != observed:
        return dict(missing=sorted(declared - observed), undeclared=sorted(observed - declared))


def s6a_run(P, it):
    """Measure the reference (and mid/naive if S6C already produced them) on each seed."""
    if it.p("_spec", "author_code.json").exists():
        from . import codeagent
        why = codeagent.env_ok(P.cfg)
        if why:                                 # a reference that ports the authors' code runs on the build host only
            return it.finish("paused", f"code:config:{why}", paused_stage="S6A_run")
    task = it.p("task")
    work = it.p("runs", "s6")
    spec = read_json(it.p("_spec", "spec.json"), {})
    meas = {"ref": {}, "mid": {}, "naive": {}, "nop": {}, "runs": {}}
    for s in P.cfg["gen"]["seeds"]:
        gen = work / f"gen{s}"
        g = runner.generate(P.cfg, task, s, gen)
        meas["runs"][f"gen{s}"] = {k: g[k] for k in ("rc", "sec", "err", "public_mb")}
        if g["rc"] != 0:
            write_json(it.p("S6A_measure.json"), meas)
            return _to_repair(P, it, "generator_failed", meas)
        if image_prompt(spec.get("prompt_version")):
            warning = _format_warning(gen / "environment/data", spec["data_formats"])
            if warning:
                meas["runs"][f"gen{s}"]["data_formats_warning"] = warning
        # nop (empty /app/output) gives each metric's missing-output value: a reference equal to it on some
        # metric did not produce that deliverable (review #7: replaces the global |value| >= 1e5 heuristic)
        nd = work / f"out-nop{s}"
        if nd.exists():
            shutil.rmtree(nd)
        nd.mkdir(parents=True)
        nd.chmod(0o777)
        workers = runner._probe_workers(P.cfg, task)
        progs = [(who, prog) for who, prog in
                 (("ref", "solution/solve.py"), ("mid", "baselines/mid.py"), ("naive", "baselines/naive.py"))
                 if (task / prog).exists()]

        def _measure_arm(entry):
            who, prog = entry
            sv = runner.solve(P.cfg, task, gen, prog, work, f"{who}{s}")
            m = runner.measure(P.cfg, task, gen, Path(sv["outdir"]), work, f"{who}{s}")
            return (who, sv, m)

        nop = runner.measure(P.cfg, task, gen, nd, work, f"nop{s}")
        meas.setdefault("nop", {})[str(s)] = nop["values"]
        meas.setdefault("speed_bench", {})[str(s)] = runner.speed_bench(P.cfg, task, gen, work, s)
        for res in runner._run_parallel(workers, progs, _measure_arm):
            who, sv, m = res
            meas["runs"][f"{who}{s}"] = dict(solve_rc=sv["rc"], solve_sec=sv["sec"], measure_rc=m["rc"],
                                             err=(sv["err"] or m["err"])[-400:])
            meas[who][str(s)] = m["values"]
    extra_seeds = [s for s in (P.cfg["gen"].get("ref_extra_seeds") or []) if s not in P.cfg["gen"]["seeds"]]
    if extra_seeds:
        workers = runner._probe_workers(P.cfg, task)

        def _measure_extra_ref(s):
            gen = work / f"gen{s}"
            g = runner.generate(P.cfg, task, s, gen)
            if g["rc"] != 0:
                return (s, g, None, None)
            sv = runner.solve(P.cfg, task, gen, "solution/solve.py", work, f"ref{s}")
            m = runner.measure(P.cfg, task, gen, Path(sv["outdir"]), work, f"ref{s}")
            return (s, g, sv, m)

        gen_failed = False
        for s, g, sv, m in runner._run_parallel(workers, extra_seeds, _measure_extra_ref):
            meas["runs"][f"gen{s}"] = {k: g[k] for k in ("rc", "sec", "err", "public_mb")}
            if g["rc"] != 0:
                gen_failed = True
                continue
            meas["runs"][f"ref{s}"] = dict(solve_rc=sv["rc"], solve_sec=sv["sec"], measure_rc=m["rc"],
                                           err=(sv["err"] or m["err"])[-400:])
            meas["ref"][str(s)] = m["values"]
        if gen_failed:
            write_json(it.p("S6A_measure.json"), meas)
            return _to_repair(P, it, "generator_failed", meas)
    all_ref_seeds = list(P.cfg["gen"]["seeds"]) + extra_seeds
    write_json(it.p("S6A_measure.json"), meas)
    if any(meas["runs"][f"ref{s}"]["solve_rc"] != 0 for s in all_ref_seeds):
        return _to_repair(P, it, "reference_failed", meas)
    it.advance("S6A_run", "S6B")


def s6b(P, it):
    """Thresholds from the measurement, then spec.s6b_decision: S6C / S8 / S6M / S5 / S6A / drop.  Every decision
    is appended to S6B_decisions.json; an early stop (decision.rule set) is also an `early_stop` event."""
    spec = read_json(it.p("_spec", "spec.json"))
    meas = read_json(it.p("S6A_measure.json"))
    if it.state.get("thresholds_locked"):
        return _s6b_locked(P, it, spec, meas)
    th = set_thresholds(spec, meas, P.cfg)
    bench = [v for v in (meas.get("speed_bench") or {}).values() if isinstance(v, (int, float))]
    if bench:                      # machine-speed reference for the verifier's time-threshold scaling
        th["speed_bench_sec"] = sorted(bench)[len(bench) // 2]
    dec = s6b_decision(th, meas, P.cfg, it.state)
    th["decision"] = dec
    previous = read_json(it.p("thresholds.json"), {}).get("thresholds")
    if previous is not None:
        def signature(rows):
            return {name: (row["direction"], row["threshold"]) for name, row in rows.items()}

        if signature(previous) != signature(th["thresholds"]):
            it.state["regen_6c"] = True
            it.save()  # Persist before replacing the old signature, including on interrupted remeasurement.
    write_json(it.p("thresholds.json"), th)
    log = read_json(it.p("S6B_decisions.json"), []) or []
    log.append(dict(ts=time.time(), status=th["status"], **dec))
    write_json(it.p("S6B_decisions.json"), log)
    if dec["rule"]:
        P.store.event("early_stop", item=it.item_id, stage="S6B", rule=dec["rule"], action=dec["action"],
                      reason=dec["reason"], detail=dec["detail"])
    act = dec["action"]
    if act == "S6C":
        return it.advance("S6B", "S6C", separating=th["separating"])
    if act == "S8":
        return _to_repair(P, it, th["status"], th)
    if act == "S6M":
        # v2.2: a cheaper fix than a new spec: rewrite only baselines/mid.py around another drop node
        return it.goto("S6M", dec["reason"])
    if act == "S5":
        it.state["back_to_spec"] = it.state.get("back_to_spec", 0) + 1
        it.state.setdefault("avoid_mid_drop", []).extend(spec["depgraph"].get("mid_drop", []))
        it.state["regen_6a"] = True
        it.state["regen_6c"] = True
        return it.goto("S5", dec["reason"])     # one save: counters and stage change land together
    if act == "S6A":
        # the reference is grossly wrong (orders of magnitude worse than the naive baseline): regenerate the code
        # once from the same spec instead of patching it in S8
        it.state["ref_rewrite"] = it.state.get("ref_rewrite", 0) + 1
        it.state["regen_6a"] = True
        it.state["regen_6c"] = True
        it.state["s6a_feedback"] = dict(why=dec["reason"], ratios=dec["detail"].get("ratios"))
        # one save (in goto): a crash cannot leave ref_rewrite spent while the item still sits at S6B.  S8 rounds
        # already spent stay spent (gates.max_repair_rounds is per item)
        return it.goto("S6A", dec["reason"])
    return it.finish("dropped", dec["reason"], early_stop=dec["rule"])


def _s6b_locked(P, it, spec, meas):
    """S6B after an S9R review revision or a regate: the thresholds stay those of thresholds.json (never
    re-derived, never loosened).  The fresh derivation from the new measurement is recorded next to them
    (thresholds.relock.json) for the reviewer; the reference must still clear every locked threshold on every
    seed.  A threshold set before the machine-speed reference was recorded (thresholds.speed_bench_sec) gets it
    backfilled from this measurement — thresholds are set on this host, so its bench time is the reference.  A
    reference that misses a locked threshold fails the revision: the review revision is retried with the failure
    fed back (stages_b._revision_retry) while rounds remain, else the item is dropped."""
    from . import review
    old = read_json(it.p("thresholds.json"))
    fresh = set_thresholds(spec, meas, P.cfg)
    cmp_ = review.lock_compare(old["thresholds"], fresh["thresholds"])
    bench = [v for v in (meas.get("speed_bench") or {}).values() if isinstance(v, (int, float))]
    here = sorted(bench)[len(bench) // 2] if bench else None
    base = old.get("speed_bench_sec") if isinstance(old.get("speed_bench_sec"), (int, float)) else None
    if here and base is None:
        old["speed_bench_sec"] = base = here
        old["speed_bench_source"] = "backfilled by the locked re-measurement on this host"
        write_json(it.p("thresholds.json"), old)
    # the verifier's policy, applied to the re-measurement: resource metrics decide only with
    # spec.resource_metric_gating, and time thresholds scale with this host's speed (the locked literal stays)
    kinds = runner.resource_metric_kinds(spec) or {}
    gating = runner.resource_gating(P.cfg, spec)
    ratio = runner.speed_ratio(P.cfg, here, base)
    fails = {}
    for k, v in old["thresholds"].items():
        kind = kinds.get(k)
        if kind and not gating:
            continue                                    # recorded only: never fails the revision
        thr = v["threshold"]
        if kind == "time":
            thr = thr * ratio if v["direction"] == "<=" else thr / ratio
        for s, vals in (meas.get("ref") or {}).items():
            x = (vals or {}).get(k)
            ok = isinstance(x, (int, float)) and (x <= thr if v["direction"] == "<=" else x >= thr)
            if not ok:
                fails.setdefault(k, {})[s] = x
    write_json(it.p("thresholds.relock.json"), dict(ts=time.time(), locked=old["thresholds"], fresh=fresh["thresholds"],
                                                    compare=cmp_, ref_fails_locked=fails))
    log = read_json(it.p("S6B_decisions.json"), []) or []
    log.append(dict(ts=time.time(), status="locked", action="S6C" if not fails else "failed", rule="thresholds_locked",
                    reason="review revision: thresholds kept", detail=dict(ref_fails_locked=fails)))
    write_json(it.p("S6B_decisions.json"), log)
    if fails:
        from .stages_b import _revision_retry
        return _revision_retry(P, it, "reference fails a locked threshold after the revision: "
                                      + ",".join(sorted(fails)))
    return it.advance("S6B", "S6C", locked=True)


def s6m(P, it):
    """Rewrite baselines/mid.py around a different mid_drop node (one model call), then re-measure."""
    spec = read_json(it.p("_spec", "spec.json"))
    meas = read_json(it.p("S6A_measure.json"))
    th = read_json(it.p("thresholds.json"))
    task = it.p("task")
    g = spec["depgraph"]
    tried = list(dict.fromkeys(g.get("mid_drop", []) + it.state.get("avoid_mid_drop", [])))
    n_fail = max(th.get("mid_fail", {}).values() or [0])
    user = S6M_MID.format(spec=json.dumps(spec, indent=1), solve=(task / "solution" / "solve.py").read_text(),
                          naive_drop=g.get("naive_drop"),
                          ref=json.dumps(meas["ref"]), mid=json.dumps(meas["mid"]), old_drop=g.get("mid_drop"),
                          n_fail=n_fail, n_metrics=len(spec.get("metrics", [])), tried=tried)
    crashed = crashed_runs(meas, "mid")
    if crashed:
        err = next(iter(crashed.values()))[-300:]
        user = user.replace("The current mid fails too many", "The current mid CRASHED (non-zero exit; stderr tail: "
                            + json.dumps(err) + "), so it fails everything; before it was").replace(
            "is too\nfundamental", "may or may not be too\nfundamental")
    elif n_fail < P.cfg["thresholds"]["min_mid_fail"]:
        user = user.replace("The current mid fails too many", "The current mid fails NONE of them (the dropped "
                            "step does not matter enough); before it was").replace(
            "is too\nfundamental", "has too little effect")
    it.state["mid_rework"] = it.state.get("mid_rework", 0) + 1
    files, log = chat_files(P, it, "gen", "S6M", user, {"baselines/mid.py"},
                            max_tokens=P.cfg["gen"].get("s6c_max_tokens"))
    write_json(it.p(f"S6M_calls-{it.state['mid_rework']}.json"), log)
    raw = sorted(it.p("raw").glob("S6M-*.txt"))
    m = re.search(r"MID_DROP:\s*([A-Za-z0-9_\-]+)", raw[-1].read_text()) if raw else None
    if "baselines/mid.py" not in files:
        return it.finish("dropped", "s6m_missing_file")
    _write_files(task, {"baselines/mid.py": files["baselines/mid.py"]}, ("baselines/mid.py",))
    if "baselines/naive.py" in files and m and m.group(1) not in g.get("naive_drop", []):
        _write_files(task, {"baselines/naive.py": files["baselines/naive.py"]}, ("baselines/naive.py",))
    if m:
        new = m.group(1)
        cand = json.loads(json.dumps(spec))
        cand["depgraph"]["mid_drop"] = [new]
        if new not in cand["depgraph"].get("naive_drop", []):
            # the naive baseline already drops a superset of key derive nodes; keep naive_drop ⊇ mid_drop by
            # adding the node (naive.py is regenerated below only if the node really is new to it) (review #8)
            cand["depgraph"]["naive_drop"] = list(cand["depgraph"].get("naive_drop", [])) + [new]
        errs = validate_spec(cand, P.cfg, read_json(it.p("_spec", "provenance.json"), {}).get("prompt_version"))
        if errs:
            write_json(it.p("S6M_error.json"), dict(mid_drop=new, errors=errs))
            return it.finish("dropped", "s6m_invalid_spec:" + ";".join(errs)[:200])
        it.state.setdefault("avoid_mid_drop", []).extend(g.get("mid_drop", []))
        if cand["depgraph"]["naive_drop"] != spec["depgraph"].get("naive_drop"):
            it.state["naive_needs_node"] = new
        spec = cand
        write_json(it.p("_spec", "spec.json"), spec)
    it.save()
    it.advance("S6M", "S6A_run", mid_drop=m.group(1) if m else None)


def _to_repair(P, it, why: str, info):
    write_json(it.p("S6_failure.json"), dict(why=why, info=info))
    it.state["repair_from"] = why
    it.save()
    it.goto("S8", why)


# =============================================================================================== code-grounded S3c/S4c/S5G
def _code_next_after_s3b(P) -> str:
    return "S3c" if codegate.ccfg(P.cfg).get("fetch", True) else "S4"


def s3c(P, it):
    """Fetch the authors' code on the build host and pin it (commit SHA / archive sha256)."""
    from . import codeagent
    rec = read_json(it.p("S3b_code.json"), {}) or {}
    prim = rec.get("primary") or {}
    if not prim:
        return it.finish("dropped", "no_code_primary")
    why = codeagent.env_ok(P.cfg)
    if why:
        return it.finish("paused", f"code:config:{why}", paused_stage="S3c")
    r = codeagent.s3c_fetch(P.cfg, it.item_id, prim)
    write_json(it.p("S3c_code.json"), dict(r, primary_url=prim.get("url"), license=prim.get("license"),
                                           ts=time.time()))
    if not r.get("ok"):
        if r.get("transient") or r.get("why") in ("clone_failed", "download_failed") and it.bump("S3c:fetch") < 3:
            return it.finish("paused", f"code:fetch:{r.get('why')}", paused_stage="S3c")
        reason = {"too_large": "code_too_large", "unsupported": "code_host_unsupported"}.get(r.get("why"),
                                                                                          "code_fetch_failed")
        return it.finish("dropped", reason)
    it.advance("S3c", "S4", pin=r.get("pin"), size_mb=r.get("size_mb"), languages=r.get("languages"))


def _observe_remote_agent(P, it, stage):
    """Drain marker-backed work before any stage-specific preparation or terminal transition."""
    from . import calib, codeagent
    from .stages_b import finish_job_stage
    path = it.p(stage, "run.json")
    rec = codeagent.read_agent_run(P.cfg, it, stage) or {}
    finish = it.state.get("pending_job_finish")
    if rec.get("state") in ("intent", "reserved", "launched", "remote_unknown") and calib.remote_job(rec, P.ledger):
        with _agent_slot_lock(P):
            action = codeagent.reconcile_remote_agent(P.cfg, it, stage, rec, P.ledger)
            _agent_admit(P, it, stage)
        if action == "remote_unknown":
            it.finish("parked", f"remote_unknown: {rec['job_name']}")
            return True
        if action == "not_started":
            # the launcher ended and the job dir proves Harbor never ran: a zero-model-call job, not a park
            rec = codeagent.read_agent_run(P.cfg, it, stage) or rec
            if rec.get("not_started"):
                with _agent_slot_lock(P):
                    _withdraw_admission(P, it, stage, job=rec.get("job_name"), why="not_launched")
                    _record_nostart(it, stage, rec.get("job_name"))
            it.state["infra_backoff_until"] = time.time() + float(P.cfg["code"].get("infra_backoff_s") or 600)
            it.state["status"] = "active"
            it.state.pop("reason", None)
            it.save()
            return False
        if action == "waiting":
            reason = f"{stage}:agent_running"
            if it.state["status"] != "waiting" or it.state.get("reason") != reason:
                it.finish("waiting", reason, job=rec["job_name"])
            return True
        calib.check_job_identity(Path(rec["job_dir"]), rec)
        rec = codeagent.collect_agent(P.cfg, path, rec, P.ledger)
    if finish and rec.get("state") in ("finished", "launch_failed"):
        it.state.pop("pending_job_finish")
        finish_job_stage(P, it, finish["status"], finish["reason"], **finish["info"])
        return True
    return False


def reconcile_parked_agent(P, it, in_scope):
    """Unpark a remote_unknown S4c / S5G item whose launcher has ended (failclass / launch evidence).

    A parked remote job is never stepped again, so a launcher that finished hours ago used to hold an agent
    slot forever.  When calib's end evidence is positive (launch log .exit present / tmux session gone AND a
    finished result.json or a job dir that proves Harbor never ran) the same reconcile path resolves it: a
    finished job is collected by the normal stage flow, a never-started job is accounted as a zero-model job
    and retried.  Anything ambiguous stays parked for the operator.  Returns True if the item was unparked."""
    from . import codeagent
    from .stages_b import item_lock
    with item_lock(it):
        it.load()
        if not in_scope(it):
            return False
        stage = it.state.get("stage")
        if (it.state.get("status") != "parked" or stage not in ("S4c", "S5G")
                or not str(it.state.get("reason") or "").startswith("remote_unknown: ")):
            return False
        rec = codeagent.read_agent_run(P.cfg, it, stage) or {}
        if rec.get("state") != "remote_unknown":
            return False
        with _agent_slot_lock(P):
            action = codeagent.reconcile_remote_agent(P.cfg, it, stage, rec, P.ledger)
            if action == "not_started" and rec.get("not_started"):
                _withdraw_admission(P, it, stage, job=rec.get("job_name"), why="not_launched")
                _record_nostart(it, stage, rec.get("job_name"))
        if action == "remote_unknown":
            return False
        if action == "not_started":
            it.state["infra_backoff_until"] = time.time() + float(P.cfg["code"].get("infra_backoff_s") or 600)
        it.state["history"].append(dict(stage=stage, result="reconciled", prev_reason=it.state.get("reason"),
                                        action=action, ts=time.time()))
        it.state["status"] = "active"
        it.state.pop("reason", None)
        it.save()
        P.store.event("remote_unknown_reconciled", item=it.item_id, stage=stage, job=rec.get("job_name"),
                      action=action)
        return True


def _agent_stage(P, it, kind: str, instruction: str, need: list[str], timeout_s: float, max_usd: float | None,
                 est_usd: float, with_contract: bool, rnd: dict | None = None):
    """Shared S4c / S5G driver: build + launch the job once, then (later steps) poll it.  Returns the finished
    run record, or None while it runs (the item is left `waiting`)."""
    from . import codeagent
    def stage_task(seconds, images):
        work = it.p(kind, "work")
        codeagent.stage_inputs(P.cfg, it, work, with_contract)
        codeagent.build_agent_task(P.cfg, kind, it.item_id, work, it.p(kind, "task"), instruction, need,
                                   seconds, image_outputs=images)

    recp = it.p(kind, "run.json")
    rec = read_json(recp, None)
    if rec is not None and rec.get("state") == "finished" and it.state.get(f"{kind}_rerun"):
        rec["retry"] = True                     # S6B sent the task back: author it again (with feedback)
        write_json(recp, rec, pool_index=it.pool_index)                   # persisted before the flag is dropped (crash / pause safe)
        it.state.pop(f"{kind}_rerun", None)
        it.save()
    if rnd is not None and rec is not None and rec.get("state") == "finished" and not rec.get("retry") and \
            rec.get("harden_round", 0) != rnd["round"]:
        rec["retry"] = True                     # a finished job of another version never counts for this round
        write_json(recp, rec, pool_index=it.pool_index)
    if rec is not None and rec.get("state") in ("launch_failed", "cancelled_unstarted"):
        if rec.get("failure_class") == failclass.NO_MODEL_CALL:
            parked = _record_infra_signature(P, it, kind, rec)   # same deterministic start failure again -> park
            if parked:
                it.finish("parked", parked)
                return None
        if rec.get("not_started"):
            with _agent_slot_lock(P):
                _withdraw_admission(P, it, kind, job=rec.get("job_name"), why="not_launched")
        rec["retry"] = True                     # infrastructure: a resumed item launches a fresh job
        rec["state"] = "finished"
        if rec.get("not_started"):
            _record_nostart(it, kind, rec.get("job_name"))     # tmux never started it: no job of the paper ran
        write_json(recp, rec, pool_index=it.pool_index)                   # persist the transition before a possible backoff return
    if rec is not None and rec.get("state") == "finished" and rec.get("retry"):
        _account_refusal(P, it, kind, rec)      # idempotent: completes a refusal's accounting cut short by a crash
    if rec is None or (rec.get("state") == "finished" and rec.get("retry")):
        if _no_model_limit(P, it, kind):
            it.finish("parked", "s5g_no_model_retry_limit")
            return None
        until = float(it.state.get("infra_backoff_until") or 0)
        if until > time.time():
            reason = f"{kind}:infra_backoff"
            if it.state.get("status") != "waiting" or it.state.get("reason") != reason:
                it.finish("waiting", reason, job=(rec or {}).get("job_name"), backoff_until=until)
            return None
        from .calib import preflight_wait
        wait = preflight_wait(P.cfg, rec)
        if wait:                                # the relay refused the last job: wait before the next one
            if it.state.get("status") != "waiting" or it.state.get("reason") != wait:
                it.finish("waiting", wait, job=(rec or {}).get("job_name"))
            return None
        why = codeagent.env_ok(P.cfg, agent=True)
        if why:
            it.finish("paused", f"code:config:{why}", paused_stage=kind)
            return None
        # per-paper caps are cumulative over all jobs of this stage.  <kind>/spent.json maps job name -> charge and is
        # written (atomically) before anything else, so a crash and resume recomputes the same total (idempotent).
        sp = it.p(kind, "spent.json")
        charges = read_json(sp, {}) or {}
        if rec is not None and rec.get("job_name") and rec["job_name"] not in charges:
            if rec.get("not_started") or not rec.get("launch_attempted"):
                usd, sec, cost_kind = 0.0, 0.0, "not_launched"   # confirmed never started
            else:
                # failclass: only a job that provably made no model call (no agent files, no token usage, no
                # reported cost) is charged 0; every other unknown-cost job keeps counting its whole allowance.
                verdict = failclass.classify(rec.get("job_dir"), rec)
                rec["failure_class"], rec["error_signature"] = verdict.kind, verdict.signature
                rec["error_signature_short"] = verdict.short
                write_json(recp, rec, pool_index=it.pool_index)
                if verdict.kind == failclass.NO_MODEL_CALL:
                    usd, sec, cost_kind = 0.0, 0.0, "not_started"
                elif _failed_before_harbor(rec):
                    # explicit pre-start failure evidence in this job's own launcher log (the relay preflight
                    # refused, so Harbor never ran and no model was called): no model cost.  A refusal handled as
                    # such (preflight_refused) used no agent time either; an older record keeps its wall time
                    usd = 0.0
                    sec = 0.0 if rec.get("preflight_refused") else \
                        max(0.0, float(rec.get("finished_ts") or time.time()) - float(rec["launch_attempted"]))
                    cost_kind = "relay_refused" if rec.get("preflight_refused") else "not_launched"
                else:
                    # a job that may have run: unknown cost counts as its whole allowance, unknown time as wall
                    # time since the launch (never as zero)
                    b = rec.get("budget") or {}
                    usd = rec.get("cost_usd")
                    usd = float(usd) if usd is not None else float(b.get("max_usd") or max_usd or 0.0)
                    sec = 60.0 * float(rec["minutes"]) if rec.get("minutes") is not None else \
                        max(0.0, float(rec.get("finished_ts") or time.time()) - float(rec["launch_attempted"]))
                    cost_kind = rec.get("cost_kind") if rec.get("cost_usd") is not None else "reservation"
            charges[rec["job_name"]] = dict(usd=usd, sec=sec)
            write_json(sp, charges)
        spent = dict(usd=sum(c["usd"] for c in charges.values()), sec=sum(c["sec"] for c in charges.values()))
        it.state[f"{kind}_spent"] = spent
        if rnd is not None:
            # a hardening round (difficulty.py) has its own allowance: spend since the round started
            base = rnd["base"]
            spent = dict(usd=spent["usd"] - float(base["usd"]), sec=spent["sec"] - float(base["sec"]))
            timeout_s, max_usd = float(rnd["timeout_s"]), rnd["max_usd"]
        left_s = timeout_s - spent["sec"]
        left_usd = None if max_usd is None else float(max_usd) - spent["usd"]
        floor = (600.0, 1.0) if spent["sec"] or spent["usd"] else (1.0, 0.01)   # first job: the configured caps
        from .budget import item_usd_left
        cap_left = item_usd_left(P.ledger, P.cfg, it.item_id) if kind in \
            (P.cfg["budget"].get("item_usd_cap_stages") or []) else None
        if cap_left is not None:                # budget.item_usd_cap: the paper's whole authoring allowance
            left_usd = cap_left if left_usd is None else min(left_usd, cap_left)
            floor = (floor[0], max(floor[1], 1.0))
        if left_s < floor[0] or (left_usd is not None and left_usd < floor[1]):
            it.finish("dropped", f"{kind.lower()}_budget_exhausted", spent=spent, item_usd_left=cap_left)
            return None
        timeout_s, max_usd, est_usd = left_s, left_usd, min(est_usd, left_usd) if left_usd is not None else est_usd
        if cap_left is not None and max_usd is not None:
            # with a per-paper cap the ledger reserves the job's whole allowance: an unknown final cost then counts
            # as that allowance in the ledger too (the same bound spent.json uses), never as a smaller estimate
            est_usd = float(max_usd)
        it.state.pop("infra_backoff_until", None)
        split = P.cfg["run"].get("split_locks", False)
        with _agent_slot_lock(P), pools.hold(P, [kind]):
            # admission check, job number, intent, reservation and launch under one run-level lock: two processes
            # stepping different papers cannot both take the last slot / daily admission.  With [concurrency] the
            # pool lock is held too, so the check and the job record are one critical section across the pool.
            checked_day = _cst_day()
            why = _agent_admission(P, it, kind)
            if why:
                it.finish(_admission_status(why), why, paused_stage=kind)
                return None
            n = it.bump(f"{kind}:job")
            images = kind == "S5G" and taskimage.author_images(P.cfg, it.state)
            task = it.p(kind, "task")
            if not split:
                stage_task(timeout_s, images)
            jobs = Path(codeagent._c(P.cfg).get("agent_jobs_dir") or it.p(kind, "jobs"))
            conf = codeagent.agent_job_config(P.cfg, task, f"tbsgen-{it.item_id}-{kind.lower()}{n}", jobs, max_usd,
                                              kind=kind)
            extra = dict(budget=dict(timeout_s=timeout_s, max_usd=max_usd), est_usd=est_usd)
            if kind == "S5G":
                from .prompts_code import author_version
                extra["prompt_version"] = author_version(P.cfg, images)
                if images:
                    extra["image_outputs"] = True
            if rnd is not None:
                extra["harden_round"] = rnd["round"]
            if split:
                extra["staging_pending"] = True
                rec = codeagent.launch_agent(P.cfg, it, kind, conf, P.ledger, est_usd, extra=extra, reserve_only=True)
                _agent_admit(P, it, kind)
            else:
                rec = _launch_admitted_agent(P, it, kind, conf, est_usd, checked_day, extra=extra)
                rec.update(extra)
                write_json(recp, rec, pool_index=it.pool_index)
        if split:
            return _agent_stage(P, it, kind, instruction, need, timeout_s, max_usd, est_usd, with_contract, rnd)
        if rec.get("state") == "remote_unknown":
            it.finish("parked", f"remote_unknown: {rec['job_name']}")
            return None
        if rec.get("state") == "launch_failed":
            if rec.get("not_started"):
                _record_nostart(it, kind, rec.get("job_name"))   # tmux never started it (also in a hardening round)
            return _launch_failed(it, kind)
        reason = "launch_grace" if "confirm_launch_after" in rec else f"{kind}:agent_running"
        it.finish("waiting", reason, job=rec["job_name"])
        return None
    if rec.get("state") in ("intent", "reserved", "cancelled_unstarted"):
        if rec.get("staging_pending"):
            stage_task(rec["budget"]["timeout_s"], bool(rec.get("image_outputs")))
            del rec["staging_pending"]
            write_json(recp, rec, pool_index=it.pool_index)
        with _agent_slot_lock(P), pools.hold(P, [kind]):
            _settle_orphans(P, recp, rec, "diversity: reservation released before launch")
            started = codeagent.launch_evidence(P.cfg, rec)
            if started is None:
                it.finish("waiting", "launch_grace", job=rec.get("job_name"))
                return None
            checked_day = _cst_day()
            if not started and not rec.get("launch_attempted"):
                # Only this job's first-paper admission is provisional. An earlier successful job of the
                # same paper still exempts its retries from the daily new-paper cap.
                if rec.get("job_name") and any(
                        row.get("job") == rec["job_name"] and row.get("item") == it.item_id and row.get("day") != checked_day
                        for row in _admissions(P, kind)):
                    _withdraw_admission(P, it, kind, job=rec["job_name"], why="unstarted_day_rollover")
                why = _agent_admission(P, it, kind)
                if why:
                    if (why.startswith(("budget:", "diversity:")) and rec["state"] == "intent"
                            and not rec.get("reservation_key") and rec.get("config")):
                        conf = read_json(Path(rec["config"]), {})
                        if conf:
                            codeagent.recover_legacy_agent_call(it, kind, rec, conf, P.ledger)
                    if why.startswith("budget:"):
                        P.ledger.cancel_unstarted(rec)
                        rec.update(state="cancelled_unstarted", ledger_call=None)
                        write_json(recp, rec, pool_index=it.pool_index)
                    elif why.startswith("diversity:"):
                        if rec.get("job_name"):
                            _withdraw_admission(P, it, kind, job=rec["job_name"], why="diversity_parked")
                        # Persist the orphan before releasing its reservation, so recovery can finish the release.
                        orphan = rec.get("ledger_call")
                        key = rec.pop("reservation_key", None)
                        if key and not orphan:  # DB commit survived, reserved run.json did not
                            orphan = P.ledger.reserved_call(key)
                        rec.update(state="intent", ledger_call=None,
                                   orphan_calls=list(rec.get("orphan_calls") or []) + ([orphan] if orphan else []))
                        write_json(recp, rec, pool_index=it.pool_index)
                        _settle_orphans(P, recp, rec, why)
                    it.finish(_admission_status(why), why, paused_stage=kind)
                    return None
            rec = _launch_admitted_agent(P, it, kind, read_json(Path(rec["config"])),
                                         float(rec.get("est_usd", est_usd)), checked_day, started=started)
        if rec.get("state") == "remote_unknown":
            it.finish("parked", f"remote_unknown: {rec['job_name']}")
            return None
        if rec.get("state") == "launch_failed":
            if rec.get("not_started"):
                _record_nostart(it, kind, rec.get("job_name"))   # tmux never started it (also in a hardening round)
            return _launch_failed(it, kind)
        reason = "launch_grace" if "confirm_launch_after" in rec else f"{kind}:agent_running"
        it.finish("waiting", reason, job=rec.get("job_name"))
        return None
    if rec.get("state") == "launched":
        if codegate.ccfg(P.cfg).get({"S4c": "daily_new_runnability", "S5G": "daily_new_authoring"}[kind]) is not None:
            with _agent_slot_lock(P):
                _agent_admit(P, it, kind)       # idempotent: a crash between "launched" and the admission line
        rec = codeagent.poll_agent(P.cfg, it, kind, P.ledger)
        if rec and rec.get("state") == "remote_unknown":
            it.finish("parked", f"remote_unknown: {rec['job_name']}")
            return None
        if rec and rec.get("not_started"):
            with _agent_slot_lock(P):
                _withdraw_admission(P, it, kind, job=rec["job_name"], why="not_launched")
            _record_nostart(it, kind, rec["job_name"])
            return _launch_failed(it, kind)
        if rec is None or rec.get("state") != "finished":
            reason = "launch_grace" if "confirm_launch_after" in (rec or {}) else f"{kind}:agent_running"
            if it.state.get("status") != "waiting" or it.state.get("reason") != reason:
                it.finish("waiting", reason, job=(rec or {}).get("job_name"))
            return None
    if rec is not None and _account_refusal(P, it, kind, rec):
        from .calib import preflight_wait
        it.finish("waiting", preflight_wait(P.cfg, rec) or "relay_down: preflight refused", job=rec.get("job_name"))
        return None
    return rec


def _launch_admitted_agent(P, it, kind, conf, est_usd, checked_day, extra=None, started=None):
    """Called under the admission lock, including the launch-intent write and any rollback."""
    from . import codeagent
    from .budget import BudgetStop

    def record_intent(rec):
        day = _cst_day(rec["launch_attempted"])
        if day != checked_day:
            # Preparation may span local midnight while we hold the admission lock.
            _withdraw_admission(P, it, kind, job=rec["job_name"], why="unstarted_day_rollover")
            why = _daily_paper_cap(P, it, kind, day)
            if why:
                P.ledger.cancel_unstarted(rec)
                rec.pop("launch_attempted", None)  # admission refused before tmux
                rec.update(state="cancelled_unstarted", ledger_call=None)
                write_json(it.p(kind, "run.json"), rec, pool_index=it.pool_index)
                raise BudgetStop(why.removeprefix("budget:"))
        _agent_admit(P, it, kind)

    try:
        rec = codeagent.launch_agent(P.cfg, it, kind, conf, P.ledger, est_usd, extra=extra,
                                     on_launch_intent=record_intent, started=started)
    except BudgetStop as exc:
        if exc.cancelled_unstarted:
            _withdraw_admission(P, it, kind, job=conf["job_name"], why="budget_refused")
        raise
    if rec.get("not_started"):
        _withdraw_admission(P, it, kind, job=conf["job_name"], why="not_launched")
    elif rec["state"] in ("launched", "remote_unknown"):
        _agent_admit(P, it, kind)  # backfill a recovered launch
    return rec


def _settle_orphans(P, recp, rec, note: str) -> None:
    """Close ledger rows of reservations a diversity park released (run.json is back at intent).  Idempotent: the
    row id leaves orphan_calls only after its settle committed; settling a closed row again is harmless.
    cost_kind diversity_parked = no model call was made (excluded from the call-count caps)."""
    for call in list(rec.get("orphan_calls") or []):
        P.ledger.settle(call, 0., status="error", kind="diversity_parked", note=note[:300])
        rec["orphan_calls"].remove(call)
        write_json(recp, rec, pool_index=P.cfg["run"].get("pool_index", False))


def relay_waiting(cfg: dict, it) -> bool:
    """A waiting S4c / S5G item whose last job the relay refused less than calib.preflight_retry_s ago: there is
    nothing to poll (pipeline.run skips it so it never takes a scheduling step)."""
    from .calib import preflight_wait
    st = it.state.get("stage")
    if st not in ("S4c", "S5G") or not str(it.state.get("reason") or "").startswith("relay_down"):
        return False
    return bool(preflight_wait(cfg, read_json(it.p(st, "run.json"), None)))


def _nostart(it, kind: str) -> list[str]:
    """Jobs of this stage that are known never to have started (relay preflight refused / tmux failed), by name."""
    return list(((it.state.get("agent_nostart") or {}).get(kind)) or [])


def _record_nostart(it, kind: str, job: str | None, save: bool = True) -> None:
    if job and job not in _nostart(it, kind):
        it.state.setdefault("agent_nostart", {}).setdefault(kind, []).append(job)
    if save:
        it.save()


def _none_started(it, kind: str) -> bool:
    """Every job number this paper was given for `kind` is a job known never to have started.  A number without
    such evidence (a job that ran, a record from before this rule, a crash between numbering and launch) counts as
    started: the paper keeps its daily admission (the conservative side of the cap)."""
    n = int((it.state.get("attempts") or {}).get(f"{kind}:job", 0))
    ns = set(_nostart(it, kind))
    return all(f"tbsgen-{it.item_id}-{kind.lower()}{k}" in ns for k in range(1, n + 1))


def _account_refusal(P, it, kind: str, rec: dict) -> bool:
    """A finished job of `kind` that the model relay refused at its preflight (explicit evidence in its own
    launcher log, no Harbor job): nothing ran, so it is not an infra failure of the paper -- no <kind>:infra retry,
    no authoring_max_jobs job, no daily admission while none of the paper's jobs started, 0 USD / 0 s.  Every step
    is idempotent and the whole accounting is re-checked on each call, so a crash (or another process) between any
    two steps is completed by the next step instead of being counted as an infra failure.  True = refused (the
    caller waits calib.preflight_retry_s; the next launch is a fresh job)."""
    if rec.get("state") != "finished" or not _failed_before_harbor(rec):
        return False
    job = rec.get("job_name")
    with _agent_slot_lock(P):
        if not rec.get("preflight_refused"):
            rec.update(preflight_refused=True, refused_ts=time.time(), retry=True, not_started=True)
            write_json(it.p(kind, "run.json"), rec, pool_index=it.pool_index)
        if rec.get("ledger_call"):              # idempotent: the refused reservation is no call (budget call caps)
            P.ledger.settle(rec["ledger_call"], 0.0, status="error", kind="relay_refused",
                            note="relay preflight refused: no Harbor job, no model call")
        first = job not in _nostart(it, kind)
        _record_nostart(it, kind, job, save=False)
        if _none_started(it, kind):
            _withdraw_admission(P, it, kind)        # no job of this paper started: give the daily slot back
        it.save()                               # last: a crash before it redoes the (idempotent) steps above
    if first:
        P.store.event("relay_preflight_refused", item=it.item_id, stage=kind, job=job)
    return True


def s4c(P, it):
    """Serialised per item like s5g: two processes stepping the same paper (run + a second run / watch) never poll,
    account and relaunch its job at the same time."""
    from .stages_b import item_lock
    with item_lock(it):
        it.load()
        if it.state.get("stage") != "S4c" or it.state.get("status") not in ("active", "waiting"):
            return None
        if _observe_remote_agent(P, it, "S4c"):
            return None
        return _s4c(P, it)


def _record_infra_signature(P, it, stage, rec):
    """Count consecutive identical error signatures for one item+stage; park when deterministic and repeated.

    Returns the park reason or None.  Stored on state.infra_signatures ({stage: {last, count}}) so a resumed
    step sees the same count; the signature never contains job ids, paths or numbers."""
    if not rec.get("error_signature"):
        return None
    verdict = failclass.Verdict(kind=rec.get("failure_class") or failclass.MODEL_FAILED,
                                signature=rec["error_signature"], short=rec.get("error_signature_short") or "sig")
    sigs = it.state.setdefault("infra_signatures", {}).setdefault(stage, {})
    if sigs.get("last") == verdict.signature:
        sigs["count"] = int(sigs.get("count") or 0) + 1
    else:
        sigs.update(last=verdict.signature, count=1)
    repeat = failclass.repeat_limit(verdict.signature, P.cfg["code"])
    if failclass.repeat_is_deterministic(verdict) and sigs["count"] >= repeat:
        it.save()
        P.store.event("agent_infra_repeat", item=it.item_id, stage=stage, job=rec.get("job_name"),
                      signature=verdict.signature, failure_class=verdict.kind)
        return f"infra_repeat:{verdict.short}"
    return None


def _no_model_limit(P, it, stage):
    used = len(_nostart(it, stage)) - it.state.get("s5g_no_model_offset", 0)
    return stage == "S5G" and used >= int(P.cfg["code"].get("no_model_retry_limit", 6))


def _retry_agent_infra(P, it, stage, rec):
    """Retry a stage job whose agent or launcher failed before it delivered: at most twice for transient agent errors
    (API, timeout, non-zero exit), once for launcher_failed / no_result. A job that delivered complete outputs is used
    as is even if the agent ended with an error.

    failclass: a job that provably made no model call does not count as an infra attempt -- it is retried after
    code.infra_backoff_s.  The same error signature code.infra_repeat_park times in a row (deterministic failures
    only; model failures keep their old budget) parks the item as ``infra_repeat:<signature>``.  Returns
    ("retry"|"park"|"", reason)."""
    outcome = rec.get("outcome")
    if outcome not in ("agent_error", "launcher_failed", "no_result"):
        return "", ""
    verdict = failclass.classify(rec.get("job_dir"), rec)
    rec["failure_class"], rec["error_signature"] = verdict.kind, verdict.signature
    rec["error_signature_short"] = verdict.short
    write_json(it.p(stage, "run.json"), rec, pool_index=it.pool_index)
    if verdict.kind == failclass.NO_MODEL_CALL:
        _record_nostart(it, stage, rec.get("job_name"))
    parked = _record_infra_signature(P, it, stage, rec)
    if parked:
        return "park", parked
    counter = f"{stage}:infra"
    if verdict.kind == failclass.NO_MODEL_CALL:
        if _no_model_limit(P, it, stage):
            return "park", "s5g_no_model_retry_limit"
        # A pre-model failure uses no paid attempt. Bound retries separately and back off before relaunch.
        backoff = float(P.cfg["code"].get("infra_backoff_s") or 600)
        it.state["infra_backoff_until"] = time.time() + backoff
        it.state.pop("last_agent_infra_job", None)
    else:
        # A resumed step can see the same finished job after the counter was saved.
        if it.state.get("last_agent_infra_job") != rec["job_name"]:
            it.state["last_agent_infra_job"] = rec["job_name"]
            it.bump(counter)
        limit = 2 if outcome == "agent_error" else 1
        if it.state.get("attempts", {}).get(counter, 0) > limit:
            return "", ""
    rec["retry"] = True
    write_json(it.p(stage, "run.json"), rec, pool_index=it.pool_index)
    it.save()
    P.store.event("agent_infra_retry", item=it.item_id, stage=stage, job=rec.get("job_name"),
                  failure_class=verdict.kind, signature=verdict.signature, backoff=verdict.kind == failclass.NO_MODEL_CALL)
    return "retry", verdict.short


def _s4c(P, it):
    """Runnability gate: a Claude Code agent installs and runs the authors' code once on the build host."""
    from . import codeagent
    from .prompts_code import S4C_RUNNABILITY
    c = codegate.ccfg(P.cfg)
    tmo = float(c.get("runnability_timeout_s", 3600))
    rec = _agent_stage(P, it, "S4c", S4C_RUNNABILITY.format(item=it.item_id, minutes=int(tmo // 60)),
                       codeagent.agent_output_files("S4c"), tmo, c.get("runnability_max_usd", 8.0),
                       float(c.get("runnability_est_usd", 6.0)), with_contract=False)
    if rec is None:
        return
    out = codeagent.deliverable(rec)
    res = None
    if out:
        for f in ("runnability.json", "HOWTO.md", "setup.sh"):
            body = codeagent.safe_read(out / f, root=Path(rec["trial"]))
            if body is not None:
                it.p("S4c", f).write_text(body)
        try:
            res = json.loads(codeagent.safe_read(out / "runnability.json", root=Path(rec["trial"])) or "null")
        except ValueError:
            res = None
    receipts = []
    if out:
        receipts = codeagent.run_receipts(out)
        write_json(it.p("S4c", "receipts.json"), receipts)
    if isinstance(res, dict) and res.get("runnable") is True:
        # a runnable verdict needs: reason "ok", the how-to, a verifier pass and a wrapper receipt with exit code 0
        # whose command is the reported entry (and its log)
        ok_runs = [r for r in receipts if r.get("rc") == 0 and str(r.get("cmd", "")).strip() ==
                   str(res.get("entry", "")).strip() and out and codeagent.safe_log_tail(out / str(r.get("log", "")),
                                                                                    root=out) is not None]
        bad = [k for k, ok in (("reason", res.get("reason") == "ok"), ("entry", bool(str(res.get("entry", "")).strip())),
                               ("HOWTO.md", it.p("S4c", "HOWTO.md").exists()), ("reward", rec.get("reward") == 1),
                               ("receipt", bool(ok_runs))) if not ok]
        if bad:
            res = dict(res, runnable=False, reason="invalid_result", invalid=bad)
        else:
            it.p("S4c", "run.log").write_text(codeagent.safe_log_tail(out / str(ok_runs[-1]["log"]), root=out) or "")
    elif isinstance(res, dict) and not isinstance(res.get("runnable"), bool):
        res = dict(res, runnable=False, reason="invalid_result", invalid=["runnable"])
    write_json(it.p("S4c_runnability.json"), dict(job=rec.get("job_name"), outcome=rec.get("outcome"),
                                                  exception=rec.get("exception"), cost_usd=rec.get("cost_usd"),
                                                  minutes=rec.get("minutes"), result=res))
    if not isinstance(res, dict) or (rec.get("outcome") == "agent_error" and res.get("reason") == "invalid_result"):
        # No verdict, or the agent failed (API error, timeout) before it could back its verdict with evidence.
        act, why = _retry_agent_infra(P, it, "S4c", rec)
        if act == "park":
            return it.finish("parked", why)
        if act == "retry":
            return it.goto("S4c", "runnability job infra failure: retry")
        if not isinstance(res, dict):
            return it.finish("dropped", "code_runnability_agent_failed")
    if res.get("runnable") is not True:
        why = str(res.get("reason") or "other")
        reason = {"needs_gpu": "code_needs_gpu", "needs_commercial_license": "code_needs_commercial_license",
                  "needs_mathematica": "code_needs_commercial_license",
                  "matlab_octave_incompatible": "code_matlab_octave_incompatible"}.get(why, "code_not_runnable")
        return it.finish("dropped", reason, detail=why)
    if c.get("image_lint_contract", False):
        setup = codeagent.safe_read(out / "setup.sh", root=Path(rec["trial"]))
        receipt = {"trial": rec["trial"], "sha256": hashlib.sha256(setup.encode()).hexdigest()} if setup is not None else {}
        write_json(it.p("S4c", "accepted_setup.json"), receipt)
    it.advance("S4c", "S5G" if codegate.ccfg(P.cfg).get("authoring", "agent") == "agent" else "S5",
               language=res.get("language"), seconds=res.get("seconds"))


def _launch_failed(it, kind):
    """A launch that failed: paused for the operator; in a hardening round the hardened version is given up instead
    (dropped -> harden_revert puts the previous version back; an infra revert does not use up a round, and
    harden_max_attempts bounds the retries)."""
    if kind == "S5G" and it.state.get("harden_active"):
        return it.finish("dropped", f"code:{kind}:launch_failed")
    it.finish("paused", f"code:{kind}:launch_failed", paused_stage=kind)
    return None


def _minimal_graph_repair(before, after, errors):
    """Preserve existing ordered entries and allow only changes needed by a reported defect."""
    nodes = before.get("nodes")
    fixed = after.get("nodes") or []
    ids = [n["id"] for n in fixed]
    if isinstance(nodes, list):
        seen = set()
        if len(fixed) < len(nodes):
            return False
        original_ids = {n["id"] for n in nodes if isinstance(n, dict) and isinstance(n.get("id"), str)}
        additions = []
        pos = 0
        for old in nodes:
            while (pos < len(fixed) and isinstance(old, dict) and isinstance(old.get("id"), str)
                   and old["id"] not in seen and fixed[pos]["id"] not in original_ids):
                additions.append(pos)
                pos += 1
            if pos == len(fixed):
                return False
            new = fixed[pos]
            pos += 1
            if not isinstance(old, dict):
                continue
            old_id = old.get("id")
            if isinstance(old_id, str) and old_id not in seen:
                if old != new:
                    return False
                seen.add(old_id)
            elif {k: v for k, v in old.items() if k != "id"} != {k: v for k, v in new.items() if k != "id"}:
                return False
        required = [("kind", "deliverable", "no deliverable node"),
                    ("provision", "hidden_truth", "no hidden_truth node"),
                    ("kind", "shift", "PROG needs a shift node")]
        for i in additions + list(range(pos, len(fixed))):
            others = fixed[:i] + fixed[i+1:]
            if not any(error in errors and fixed[i].get(k) == v and not any(n.get(k) == v for n in others)
                       for k, v, error in required):
                return False
    elif nodes != fixed:
        referenced = {x for edge in (before.get("edges") or []) if isinstance(edge, list)
                      for x in edge if isinstance(x, str)}
        referenced.update(x for k in ("mid_drop", "naive_drop") for x in (before.get(k) or [])
                          if isinstance(x, str))
        for n in fixed:
            if n["id"] not in referenced and not any(
                n.get(k) == value and sum(o.get(k) == value for o in fixed) == 1
                for k, value in (("kind", "deliverable"), ("provision", "hidden_truth"), ("kind", "shift"))
            ):
                return False
    edges = before.get("edges")
    if not isinstance(edges, list) and edges != after.get("edges") and after.get("edges"):
        return False
    if isinstance(edges, list) and edges != after.get("edges"):
        # A malformed edge can be removed or corrected in place. Preserve each valid endpoint.
        corrected = iter(after.get("edges") or [])
        edge = next(corrected, None)
        for old in edges:
            valid = isinstance(old, list) and len(old) == 2 and all(x in ids for x in old)
            if valid and old != edge:
                return False
            if valid or (edge and isinstance(old, list) and len(old) == 2 and
                         all(x not in ids or x == y for x, y in zip(old, edge))):
                edge = next(corrected, None)
        if edge is not None:
            return False
    mid = before.get("mid_drop")
    if isinstance(mid, list) and mid != after.get("mid_drop"):
        eligible = {n["id"] for n in fixed if n.get("kind") == "compute" or n.get("provision") == "derive"}
        usable = [x for x in mid if isinstance(x, str) and x in eligible]
        if usable and after["mid_drop"][0] not in usable:
            return False
    old = before.get("naive_drop")
    if isinstance(old, list) and old != after.get("naive_drop"):
        keep = [x for x in old if x in ids]
        new = after["naive_drop"]
        if not all(x in new for x in keep) or len(new) > max(2, len(set(keep + after["mid_drop"]))):
            return False
    return True


def _durable_repair_record(path, record):
    # Persist both the contents and the atomic rename before crossing a send/replay boundary.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as handle:
        json.dump(record, handle)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class RepairUnavailable(Exception):
    """This job has consumed its repair or its saved response no longer applies."""


def _discard_repair(path):
    if not path.name.endswith(".discarded.json"):
        path.rename(path.with_suffix(".discarded.json"))


def _repair_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _repair_response(P, it, role, stage, name, identity, prompt, max_tokens, *,
                     fallback_job: tuple[str, float] | None = None):
    key = _repair_key(identity)
    path = it.p(f"{name}-{key}.json")
    ledger_key = json.dumps([it.item_id, name, key])
    attempt = read_json(path, {}) or {}
    if not isinstance(attempt, dict):
        raise RepairUnavailable("invalid repair journal")
    state = attempt.get("state")
    if state is None and "response" in attempt:  # durable response from the previous journal format
        state = "response"
    if attempt and (attempt.get("identity") != identity or attempt.get("attempt_key", key) != key):
        raise RepairUnavailable("repair_inputs_changed:journal identity")
    if state in ("response", "installed"):
        try:
            return ModelResult(**attempt["response"])
        except (KeyError, TypeError) as exc:
            raise RepairUnavailable("invalid saved response") from exc
    def job_key(ident):
        # the authoring job name when known; otherwise the normalized trial path (the two stages' writers can
        # spell the same trial path differently, e.g. with a trailing slash)
        if ident.get("job"):
            return ("job", str(ident["job"]))
        if ident.get("trial"):
            return ("trial", os.path.normpath(str(ident["trial"])))
        return ("unnamed",)          # no job record: every unnamed attempt of this item counts as the same job
    
    # Optional repair stages share one purchase per authoring job. A reserved journal alone is
    # only intent: the process may have stopped before ledger admission.
    for journal, ledger_stage in (("S5G_spec_repair", "S5G"), ("S5G_difficulty_repair", "S5G"),
                                  ("S6I_lint_repair", "S8"), ("S6I_build_repair", "S8")):
        for other in it.dir.glob(f"{journal}-*.json"):
            prior = read_json(other)
            if not isinstance(prior, dict) or not isinstance(prior.get("identity"), dict):
                raise RepairUnavailable("unreadable repair journal")
            previous = prior["identity"]
            # one purchase per authoring job across both stages; a name on only one side is treated as the same
            # job when the normalized trial paths agree, and an unnamed record matches any record of this item
            a, b = job_key(previous), job_key(identity)
            if a[0] == "unnamed" or b[0] == "unnamed":
                same = True
            elif previous.get("job") and identity.get("job"):
                same = previous["job"] == identity["job"]
            else:
                same = (bool(previous.get("trial") and identity.get("trial")) and
                        os.path.normpath(str(previous["trial"])) == os.path.normpath(str(identity["trial"])))
            if not same:
                continue
            old_key = json.dumps([it.item_id, journal, _repair_key(previous)])
            if (P.ledger.repair_was_sent(old_key, it.item_id, ledger_stage, prior.get("call_id"))
                    or prior.get("state") != "reserved"):
                raise RepairUnavailable("job repair consumed")
    if getattr(P, "stopped_models", None):
        alias = resolve_role(P.cfg, role)
        client = P._clients.get(role) or P._clients.get(alias)
        if alias in P.stopped_models or getattr(client, "name", alias) in P.stopped_models:
            raise RepairUnavailable("repair model stopped")
    if stage == "S5G":
        attempt["before"] = {rel: _file_hash(it.p(rel)) for rel in ("_spec/spec.json", "_spec/depgraph.json")}
    attempt.update(identity=identity, attempt_key=key, state="reserved")
    _durable_repair_record(path, attempt)

    try:
        try:
            client = P.client(role)
        except (KeyError, ValueError) as exc:
            raise ModelError("config", f"invalid {role} repair client: {exc}") from exc
        if client is None:
            raise ModelError("config", f"missing {role} repair client")
        response = client.chat(SYSTEM, prompt, stage=stage, item=it.item_id, max_tokens=max_tokens,
                               effort="low", require_price=True, retry_thinking=False,
                               reservation_key=ledger_key, optional_repair=True, keep_unknown_estimate=True,
                               fallback_job=fallback_job)
    except (BudgetStop, ModelError) as exc:
        raise RepairUnavailable(str(exc)) from exc
    attempt["state"] = "response"
    attempt["response"] = {k: getattr(response, k) for k in ("text", "model", "usage", "usd", "stop_reason")}
    _durable_repair_record(path, attempt)
    save_raw(it, name, response)
    return response


def _repair_authored_spec(P, it, spec: dict, errs: list[str], out: Path, rec: dict,
                          version: str, images: bool, authored: bool):
    """Single low-effort fallback call to fix schema-only spec.json errors after a finished S5G job, instead of
    dropping a $7+ authoring run.  Returns `(repaired_spec, [])` on success, else `None` (caller keeps original
    errors and drops as `spec_invalid`)."""
    from . import codeagent
    # Only repair validator messages with an unambiguous location.
    paths = set()
    for error in errs:
        if error.startswith(("depgraph node", "depgraph.nodes", "no deliverable node", "no hidden_truth node",
                             "PROG needs a shift node")):
            paths.add("nodes")
        elif error.startswith(("bad edge ", "depgraph.edges")):
            paths.add("edges")
        elif error.startswith(("mid_drop ", "depgraph.mid_drop")):
            paths.add("mid_drop")
        elif error.startswith(("naive_drop ", "depgraph.naive_drop")):
            paths.add("naive_drop")
        else:
            return None
    if not isinstance(spec, dict) or not isinstance(spec.get("depgraph"), dict):
        return None

    def unaffected(obj):
        graph = {k: v for k, v in obj["depgraph"].items() if k not in paths}
        return json.dumps(dict(obj, depgraph=graph), sort_keys=True)

    root = Path(rec["trial"]) if rec.get("trial") else out
    source = out / "_spec/spec.json"
    if source.is_file():
        if not codeagent._inside(root, source) or source.stat().st_size > 2_000_000:
            return None
        fingerprint = hashlib.sha256(source.read_bytes())
    else:
        fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    identity = dict(job=rec.get("job_name"), trial=str(root), original_sha256=fingerprint.hexdigest(),
                    contract_version=version, images=images, authored=authored)
    receipt = it.p("S5G_spec_repair.json")
    saved = read_json(receipt, {}) or {}
    def acceptable(cand):
        return (isinstance(cand, dict) and isinstance(cand.get("depgraph"), dict)
                and unaffected(cand) == unaffected(spec) and not validate_spec(cand, P.cfg)
                and _minimal_graph_repair(spec["depgraph"], cand["depgraph"], errs))
    path = it.p(f"S5G_spec_repair-{_repair_key(identity)}.json")
    if (saved.get("identity") == identity and not path.with_suffix(".discarded.json").exists()
            and acceptable(saved.get("spec"))):
        attempt = read_json(path, {})
        for rel, change in attempt.get("files", {}).items():
            if _file_hash(it.p(rel)) not in (change["before"], change["after"]):
                raise RepairUnavailable("repair_inputs_changed:spec installation")
        return saved["spec"], []
    ins = (codeagent.safe_read(out / "task" / "instruction.md", root=root) or "")[:4000]
    df = (codeagent.safe_read(out / "task" / "environment" / "Dockerfile", root=root) or "")[:2000] if authored else ""
    prompt = (
        "An authoring agent finished writing a benchmark task, but `_spec/spec.json` failed schema validation.\n"
        f"Validation errors:\n{json.dumps(errs, indent=1)}\n\n"
        f"Current spec.json:\n{json.dumps(spec, indent=1)}\n\n"
        f"Task instruction excerpt:\n{ins}\n"
        + (f"\nDockerfile excerpt:\n{df}\n" if df else "")
        + "\nFix ONLY the validation errors above while preserving all existing valid fields (title, domain, field, "
          "form, metrics, method_names, public_files, hidden_files, truth_files, generator_assumptions, data_formats, "
          "image, etc.). For depgraph: ensure valid node objects with unique string ids, at least one node with "
          "kind=\"deliverable\", at least one with provision=\"hidden_truth\", for PROG at least one with kind=\"shift\", "
          "edges only between existing node ids, mid_drop=[one derive/compute node id], naive_drop=[>=2 node ids "
          "including mid_drop]. For image: base must be a pinned tag/digest matching Dockerfile FROM, packages bare "
          "Python import names, notes a string.\n"
          "Return ONLY ONE corrected JSON object."
    )
    r = _repair_response(P, it, "spec", "S5G", "S5G_spec_repair", identity, prompt, 8000)
    try:
        cand = extract_json(r.text)
    except (ValueError, TypeError) as exc:
        write_json(it.p("S5G_spec_repair.json"), dict(ok=False, orig_errors=errs, error=f"{type(exc).__name__}: {exc}"[:300]))
        return None
    if not isinstance(cand, dict):
        write_json(it.p("S5G_spec_repair.json"), dict(ok=False, orig_errors=errs, error="not a JSON object"))
        return None
    if not isinstance(cand.get("depgraph"), dict) or unaffected(cand) != unaffected(spec):
        return None
    prepare_authored_spec(cand, version, images, authored)
    new_errs = validate_spec(cand, P.cfg)
    if new_errs or not acceptable(cand):
        write_json(receipt, dict(ok=False, orig_errors=errs, remaining_errors=new_errs, usd=r.usd, model=r.model))
        return None
    attempt = read_json(path)
    spec_receipt = dict(ok=True, identity=identity, spec=cand, orig_errors=errs, usd=r.usd, model=r.model)
    outputs = {"_spec/spec.json": cand, "_spec/depgraph.json": cand["depgraph"]}
    changes = {rel: dict(before=attempt.get("before", {}).get(rel),
                         after=hashlib.sha256(json.dumps(obj, indent=1, ensure_ascii=False).encode()).hexdigest())
               for rel, obj in outputs.items()}
    attempt["files"] = changes
    _durable_repair_record(path, attempt)
    for rel, change in changes.items():
        if _file_hash(it.p(rel)) not in (change["before"], change["after"]):
            raise RepairUnavailable("repair_inputs_changed:spec installation")
    _durable_repair_record(receipt, spec_receipt)
    P.store.event("s5g_spec_repaired", item=it.item_id, orig_errors=errs[:5], usd=r.usd)
    return cand, []


def _s5g_fallback_reservation(P, it) -> tuple[str, float] | None:
    """Compute the exact (model, est_usd) reservation that a fallback S5G re-authoring job would require in
    `_agent_stage`, or None when no fallback S5G re-author is available.  Passing this as `fallback_job` to an
    optional repair guarantees the repair cannot consume shared caps (item_usd_cap, run_usd_total, daily) needed
    by the fallback S5G job."""
    if not _can_reauthor(P, it):
        return None
    from . import codeagent, difficulty
    from .budget import item_usd_left
    c = codegate.ccfg(P.cfg)
    d = difficulty.dcfg(P.cfg)
    charges = dict(read_json(it.p("S5G", "spent.json"), {}) or {})
    rec = read_json(it.p("S5G", "run.json"), None) or {}
    if rec.get("job_name") and rec["job_name"] not in charges and rec.get("launch_attempted"):
        b = rec.get("budget") or {}
        usd = rec.get("cost_usd")
        charges[rec["job_name"]] = dict(
            usd=float(usd) if usd is not None else float(b.get("max_usd") or c.get("authoring_max_usd", 20.0) or 0.0),
            sec=60.0 * float(rec["minutes"]) if rec.get("minutes") is not None else 0.0,
        )
    spent = dict(usd=sum(float(v.get("usd") or 0.0) for v in charges.values()),
                 sec=sum(float(v.get("sec") or 0.0) for v in charges.values()))
    timeout_s = float(c.get("authoring_timeout_s", 7200))
    max_usd = c.get("authoring_max_usd", 20.0)
    est_usd = float(c.get("authoring_est_usd", 15.0))
    if it.state.get("harden_active"):
        base = it.state.get("harden_base") or {}
        if base.get("round") == int(it.state.get("harden_round", 0) or 0):
            spent = dict(usd=spent["usd"] - float(base.get("usd", 0.0)),
                         sec=spent["sec"] - float(base.get("sec", 0.0)))
            ht, hu = d.get("harden_authoring_timeout_s"), d.get("harden_authoring_max_usd")
            if ht is not None:
                timeout_s = float(ht)
            if hu is not None:
                max_usd = hu
    left_s = timeout_s - spent["sec"]
    s5g_left = None if max_usd is None else float(max_usd) - spent["usd"]
    left_usd = s5g_left
    floor = (600.0, 1.0) if spent["sec"] or spent["usd"] else (1.0, 0.01)
    cap_left = item_usd_left(P.ledger, P.cfg, it.item_id) if "S5G" in \
        (P.cfg["budget"].get("item_usd_cap_stages") or []) else None
    if cap_left is not None:
        left_usd = cap_left if left_usd is None else min(left_usd, cap_left)
        floor = (floor[0], max(floor[1], 1.0))
    if left_s < floor[0] or (left_usd is not None and left_usd < floor[1]):
        return None
    if cap_left is not None and (s5g_left is None or cap_left <= s5g_left):
        # When item_usd_cap is the binding cap on S5G, the fallback job shrinks its reservation to the remaining
        # cap_left after the repair, so it only requires >= floor[1] ($1.00) left under item_usd_cap.
        reserve_est = float(floor[1])
    elif cap_left is not None and s5g_left is not None:
        # With an item_usd_cap in force and s5g_left < cap_left, _agent_stage reserves the full s5g_left (line 761).
        reserve_est = max(float(s5g_left), float(floor[1]))
    else:
        reserve_est = min(est_usd, s5g_left) if s5g_left is not None else est_usd
        reserve_est = max(float(reserve_est), float(floor[1]))
    return (codeagent.stage_model(P.cfg, "S5G"), reserve_est)


def _repair_difficulty_design(P, it, design, derrs: list[str], prof: dict, spec: dict, hround: int,
                              out: Path, rec: dict):
    """Single low-effort fallback call to fix schema/field errors in _spec/difficulty_design.json after a finished
    S5G job, instead of discarding a $6+ authoring run and re-authoring from scratch."""
    from . import codeagent, difficulty
    root = Path(rec["trial"]) if rec.get("trial") else out
    source = out / "_spec" / difficulty.DESIGN_FILE
    if source.is_file():
        if not codeagent._inside(root, source) or source.stat().st_size > 1_000_000:
            return None
        fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    else:
        fingerprint = hashlib.sha256(json.dumps(design, sort_keys=True, default=str).encode()).hexdigest()
    identity = dict(job=rec.get("job_name"), trial=str(root), original_sha256=fingerprint,
                    profile_id=prof["id"], profile_sha=prof["sha"], harden_round=hround)
    receipt = it.p("S5G_difficulty_repair.json")
    saved = read_json(receipt, {}) or {}
    path = it.p(f"S5G_difficulty_repair-{_repair_key(identity)}.json")
    if (saved.get("identity") == identity and not path.with_suffix(".discarded.json").exists()
            and isinstance(saved.get("design"), dict)
            and not difficulty.validate_design(saved["design"], prof, spec, hround)):
        return saved["design"], []
    ins = (codeagent.safe_read(out / "task" / "instruction.md", root=root) or "")[:3500]
    rep = (codeagent.safe_read(out / "report.md", root=root) or "")[:3500]
    ac = (codeagent.safe_read(out / "_spec" / "author_code.json", root=root) or "")[:2000]
    pref = prof.get("preferred") or []
    prompt = (
        "An authoring agent finished writing a benchmark task, but `_spec/difficulty_design.json` failed validation.\n"
        f"Validation errors:\n{json.dumps(derrs, indent=1)}\n\n"
        f"Current difficulty_design.json:\n{json.dumps(design, indent=1, ensure_ascii=False)}\n\n"
        f"Required profile id: {prof['id']!r}\n"
        f"Allowed weakness_ids: {json.dumps(prof['ids'])}\n"
        + (f"Preferred weakness_ids (required in hardening rounds): {json.dumps(pref)}\n" if pref else "")
        + f"Harden round: {hround}\n"
        f"Scored spec metrics: {json.dumps([m.get('name') for m in (spec.get('metrics') or []) if isinstance(m, dict)])}\n\n"
        f"Weakness profile excerpt:\n{prof['text'][:4000]}\n\n"
        f"Task instruction excerpt:\n{ins}\n\n"
        f"Author report excerpt:\n{rep}\n\n"
        f"author_code.json excerpt:\n{ac}\n\n"
        "Fix ONLY `_spec/difficulty_design.json` so it satisfies the schema:\n"
        '  {"profile": "<profile id>",\n'
        '   "levers": [{"weakness_id": "<valid id>", "lever": "...", "paper_evidence": "...",\n'
        '               "code_evidence": "...", "why_naive_fails": "...", "why_mid_fails": "...",\n'
        '               "reference_handles": "...", "metrics": ["<scored metric name>"]}],\n'
        '   "artificial_difficulty_check": "..."'
        + (',\n   "hardening": {"round": ' + str(hround) + ', "changes": "...", "why_previous_solution_fails_now": "..."}'
           if hround else '')
        + "}\n"
        "Use 1-3 levers grounded strictly in the existing task, paper, and code above. Return ONLY ONE valid JSON object."
    )
    fallback = _s5g_fallback_reservation(P, it)
    r = _repair_response(P, it, "spec", "S5G", "S5G_difficulty_repair", identity, prompt, 3000,
                         fallback_job=fallback)
    try:
        cand = extract_json(r.text)
    except (ValueError, TypeError) as exc:
        write_json(receipt, dict(ok=False, orig_errors=derrs, error=f"{type(exc).__name__}: {exc}"[:300]))
        return None
    new_errs = difficulty.validate_design(cand, prof, spec, hround)
    if new_errs:
        write_json(receipt, dict(ok=False, orig_errors=derrs, remaining_errors=new_errs, usd=r.usd, model=r.model))
        return None
    diff_receipt = dict(ok=True, identity=identity, design=cand, orig_errors=derrs, usd=r.usd, model=r.model)
    _durable_repair_record(receipt, diff_receipt)
    attempt = read_json(path)
    if attempt:
        attempt["state"] = "installed"
        _durable_repair_record(path, attempt)
    P.store.event("s5g_difficulty_design_repaired", item=it.item_id, orig_errors=derrs[:5], usd=r.usd)
    return cand, []


def s5g(P, it):
    """Serialised per item (`run` and `calib watch` may both step it): the job number, inputs, launch and the
    acceptance of the result happen under the item lock, on a freshly loaded state."""
    from .stages_b import item_lock
    with item_lock(it):
        it.load()
        if it.state.get("stage") != "S5G" or it.state.get("status") not in ("active", "waiting"):
            return None
        if _observe_remote_agent(P, it, "S5G"):
            return None
        return _s5g(P, it)


def _s5g(P, it):
    """Task authoring by a Claude Code agent on the build host (replaces S5 + S6A; same artefacts).  With a
    weakness profile (difficulty.profile_path) the agent also targets 1-3 of the student's weak points that the
    paper really supports and records them in _spec/difficulty_design.json; in a hardening round (difficulty.py)
    it gets the previous version and the student's passing-run summary and makes the task harder."""
    from . import codeagent, difficulty
    from .prompts_code import (LEGACY_AUTHOR, S5G_AUTHOR, S5G_DIFFICULTY, S5G_HARDEN, S5G_HARDEN_PREFERRED,
                               S5G_PREFERRED, S5G_VARIANT)
    c = codegate.ccfg(P.cfg)
    d = difficulty.dcfg(P.cfg)
    tmo = float(c.get("authoring_timeout_s", 7200))
    lo, hi = P.cfg["spec"].get("expert_hours", [2, 6])
    try:
        prof = difficulty.load_profile(P.cfg)
    except (OSError, ValueError) as e:
        return it.finish("paused", f"code:config:difficulty_profile:{type(e).__name__}", paused_stage="S5G")
    hround = int(it.state.get("harden_round", 0)) if it.state.get("harden_active") else 0
    hkind = difficulty.round_kind(it) if hround else None
    images = taskimage.author_images(P.cfg, it.state)
    prompt = S5G_AUTHOR if images else LEGACY_AUTHOR
    if images and c.get("context_hygiene", False):
        from .prompts_code import CONTEXT_HYGIENE
        prompt += CONTEXT_HYGIENE
    if images and c.get("image_lint_contract", False):
        from .prompts_code import IMAGE_LINT_SECTION
        prompt += IMAGE_LINT_SECTION
    if c.get("frontier_authoring", False):
        from .prompts_code import FRONTIER_AUTHORING
        prompt += FRONTIER_AUTHORING
    if c.get("empirical_holdout", False):
        from .prompts_code import FRONTIER_EMPIRICAL_HOLDOUT
        prompt += FRONTIER_EMPIRICAL_HOLDOUT
    instruction = prompt.format(item=it.item_id, minutes=int(tmo // 60), forms=P.cfg["spec"]["allowed_forms"],
                                    hours_lo=lo, hours_hi=hi)
    if images and c.get("stop_hook", False) and codeagent.is_agy_agent(codeagent.stage_agent_ref(P.cfg, "S5G")):
        instruction += ("\nBefore finishing, run `python3 /work/contract/stop_check.py --check` and fix every "
                        "reported issue until it prints `OK` and exits 0.\n")
    if images:
        catalog = taskimage.base_catalog(taskimage.catalog_path(P.cfg))[:10]
        reuse = [dict(base=r["base"], tasks=len(r["tasks"]), verified_python=r["python"], size=r["size"])
                 for r in catalog]
        instruction += (f"\nPublic data cap: {P.cfg['gen']['max_public_mb']} MB. "
                        f"Image size cap: {P.cfg['taskimage']['max_gb']} GB. "
                        f"Previously verified bases (measurements from a task using each base): {json.dumps(reuse)}\n")
        if it.state.get("image_retry_used"):
            instruction += "Read /work/previous_attempt.json and resolve its image finding.\n"
    need = codeagent.agent_output_files("S5G", with_profile=bool(prof))
    if prof:
        pref = ", ".join(prof.get("preferred") or [])
        instruction += S5G_DIFFICULTY.format(profile_id=prof["id"],
                                             preferred=S5G_PREFERRED.format(ids=pref) if pref else "")
    if hround:
        pref = ", ".join((prof or {}).get("preferred") or [])
        # the round as counted against its own depth (an infra-reverted attempt does not count)
        if hkind == difficulty.KIND_VARIANT:
            instruction += S5G_VARIANT.format(round=max(1, difficulty.rounds_used_kind(it, hkind)),
                                              max_rounds=difficulty.max_rounds(P.cfg, it, hkind),
                                              preferred=S5G_HARDEN_PREFERRED.format(ids=pref) if pref else "")
        else:
            instruction += S5G_HARDEN.format(round=max(1, difficulty.rounds_used(it)),
                                             max_rounds=int(d.get("harden_max_rounds", 2)),
                                             preferred=S5G_HARDEN_PREFERRED.format(ids=pref) if pref else "")
        if c.get("frontier_authoring", False):
            from .prompts_code import FRONTIER_HARDEN_EXTRA
            instruction += FRONTIER_HARDEN_EXTRA
    rnd = None
    if hround:
        ht, hu = d.get("harden_authoring_timeout_s"), d.get("harden_authoring_max_usd")
        base = it.state.get("harden_base") or {}
        if base.get("round") != hround:
            from .stages_b import finish_job_stage
            return finish_job_stage(P, it, "parked", f"harden:no_round_base:{hround}")
        rnd = dict(round=hround, base=base, timeout_s=float(tmo if ht is None else ht),
                   max_usd=c.get("authoring_max_usd", 20.0) if hu is None else hu)
    rec = _agent_stage(P, it, "S5G", instruction, need, tmo, c.get("authoring_max_usd", 20.0),
                       float(c.get("authoring_est_usd", 15.0)), with_contract=True, rnd=rnd)
    if rec is None:
        return
    version = rec.get("prompt_version", "cg-v3-2026-11-12")  # jobs already launched before the change
    # A resumed launcher may have authored its result under the previous flag setting.
    images = image_prompt(version) or taskimage.is_task(it.state)
    # Both PRs briefly used cg-v5. The staged contract identifies in-flight image-authoring jobs.
    if not images and version == "cg-v5-2026-11-24":
        contract = it.p("S5G/work/contract/S5_SPEC.txt")
        images = contract.is_file() and "use the authored task image" in contract.read_text()
    out = codeagent.deliverable(rec)
    if images and out and (out / "task/environment/Dockerfile").is_file():
        need.append("report.md")
    miss = [f for f in need if not (out and codeagent.safe_read(out / f, root=Path(rec["trial"])) is not None)]
    write_json(it.p("S5G_result.json"), dict(job=rec.get("job_name"), outcome=rec.get("outcome"),
                                             exception=rec.get("exception"), cost_usd=rec.get("cost_usd"),
                                             cost_kind=rec.get("cost_kind"), minutes=rec.get("minutes"),
                                             missing=miss, prompt_version=version,
                                             difficulty_profile=difficulty.provenance(prof), harden_round=hround,
                                             harden_kind=hkind))
    if miss:
        act, why = _retry_agent_infra(P, it, "S5G", rec)
        if act == "park":
            return it.finish("parked", why)
        if act == "retry":
            return it.goto("S5G", "authoring job infra failure: retry")
        return it.finish("dropped", "s5g_missing_files", missing=miss[:5])
    try:
        spec = json.loads(codeagent.safe_read(out / "_spec" / "spec.json", root=Path(rec["trial"])) or "")
    except (OSError, ValueError) as e:
        return it.finish("dropped", f"s5g_spec_unparseable:{type(e).__name__}")
    env = out / "task/environment"
    authored = images and (env / "Dockerfile").exists()
    if taskimage.is_task(it.state) and not authored:
        return _image_failure(P, it, taskimage.lint_failure(["existing task image requires an authored Dockerfile"]))
    fixed = prepare_authored_spec(spec, version, images, authored)
    if fixed:
        P.store.event("s5g_spec_normalized", item=it.item_id, image_packages=fixed[:10])
    errs = validate_spec(spec, P.cfg)
    repaired = None
    if errs and codegate.ccfg(P.cfg).get("spec_repair", False):
        try:
            repaired = _repair_authored_spec(P, it, spec, errs, out, rec, version, images, authored)
        except RepairUnavailable:
            pass
        if repaired is not None:
            spec, errs = repaired
    write_json(it.p("_spec", "spec_errors.json"), errs)
    if errs:
        return it.finish("dropped", "spec_invalid")
    design = None
    if prof:
        try:
            design = json.loads(codeagent.safe_read(out / "_spec" / difficulty.DESIGN_FILE,
                                                    root=Path(rec["trial"])) or "")
        except ValueError:
            design = None
        derrs = difficulty.validate_design(design, prof, spec, hround)
        if derrs and codegate.ccfg(P.cfg).get("difficulty_design_repair", False):
            try:
                repaired_d = _repair_difficulty_design(P, it, design, derrs, prof, spec, hround, out, rec)
            except RepairUnavailable:
                repaired_d = None
            if repaired_d is not None:
                design, derrs = repaired_d
        write_json(it.p("_spec", "difficulty_errors.json"), derrs)
        if derrs:
            write_json(it.p("S6_failure.json"), dict(why="difficulty_design_invalid", info=dict(errors=derrs)))
            P.store.event("difficulty_design_invalid", item=it.item_id, errors=derrs[:5], harden_round=hround)
            _agent_reauthor(P, it, "difficulty_design_invalid", force=True)
            return
    if images and (env.exists() or env.is_symlink()):
        if not env.is_dir() or not codeagent._inside(Path(rec["trial"]), env):
            return it.finish("dropped", "s5g_unsafe_files", refused=["environment"])
        # Check names and bounds before copying any environment bytes from the trial.
        problems = taskimage.context_errors(env) if authored else []
        if problems:
            return _image_failure(P, it, taskimage.lint_failure(problems))
    task = it.p("task")
    if task.exists():
        shutil.rmtree(task)
    refused = codeagent.safe_copytree(out / "task", task)
    if refused:
        shutil.rmtree(task, ignore_errors=True)
        return it.finish("dropped", "s5g_unsafe_files", refused=refused[:10])
    if not authored and (task / "environment").is_dir():
        shutil.rmtree(task / "environment")
    for key in taskimage.STATE_FIELDS:
        it.state.pop(key, None)
    it.state.pop("dockerfile_lint_repaired", None)
    it.state.pop("dockerfile_build_repaired", None)
    if images:
        it.state["image_kind"] = spec["image_kind"]
    # A new version invalidates the image receipt, but keeps earlier build diagnostics.
    receipt = it.p("S6I_image.json")
    history = read_json(receipt, {}).get("history", [])
    if history:
        write_json(receipt, {"history": history})
    else:
        receipt.unlink(missing_ok=True)
    # S6C products (tests with the thresholds) are always rebuilt for a new authored version:
    # an agent that started from an earlier version must not carry its thresholds into the verifier.
    # When gen.deterministic_s6c is enabled, preserve regular exploit_*.py files authored by THIS S5G job
    # (task/ was freshly copied from out/task above) and bind their content digests alongside instruction.md
    # and tests/measure.py so any subsequent edit/repair/reset invalidates the fast-path provenance.
    if (task / "tests" / "test_outputs.py").exists():
        (task / "tests" / "test_outputs.py").unlink()
    kept_exploits: list[str] = []
    if (task / "baselines").is_dir():
        det_s6c = bool((P.cfg.get("gen") or {}).get("deterministic_s6c", False))
        for x in sorted((task / "baselines").glob("exploit_*")):
            if det_s6c and x.suffix == ".py" and x.is_file() and not x.is_symlink() and x.stat().st_size > 0:
                kept_exploits.append(x.name)
            else:
                x.unlink()
    if kept_exploits:
        import hashlib as _hl
        digests = {}
        for rel in ["instruction.md", "tests/measure.py", *[f"baselines/{n}" for n in kept_exploits]]:
            p = task / rel
            if p.is_file() and not p.is_symlink():
                digests[rel] = _hl.sha256(p.read_bytes()).hexdigest()
        it.state["s5g_authored_exploits"] = kept_exploits
        it.state["s5g_authored_digests"] = digests
    else:
        it.state.pop("s5g_authored_exploits", None)
        it.state.pop("s5g_authored_digests", None)
    it.state["regen_6c"] = True
    try:
        author = json.loads(codeagent.safe_read(out / "_spec" / "author_code.json", root=Path(rec["trial"])) or "")
    except ValueError:
        return it.finish("dropped", "s5g_author_code_unparseable")
    s3c = read_json(it.p("S3c_code.json"), {}) or {}
    author.update(pin=s3c.get("pin"), repo_url=s3c.get("primary_url"), license=s3c.get("license"))
    write_json(it.p("_spec", "author_code.json"), author)
    write_json(it.p("_spec", "spec.json"), spec)
    write_json(it.p("_spec", "depgraph.json"), spec["depgraph"])
    if repaired is not None:
        identity = read_json(it.p("S5G_spec_repair.json"))["identity"]
        path = it.p(f"S5G_spec_repair-{_repair_key(identity)}.json")
        attempt = read_json(path)
        if attempt:
            attempt["state"] = "installed"
            _durable_repair_record(path, attempt)
    if design is not None:
        if hround:
            hr = read_json(it.p("harden", f"round-{hround}", "record.json"), {}) or {}
            design.setdefault("hardening", {})
            design["hardening"].update(round=hround, prev_task_sha=hr.get("prev_task_sha"))
        write_json(it.p("_spec", difficulty.DESIGN_FILE), design)
    elif it.p("_spec", difficulty.DESIGN_FILE).exists():
        it.p("_spec", difficulty.DESIGN_FILE).unlink()          # never keep a design of an earlier version
    write_json(it.p("_spec", "coverage.json"), dict(form=spec.get("form"), domain=spec.get("domain"),
                                                    field=spec.get("field"), competencies=spec.get("competencies")))
    c1 = read_json(it.p("S1_candidate.json"), {}) or {}
    write_json(it.p("_spec", "provenance.json"), dict(
        doi=c1.get("doi"), title=c1.get("title"), target=c1.get("_target"), prompt_version=version,
        authoring="agent", agent_job=rec.get("job_name"), fulltext=read_json(it.p("S3_fulltext.json")),
        fulltext_sha=hashlib.sha256(it.p("fulltext.txt").read_bytes()).hexdigest()[:16],
        author_code=dict(repo=s3c.get("primary_url"), pin=s3c.get("pin"), license=s3c.get("license")),
        difficulty_profile=difficulty.provenance(prof),
        difficulty_levers=[lv.get("weakness_id") for lv in (design or {}).get("levers") or [] if isinstance(lv, dict)],
        harden_round=hround))
    rep = codeagent.safe_read(out / "report.md", root=Path(rec["trial"]))
    if rep is not None:
        it.p("S5G", "report.md").write_text(rep)
    if hround:
        from .stages_b import harden_authored
        harden_authored(P, it)
    it.advance("S5G", "S6I" if authored else "S6A_run", form=spec.get("form"),
               cost_usd=rec.get("cost_usd"), minutes=rec.get("minutes"))


def _record_image_result(it, result):
    receipt = it.p("S6I_image.json")
    previous = read_json(receipt, {})
    history = previous.get("history", [])
    if not history and previous.get("failed_gate"):  # pre-history receipt, including legacy drops
        history.append(dict(gate=previous["failed_gate"], error=previous.get("error")))
    if not result["ok"]:
        history.append(dict(gate=result["failed_gate"], error=result["error"], ts=time.time()))
    write_json(receipt, dict(result, history=history))


def image_retry_due(it):
    st = it.state
    if not (st["stage"] == "S6I" and st["status"] == "waiting" and st.get("reason", "").startswith("S6I:infra:")):
        return False
    retry_at = next((h.get("retry_at") for h in reversed(st.get("history") or []) if "retry_at" in h), None)
    return retry_at is None or retry_at <= time.time()


def _file_hash(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        return "non-regular"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _no_symlink_inside(root: Path, target: Path) -> bool:
    """True iff `target` and every directory between `root` (exclusive) and `target` (inclusive) is not a symlink."""
    try:
        cur = target
        while cur != root:
            if cur.is_symlink():
                return False
            parent = cur.parent
            if parent == cur:
                return False
            cur = parent
        return True
    except OSError:
        return False


def _lint_identity(it):
    env = it.p("task/environment")
    delivery = read_json(it.p("S5G_result.json"), {})
    if not _no_symlink_inside(it.dir, env) or not _no_symlink_inside(it.dir, it.p("_spec/spec.json")):
        files = {"__symlink__": "non-regular"}
    else:
        files = {f"task/environment/{p.name}": _file_hash(p) for p in env.iterdir()} if env.is_dir() else {}
        files["_spec/spec.json"] = _file_hash(it.p("_spec/spec.json"))
    return dict(job=delivery.get("job"), trial=read_json(it.p("S5G/run.json"), {}).get("trial"),
                contract_version=delivery.get("prompt_version"), inputs=files)


def _repair_dockerfile_lint(P, it, result) -> bool:
    """Single lightweight model call to repair S6I Dockerfile lint errors before triggering a full S5G re-author."""
    import tempfile
    from .models import parse_files
    env = it.p("task", "environment")
    identity = _lint_identity(it)
    df_path = env / "Dockerfile"
    spec = read_json(it.p("_spec", "spec.json"), {}) or {}
    context_files = sorted(p.name for p in env.iterdir() if p.is_file() and not p.is_symlink())
    manifests = "\n".join(
        f"=== FILE: task/environment/{name} ===\n{(env / name).read_text(errors='replace')[:8000]}"
        for name in context_files if name != "Dockerfile"
    )
    prompt = (
        "An authored task Dockerfile failed S6I static lint validation before image build.\n"
        f"Lint error:\n{result.get('error')}\n\n"
        f"Current spec.image: {json.dumps(spec.get('image') or {}, indent=1)}\n"
        f"Files currently in task/environment/: {json.dumps(context_files)}\n\n"
        f"=== FILE: task/environment/Dockerfile ===\n{df_path.read_text(errors='replace')[:12000]}\n"
        + (f"\n{manifests}\n" if manifests else "")
        + "\nFix ONLY the Dockerfile lint error(s) above while preserving the installed packages and behavior. "
          "Rules: every FROM must have a specific non-latest tag or digest; spec.image.base must match the final FROM; "
          "every pip/conda/apt install must use exact pins (pip name==ver, conda name=ver, apt pkg=ver) or a pinned "
          "manifest file in task/environment/; curl/wget needs one literal URL, explicit -o/-O file, and a literal "
          "sha256sum check in the same && chain; no ENTRYPOINT/CMD/EXPOSE/VOLUME/SHELL; final USER must be root; "
          "no references to tests/solution/generator/data.\n"
          "Return ONLY modified files in === FILE: task/environment/<name> === blocks followed by === END ===. "
          "If spec.image.base must change to match the final FROM, also include === FILE: _spec/image_base.txt === "
          "with the exact new base string."
    )
    r = _repair_response(P, it, "repair", "S8", "S6I_lint_repair", identity, prompt, 4000)
    try:
        patch = parse_files(r.text, truncated=r.stop_reason == "max_tokens")
    except (ValueError, TypeError) as exc:
        write_json(it.p("S6I_lint_repair.json"), dict(ok=False, orig_error=result.get("error"),
                                                      error=f"{type(exc).__name__}: {exc}"[:300]))
        return False
    allowed = {"task/environment/Dockerfile", "_spec/image_base.txt"}
    for rel in patch:
        if rel not in allowed:
            if rel.startswith("task/environment/") and "/" not in rel[len("task/environment/"):]:
                name = rel[len("task/environment/"):]
                if not taskimage.CONTEXT_FILE.fullmatch(name):
                    write_json(it.p("S6I_lint_repair.json"), dict(ok=False, orig_error=result.get("error"),
                                                                  error=f"disallowed file {rel}"))
                    return False
            else:
                write_json(it.p("S6I_lint_repair.json"), dict(ok=False, orig_error=result.get("error"),
                                                              error=f"disallowed file {rel}"))
                return False
    if not patch:
        write_json(it.p("S6I_lint_repair.json"), dict(ok=False, orig_error=result.get("error"), error="empty patch"))
        return False
    cand_spec = json.loads(json.dumps(spec))
    if "_spec/image_base.txt" in patch and isinstance(cand_spec.get("image"), dict):
        new_base = patch["_spec/image_base.txt"].strip().splitlines()[0].strip() if patch["_spec/image_base.txt"].strip() else ""
        if new_base:
            cand_spec["image"]["base"] = new_base
            cand_spec["image"].pop("base_resolved_from", None)
    with tempfile.TemporaryDirectory(prefix="tbsgen-lint-repair-") as td:
        tmp_env = Path(td) / "environment"
        tmp_env.mkdir()
        for p in env.iterdir():
            if p.is_file() and not p.is_symlink():
                shutil.copyfile(p, tmp_env / p.name)
        for rel, body in patch.items():
            if rel.startswith("task/environment/"):
                (tmp_env / rel[len("task/environment/"):]).write_text(body)
        errs = taskimage.lint_authored(tmp_env, cand_spec if cand_spec.get("image") else None)
    receipt = dict(orig_error=result.get("error"), remaining_errors=errs, files=sorted(patch),
                   usd=r.usd, model=r.model)
    if errs:
        write_json(it.p("S6I_lint_repair.json"), dict(receipt, ok=False))
        return False
    path = it.p(f"S6I_lint_repair-{_repair_key(identity)}.json")
    attempt = read_json(path)
    bodies = {rel: body for rel, body in patch.items() if rel.startswith("task/environment/")}
    if "_spec/image_base.txt" in patch:
        bodies["_spec/spec.json"] = json.dumps(cand_spec, indent=1, ensure_ascii=False)
    attempt["files"] = {rel: dict(before=identity["inputs"].get(rel),
                                  after=hashlib.sha256(body.encode()).hexdigest(), body=body)
                        for rel, body in bodies.items()}
    attempt["receipt"] = receipt
    _durable_repair_record(path, attempt)
    _install_lint_candidate(P, it, path, attempt)
    return True


def _atomic_write_text_no_symlink(target: Path, body: str) -> None:
    """Write `body` to a freshly created O_CREAT|O_EXCL temp file in `target.parent` and atomically replace `target`,
    never following a pre-existing temp-file symlink."""
    import tempfile
    fd, tmp_name = tempfile.mkstemp(prefix=".s6i-install-", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _install_lint_candidate(P, it, path, attempt):
    if (not _no_symlink_inside(it.dir, it.p("task/environment"))
            or not _no_symlink_inside(it.dir, it.p("_spec/spec.json"))):
        _discard_repair(path)
        raise RepairUnavailable("symlink in repair target")
    current = _lint_identity(it)
    # Project partially installed outputs back to their original hashes. All other
    # files, including additions and removals, must still match exactly.
    for rel, change in attempt["files"].items():
        if not _no_symlink_inside(it.dir, it.p(rel)):
            _discard_repair(path)
            raise RepairUnavailable("symlink in repair target")
        if current["inputs"].get(rel) == change["after"]:
            if change["before"] is None:
                current["inputs"].pop(rel, None)
            else:
                current["inputs"][rel] = change["before"]
    if _repair_key(current) != attempt["attempt_key"]:
        _discard_repair(path)
        raise RepairUnavailable("repair_inputs_changed:partial install")
    for rel, change in attempt["files"].items():
        actual = _file_hash(it.p(rel))
        if actual == change["after"]:
            continue
        if actual != change["before"]:
            _discard_repair(path)
            raise RepairUnavailable("repair_inputs_changed:partial install")
        if rel == "_spec/spec.json":
            write_json(it.p(rel), json.loads(change["body"]))
        else:
            _atomic_write_text_no_symlink(it.p(rel), change["body"])
    it.state["dockerfile_lint_repaired"] = True
    it.save()
    receipt = attempt["receipt"]
    write_json(it.p("S6I_lint_repair.json"), dict(receipt, ok=True))
    attempt["state"] = "installed"
    _durable_repair_record(path, attempt)
    P.store.event("s6i_dockerfile_lint_repaired", item=it.item_id, files=receipt["files"], usd=receipt["usd"])


def _repair_dockerfile_build(P, it, result) -> bool:
    """Single lightweight model call to repair S6I Dockerfile build / import / verifier-floor / lint failures
    in-place before discarding a finished S5G job and re-authoring from scratch."""
    import tempfile
    from . import codeagent
    from .models import parse_files
    env = it.p("task", "environment")
    if not _no_symlink_inside(it.dir, env) or not _no_symlink_inside(it.dir, it.p("_spec/spec.json")):
        raise RepairUnavailable("symlink in repair target")
    identity = _lint_identity(it)
    df_path = env / "Dockerfile"
    spec = read_json(it.p("_spec", "spec.json"), {}) or {}
    context_files = sorted(p.name for p in env.iterdir() if p.is_file() and not p.is_symlink())
    manifests = "\n".join(
        f"=== FILE: task/environment/{name} ===\n{(env / name).read_text(errors='replace')[:8000]}"
        for name in context_files if name != "Dockerfile"
    )
    gate = result.get("failed_gate") or "built"
    err_tail = str(result.get("error") or "")[-6000:]
    prompt = (
        f"An authored task Dockerfile failed S6I gate {gate!r} during image build/verification.\n"
        f"Build/gate error (tail):\n{err_tail}\n\n"
        f"Current spec.image: {json.dumps(spec.get('image') or {}, indent=1)}\n"
        f"Files currently in task/environment/: {json.dumps(context_files)}\n\n"
        f"=== FILE: task/environment/Dockerfile ===\n{df_path.read_text(errors='replace')[:12000]}\n"
        + (f"\n{manifests}\n" if manifests else "")
        + "\nFix ONLY the Dockerfile / manifest error above (e.g. add missing system shared libraries such as "
          "libglib2.0-0 for libgthread-2.0.so.0, fix apt/pip package pins or build dependencies, fix offline import "
          "or verifier floor) while preserving all task packages and behavior.\n"
          "Rules: every FROM must have a specific non-latest tag or digest; spec.image.base must match the final FROM; "
          "every pip/conda/apt install must use exact pins (pip name==ver, conda name=ver, apt pkg=ver — or if an apt "
          "Debian version is unknown, note that apt-get install must still pass lint or use the base's pinned version); "
          "no ENTRYPOINT/CMD/EXPOSE/VOLUME/SHELL; final USER must be root; no references to tests/solution/generator/data.\n"
          "Return ONLY modified files in === FILE: task/environment/<name> === blocks followed by === END ===. "
          "If spec.image.base must change to match the final FROM, also include === FILE: _spec/image_base.txt === "
          "with the exact new base string."
    )
    fallback = _s5g_fallback_reservation(P, it)
    r = _repair_response(P, it, "repair", "S8", "S6I_build_repair", identity, prompt, 4000,
                         fallback_job=fallback)
    try:
        patch = parse_files(r.text, truncated=r.stop_reason == "max_tokens")
    except (ValueError, TypeError) as exc:
        write_json(it.p("S6I_build_repair.json"), dict(ok=False, gate=gate, orig_error=err_tail[:1000],
                                                       error=f"{type(exc).__name__}: {exc}"[:300]))
        return False
    allowed = {"task/environment/Dockerfile", "_spec/image_base.txt"}
    for rel in patch:
        if rel not in allowed:
            if rel.startswith("task/environment/") and "/" not in rel[len("task/environment/"):]:
                name = rel[len("task/environment/"):]
                if not taskimage.CONTEXT_FILE.fullmatch(name):
                    write_json(it.p("S6I_build_repair.json"), dict(ok=False, gate=gate, orig_error=err_tail[:1000],
                                                                   error=f"disallowed file {rel}"))
                    return False
            else:
                write_json(it.p("S6I_build_repair.json"), dict(ok=False, gate=gate, orig_error=err_tail[:1000],
                                                               error=f"disallowed file {rel}"))
                return False
    if not patch:
        write_json(it.p("S6I_build_repair.json"), dict(ok=False, gate=gate, orig_error=err_tail[:1000],
                                                       error="empty patch"))
        return False
    cand_spec = json.loads(json.dumps(spec))
    if "_spec/image_base.txt" in patch and isinstance(cand_spec.get("image"), dict):
        new_base = patch["_spec/image_base.txt"].strip().splitlines()[0].strip() if patch["_spec/image_base.txt"].strip() else ""
        if new_base:
            cand_spec["image"]["base"] = new_base
            cand_spec["image"].pop("base_resolved_from", None)
    with tempfile.TemporaryDirectory(prefix="tbsgen-build-repair-") as td:
        tmp_env = Path(td) / "environment"
        tmp_env.mkdir()
        for p in env.iterdir():
            if p.is_file() and not p.is_symlink():
                shutil.copyfile(p, tmp_env / p.name)
        for rel, body in patch.items():
            if rel.startswith("task/environment/"):
                (tmp_env / rel[len("task/environment/"):]).write_text(body)
        errs = taskimage.lint_authored(tmp_env, cand_spec if cand_spec.get("image") else None)
    receipt = dict(gate=gate, orig_error=err_tail[:1000], remaining_errors=errs, files=sorted(patch),
                   usd=r.usd, model=r.model)
    if errs:
        write_json(it.p("S6I_build_repair.json"), dict(receipt, ok=False))
        return False
    path = it.p(f"S6I_build_repair-{_repair_key(identity)}.json")
    attempt = read_json(path)
    bodies = {rel: body for rel, body in patch.items() if rel.startswith("task/environment/")}
    if "_spec/image_base.txt" in patch:
        bodies["_spec/spec.json"] = json.dumps(cand_spec, indent=1, ensure_ascii=False)
    attempt["files"] = {rel: dict(before=identity["inputs"].get(rel),
                                  after=hashlib.sha256(body.encode()).hexdigest(), body=body)
                        for rel, body in bodies.items()}
    attempt["receipt"] = receipt
    _durable_repair_record(path, attempt)
    _install_build_candidate(P, it, path, attempt)
    return True


def _install_build_candidate(P, it, path, attempt):
    if (not _no_symlink_inside(it.dir, it.p("task/environment"))
            or not _no_symlink_inside(it.dir, it.p("_spec/spec.json"))):
        _discard_repair(path)
        raise RepairUnavailable("symlink in repair target")
    current = _lint_identity(it)
    for rel, change in attempt["files"].items():
        if not _no_symlink_inside(it.dir, it.p(rel)):
            _discard_repair(path)
            raise RepairUnavailable("symlink in repair target")
        if current["inputs"].get(rel) == change["after"]:
            if change["before"] is None:
                current["inputs"].pop(rel, None)
            else:
                current["inputs"][rel] = change["before"]
    if _repair_key(current) != attempt["attempt_key"]:
        _discard_repair(path)
        raise RepairUnavailable("repair_inputs_changed:partial install")
    for rel, change in attempt["files"].items():
        actual = _file_hash(it.p(rel))
        if actual == change["after"]:
            continue
        if actual != change["before"]:
            _discard_repair(path)
            raise RepairUnavailable("repair_inputs_changed:partial install")
        if rel == "_spec/spec.json":
            write_json(it.p(rel), json.loads(change["body"]))
        else:
            _atomic_write_text_no_symlink(it.p(rel), change["body"])
    it.state["dockerfile_build_repaired"] = True
    it.save()
    receipt = attempt["receipt"]
    write_json(it.p("S6I_build_repair.json"), dict(receipt, ok=True))
    attempt["state"] = "installed"
    _durable_repair_record(path, attempt)
    P.store.event("s6i_dockerfile_build_repaired", item=it.item_id, gate=receipt.get("gate"),
                  files=receipt["files"], usd=receipt["usd"])


def _image_failure(P, it, result):
    _record_image_result(it, result)
    gate = result["failed_gate"]
    if taskimage.infra_failure(result):
        attempts = it.state.setdefault("attempts", {})
        n = attempts["S6I:infra"] = attempts.get("S6I:infra", 0) + 1
        if n >= P.cfg["taskimage"]["infra_retries"]:
            return it.finish("parked", "parked:infra")
        delay = (600, 1800, 3600)[min(n, 3) - 1]
        return it.finish("waiting", f"S6I:infra:{gate}", retry_at=time.time() + delay)
    why = "readymade_image" if gate == "readymade_image" else f"image_build_failed:{gate}"
    feedback = dict(why=why, finding=result["error"], action="Choose another base or drop that package."
                    if gate == "readymade_image" else "Correct the image and retest the declared pins.")
    write_json(it.p("S6_failure.json"), feedback)
    if it.state.get("image_retry_used"):
        return it.finish("dropped", why)
    it.state.pop("image_resume_stage", None)
    it.state["image_retry_used"] = True
    _agent_reauthor(P, it, why, force=True)


def s6i(P, it):
    from .stages_b import item_lock
    with item_lock(it):
        it.load()
        if it.state.get("stage") != "S6I" or (it.state["status"] != "active" and not image_retry_due(it)):
            return
        stale = False
        if codegate.ccfg(P.cfg).get("dockerfile_lint_repair", False):
            legacy = it.p("S6I_lint_candidate.json")
            if legacy.exists():
                legacy.rename(legacy.with_suffix(".discarded"))
                stale = True
            for path in it.dir.glob("S6I_lint_repair-*.json"):
                if path.name.endswith(".discarded.json"):
                    continue
                attempt = read_json(path)
                if not isinstance(attempt, dict):
                    stale = True
                    continue
                if attempt.get("state") == "response" and "files" in attempt:
                    try:
                        _install_lint_candidate(P, it, path, attempt)
                    except RepairUnavailable:
                        stale = True
                        continue
                    return it.goto("S6I", "dockerfile lint repair recovered")
        if codegate.ccfg(P.cfg).get("dockerfile_build_repair", False):
            for path in it.dir.glob("S6I_build_repair-*.json"):
                if path.name.endswith(".discarded.json"):
                    continue
                attempt = read_json(path)
                if not isinstance(attempt, dict):
                    stale = True
                    continue
                if attempt.get("state") == "response" and "files" in attempt:
                    try:
                        _install_build_candidate(P, it, path, attempt)
                    except RepairUnavailable:
                        stale = True
                        continue
                    return it.goto("S6I", "dockerfile build repair recovered")
        result = taskimage.build(P.cfg, it.dir, state=it.state)
        if not result["ok"]:
            if it.state.get("image_resume_stage"):
                raise taskimage.ImageUnavailable(f"S6I restore failed at {result['failed_gate']}: {result['error']}")
            if (not stale and result["failed_gate"] == "lint" and codegate.ccfg(P.cfg).get("dockerfile_lint_repair", False)
                    and not _can_reauthor(P, it) and it.p("task/environment/Dockerfile").is_file()
                    and not it.state.get("dockerfile_lint_repaired") and not it.state.get("image_retry_used")):
                try:
                    if _repair_dockerfile_lint(P, it, result):
                        return it.goto("S6I", "dockerfile lint repaired")
                except RepairUnavailable:
                    pass
            if (not stale and not taskimage.infra_failure(result)
                    and result["failed_gate"] in ("lint", "built", "offline_imports", "verifier_floor")
                    and codegate.ccfg(P.cfg).get("dockerfile_build_repair", False)
                    and it.p("task/environment/Dockerfile").is_file()
                    and not it.state.get("dockerfile_build_repaired") and not it.state.get("image_retry_used")):
                try:
                    if _repair_dockerfile_build(P, it, result):
                        return it.goto("S6I", f"dockerfile {result['failed_gate']} repaired")
                except RepairUnavailable:
                    pass
            return _image_failure(P, it, result)
        _record_image_result(it, result)
        taskimage.record_base(taskimage.catalog_path(P.cfg), result["base"], it.item_id, result)
        it.state.update({k: result[k] for k in taskimage.STATE_FIELDS if k in result}, image_kind="task")
        it.p("taskimage-evicted.json").unlink(missing_ok=True)
        it.advance("S6I", it.state.pop("image_resume_stage", "S6A_run"), image_tag=result["image_tag"])


# (the relay-preflight evidence rule lives in calib.relay_preflight_refused, shared with S9 / S9R)


def _failed_before_harbor(rec: dict) -> bool:
    """True only with explicit evidence that the job never reached Harbor: launcher_failed (no Harbor config.json)
    and calib.relay_preflight_refused (the job's OWN launcher log, exit status 3, the relay-preflight refusal).  A
    missing config.json alone is not enough (a failed copy-back of a job that really ran looks the same)."""
    from .calib import relay_preflight_refused
    return rec.get("outcome") == "launcher_failed" and relay_preflight_refused(rec)


def _jobs_used(it, kind: str) -> int:
    """Jobs of this stage that count against code.authoring_max_jobs: every job number handed out except those
    known never to have started (relay preflight refused, tmux failed)."""
    return int((it.state.get("attempts") or {}).get(f"{kind}:job", 0)) - len(set(_nostart(it, kind)))


def _admissions_path(P, kind: str) -> Path:
    return P.store.root / f"{kind.lower()}-admissions.jsonl"


@contextlib.contextmanager
def _agent_slot_lock(P):
    import fcntl
    with open(P.store.root / ".agent-slots.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _admissions(P, kind: str) -> list[dict]:
    path = _admissions_path(P, kind)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def _cst_day(ts=None) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime((time.time() if ts is None else ts) + 8 * 3600))


def _admission_status(why):
    if why.startswith("diversity:"):
        return "parked"
    return "paused" if why.startswith("budget:") else "waiting"


def _agent_admission(P, it, kind: str) -> str | None:
    """Production throttles before a new S4c / S5G job (call under _agent_slot_lock): code.max_concurrent_agent_jobs
    (S4c + S5G records of this run in reserved / launched; "queued:" -> the item waits and is polled
    again) -- or, when the run configures [concurrency], the shared provider pool of this stage (pools.admit) --
    and code.daily_new_runnability / daily_new_authoring (papers whose first launch intent was recorded on
    this Asia/Shanghai day; "budget:daily_*" -> paused until the next day's `resume --reason budget:daily`).  A
    paper is recorded before starting the launcher (_agent_admit); later jobs of the same paper (re-authoring, hardening
    rounds) are not counted again."""
    if kind == "S5G":
        from . import diversity
        why = diversity.admission(P, it, kind)
        if why:
            return why
    elif kind == "S4c" and not it.p("S4c_runnability.json").exists():
        # the official-task quota is known before the runnability job: a paper whose group is already full would
        # only wait at S5G and be dropped later, after its runnability run was paid
        from . import diversity
        if P.cfg["diversity"].get("o70_enforce") and P.cfg["diversity"].get("o70_before_runnability", True):
            q = diversity.o70_quota(P, it)
            if q and q.get("reason"):
                return q["reason"]
    c = codegate.ccfg(P.cfg)
    if pools.enabled(P.cfg):
        # [concurrency]: one pool per model route, shared with S9 / S9R; a 'queued:' reason parks the item the same
        # way, i.e. polled again by the next pass
        pools.check(P)
        full = pools.admit(P, kind, own_item=it.item_id)
        if full:
            return f"{kind}:queued: {full}"
    else:
        # code.agent_job_caps {"S4c": n, ...}: a stage with its own cap counts only its own running jobs against it and
        # is left out of the shared code.max_concurrent_agent_jobs pool (e.g. S4c on another model route)
        own_caps = {k: v for k, v in (c.get("agent_job_caps") or {}).items() if k in ("S4c", "S5G") and v is not None}
        if kind in own_caps:
            cap, kinds = own_caps[kind], (kind,)
        else:
            cap, kinds = c.get("max_concurrent_agent_jobs"), tuple(k for k in ("S4c", "S5G") if k not in own_caps)
        if cap is not None:
            running = 0
            for other in P.store.items():
                if other.item_id == it.item_id:
                    continue
                for k in kinds:
                    r = read_json(other.p(k, "run.json"), None) or {}
                    if r.get("state") in ("reserved", "launched", "remote_unknown"):
                        running += 1
            if running >= int(cap):
                return f"{kind}:queued: agent slots full ({running}/{cap})"
    return _daily_paper_cap(P, it, kind, _cst_day())


def _daily_paper_cap(P, it, kind, day):
    lim = codegate.ccfg(P.cfg).get({"S4c": "daily_new_runnability", "S5G": "daily_new_authoring"}[kind])
    if lim is None:
        return None
    _backfill_admissions(P, kind)
    rows = _admissions(P, kind)
    if any(r.get("item") == it.item_id for r in rows):
        return None
    today = [r for r in rows if r.get("day") == day]
    if len(today) >= int(lim):
        return f"budget:daily_{kind.lower()}_papers ({len(today)}/{lim} on {day})"
    return None


def _backfill_admissions(P, kind: str) -> None:
    """Papers whose job of `kind` started (launch_attempted, state launched / finished) but whose admission line is
    missing (crash in between): record them on the day of their launch."""
    have = {r.get("item") for r in _admissions(P, kind)}
    for other in P.store.items():
        if other.item_id in have:
            continue
        r = read_json(other.p(kind, "run.json"), None) or {}
        if r.get("launch_attempted") and r.get("state") in ("launched", "finished") and not r.get("not_started"):
            day = _cst_day(float(r["launch_attempted"]))
            with _admissions_path(P, kind).open("a") as f:
                f.write(json.dumps(dict(day=day, item=other.item_id, ts=time.time(), backfilled=True)) + "\n")


def _withdraw_admission(P, it, kind: str, *, job=None, why="relay_preflight_refused") -> None:
    """Remove this paper's admission line of `kind` (call under _agent_slot_lock): its only job was refused by the
    relay preflight, so no job of the paper started and it must not use up a daily_new_* slot."""
    path = _admissions_path(P, kind)
    rows = _admissions(P, kind)
    keep = [r for r in rows if r.get("item") != it.item_id or (job and r.get("job") != job)]
    if len(keep) == len(rows):
        return
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
    tmp.replace(path)
    P.store.event(f"{kind.lower()}_admission_withdrawn", item=it.item_id, why=why)


def _agent_admit(P, it, kind: str) -> None:
    """Record that this paper's first job of `kind` started (idempotent; call under _agent_slot_lock).  The day is
    the Asia/Shanghai day of the job's launch (launch_attempted), whenever the record is written."""
    if any(r.get("item") == it.item_id for r in _admissions(P, kind)):
        return
    r = read_json(it.p(kind, "run.json"), None) or {}
    ts = float(r.get("launch_attempted") or time.time())
    day = _cst_day(ts)
    with _admissions_path(P, kind).open("a") as f:
        f.write(json.dumps(dict(day=day, item=it.item_id, job=r.get("job_name"), ts=time.time())) + "\n")
    P.store.event(f"{kind.lower()}_admitted", item=it.item_id, day=day)


def _can_reauthor(P, it):
    n = _jobs_used(it, "S5G")
    per = int(codegate.ccfg(P.cfg).get("authoring_max_jobs", 2))
    if it.state.get("harden_active"):               # each hardening round gets its own authoring_max_jobs
        n -= int((it.state.get("harden_base") or {}).get("jobs", 0))
    return n < per


def _agent_reauthor(P, it, why: str, force: bool = False) -> bool:
    """Code-grounded items authored by the S5G agent go back to S5G (not to the single-call S5 / S6A) when S6B
    asks for a new spec or a regenerated reference; at most code.authoring_max_jobs jobs per item (plus that many
    per hardening round).  force: called from S5G itself (no author_code.json yet)."""
    if not force and (not it.p("_spec", "author_code.json").exists() or
                      codegate.ccfg(P.cfg).get("authoring", "agent") != "agent"):
        return False
    if not _can_reauthor(P, it):
        it.finish("dropped", f"s5g_jobs_exhausted:{why}")
        return True
    it.state.pop("regen_6a", None)
    it.state["S5G_rerun"] = True
    it.goto("S5G", f"re-author by agent: {why}")
    return True
