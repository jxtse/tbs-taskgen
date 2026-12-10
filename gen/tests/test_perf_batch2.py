"""Regression tests for Batch 2 policy & cost optimizations:
- ds4_teacher_on_medium=False (skip Opus teacher on medium)
- ds4_teacher_early_stop=True (sequential teacher, stop on first pass)
- review.dedup_pass_student_traces (keep 1 representative pass student trace + all fail/teacher traces)
- S4c/setup.sh staging + /work/contract/lint_image.py + S5G Stop hook Dockerfile lint check
- S6I lightweight single-call Dockerfile lint repair before full S5G re-authoring
- budget.item_review_usd_cap per-item S9R cap + calls(item, stage) SQLite index
- S9P prereview shadow mode with deepseek-flash pricing
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tbsgen import calib, codeagent, prereview_flow, review, stages_a, taskimage
from tbsgen.budget import BudgetStop, Ledger
from tbsgen.config import load_config
from tbsgen.models import FakeClient
from tbsgen.pipeline import Pipeline
from tbsgen.state import read_json, write_json

from test_calib_ds4 import LIMITS, _cfg, _r


def test_ds4_skip_teacher_on_medium():
    cfg = _cfg(ds4_teacher_on_medium=False)
    # 2/4 student passes -> immediately medium, 0 teacher runs
    runs_2 = [_r("glm", "pass"), _r("glm", "pass"), _r("glm", "fail"), _r("glm", "fail")]
    assert calib.ds4_plan(runs_2, cfg) == ("label", "medium", 0)
    # 3/4 student passes -> immediately medium, 0 teacher runs
    runs_3 = [_r("glm", "pass"), _r("glm", "pass"), _r("glm", "pass"), _r("glm", "fail")]
    assert calib.ds4_plan(runs_3, cfg) == ("label", "medium", 0)
    # 4/4 student passes -> still easy
    runs_4 = [_r("glm", "pass")] * 4
    assert calib.ds4_plan(runs_4, cfg) == ("label", "easy", 0)
    # 1/4 student passes -> still needs teacher
    runs_1 = [_r("glm", "pass"), _r("glm", "fail"), _r("glm", "fail"), _r("glm", "fail")]
    assert calib.ds4_plan(runs_1, cfg) == ("run", "teacher", 2)


def test_ds4_teacher_early_stop_sequential():
    cfg = _cfg(ds4_teacher_on_medium=False, ds4_teacher_early_stop=True)
    base = [_r("glm", "fail")] * 4
    # Launches only 1 teacher run at a time
    assert calib.ds4_plan(base, cfg) == ("run", "teacher", 1)
    # While 1 teacher is pending, waits (does not launch 2nd)
    pending_t1 = base + [dict(_r("teacher", None), state="launched")]
    assert calib.ds4_plan(pending_t1, cfg) == ("wait", None, 0)
    # Teacher #1 passes -> immediately hard (never launches Teacher #2)
    pass_t1 = base + [_r("teacher", "pass")]
    assert calib.ds4_plan(pass_t1, cfg) == ("label", "hard", 0)
    # Teacher #1 fails -> launches Teacher #2 (k=1)
    fail_t1 = base + [_r("teacher", "fail")]
    assert calib.ds4_plan(fail_t1, cfg) == ("run", "teacher", 1)
    # Teacher #2 passes -> hard; Teacher #2 fails -> frontier
    assert calib.ds4_plan(fail_t1 + [_r("teacher", "pass")], cfg) == ("label", "hard", 0)
    assert calib.ds4_plan(fail_t1 + [_r("teacher", "fail")], cfg) == ("label", "frontier", 0)


def _mk_trial(job_dir: Path, name: str, reward: float, trace_text: str):
    tr = job_dir / name
    (tr / "verifier").mkdir(parents=True)
    (tr / "agent").mkdir(parents=True)
    (tr / "result.json").write_text(json.dumps({
        "verifier_result": {"rewards": {"reward": reward}},
        "agent_execution": {"started_at": "2026-12-10T00:00:00Z", "finished_at": "2026-12-10T00:05:00Z"},
    }))
    (tr / "verifier" / "test-stdout.txt").write_text(f"stdout {name}\n")
    (tr / "verifier" / "metrics.jsonl").write_text(f'{{"reward": {reward}}}\n')
    ev = {"type": "assistant", "message": {"id": "m1", "content": [{"type": "text", "text": trace_text}]}}
    (tr / "agent" / "claude-code.txt").write_text(json.dumps(ev) + "\n")
    return tr


def test_review_dedup_pass_student_traces(tmp_path):
    item_dir = tmp_path / "item1"
    (item_dir / "pkg").mkdir(parents=True)
    (item_dir / "pkg" / "instruction.md").write_text("Solve task.\n")
    (item_dir / "task").mkdir(parents=True)
    jobs = tmp_path / "jobs"
    runs = []
    specs = [
        ("glm", 1, "pass", 1.0, "STUDENT_PASS_1_BODY"),
        ("glm", 2, "pass", 1.0, "STUDENT_PASS_2_BODY"),
        ("glm", 3, "pass", 1.0, "STUDENT_PASS_1_BODY"),
        ("glm", 4, "fail", 0.0, "STUDENT_FAIL_4_BODY"),
        ("teacher", 1, "pass", 1.0, "TEACHER_PASS_1_BODY"),
    ]
    for who, n, out, rew, body in specs:
        jname = f"{who}-{n}"
        jd = jobs / jname
        _mk_trial(jd, "different_trial" if n == 3 else "t1", rew, body)
        # Exercise the head/tail truncation boundary with headings of different lengths.
        trace = jd / ("different_trial" if n == 3 else "t1") / "agent/claude-code.txt"
        trace.write_text(trace.read_text() + "".join(json.dumps({"type": "assistant", "message": {
            "id": str(i), "content": [{"type": "text", "text": "step " + str(i) * 100}]}}) + "\n" for i in range(20)))
        runs.append(dict(who=who, n=n, model="m", job_name=jname, outcome=out,
                         result_type="pass" if out == "pass" else "fail_delivered",
                         minutes=5.0, cost_usd=1.0, state="finished", job_dir=str(jd),
                         trial=dict(job_dir=str(jd), reward=rew)))
    _mk_trial(jobs / "glm-1", "t2", 1.0, "OTHER_PASS")
    write_json(item_dir / "calib" / "runs.json", runs)
    state = {"calib_label": "medium", "calib_epoch": 0, "review_round": 1, "history": []}

    cal = tmp_path / "bundle_dedup" / "calibration"
    review.write_bundle(item_dir, cal.parent, state, digest_kb=1, dedup_pass_student_traces=True)
    assert len(json.loads((cal / "runs.json").read_text())) == 5
    assert "STUDENT_PASS_1_BODY" in (cal / "glm-1/t1.trace_digest.md").read_text()
    assert "STUDENT_PASS_2_BODY" in (cal / "glm-2/trace_digest.md").read_text()
    assert "../glm-1/t1.trace_digest.md" in (cal / "glm-3/trace_digest.md").read_text()
    assert (cal / "glm-3/verifier_test_stdout.txt").exists()
    assert (cal / "glm-3/result_summary.json").exists()
    assert "STUDENT_FAIL_4_BODY" in (cal / "glm-4" / "trace_digest.md").read_text()
    assert "TEACHER_PASS_1_BODY" in (cal / "teacher-1" / "trace_digest.md").read_text()

    # With dedup disabled (default): all 5 keep full traces
    dest_full = tmp_path / "bundle_full"
    review.write_bundle(item_dir, dest_full, state, digest_kb=60, dedup_pass_student_traces=False)
    assert "STUDENT_PASS_2_BODY" in (dest_full / "calibration" / "glm-2" / "trace_digest.md").read_text()


def test_s4c_setup_sh_staged_and_stop_hook_dockerfile_lint(tmp_path):
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "taskimage": {"enabled": True},
        "code": {"host": "tbs-local", "remote_root": "/tmp/code", "image_lint_contract": True},
    })
    P = Pipeline(cfg, clients={})
    it = P.store.item("doi-setup")
    it.dir.mkdir(parents=True, exist_ok=True)
    it.p("fulltext.txt").write_text("paper text " * 100)
    write_json(it.p("S1_candidate.json"), {"title": "T", "doi": "10.1/x"})
    write_json(it.p("S3c_code.json"), {"pin": "abc", "remote_dir": "/tmp/code/r/doi-setup"})
    it.p("S4c", "HOWTO.md").parent.mkdir(parents=True, exist_ok=True)
    it.p("S4c", "HOWTO.md").write_text("# howto\n")
    it.p("S4c", "setup.sh").write_text("#!/bin/bash\npip install numpy==1.26.4\n")
    it.save()

    work = it.p("S5G", "work")
    codeagent.stage_inputs(cfg, it, work, with_contract=True)
    assert not (work / "setup.sh").exists()
    import hashlib
    write_json(it.p("S4c/run.json"), {"trial": "accepted"})
    write_json(it.p("S4c/accepted_setup.json"), {"trial": "accepted",
               "sha256": hashlib.sha256(it.p("S4c/setup.sh").read_bytes()).hexdigest()})
    codeagent.stage_inputs(cfg, it, work, with_contract=True)
    assert (work / "setup.sh").is_file()
    assert "numpy==1.26.4" in (work / "setup.sh").read_text()
    linter = work / "contract" / "lint_image.py"
    assert linter.is_file()

    # Build a local stop_check.py bound to tmp_path and verify it blocks unpinned Dockerfile and passes once pinned
    out_dir = tmp_path / "out"
    env_dir = out_dir / "task" / "environment"
    env_dir.mkdir(parents=True)
    (out_dir / "_spec").mkdir(parents=True)
    (out_dir / "_spec" / "spec.json").write_text(json.dumps({"image": {"base": "python:3.11-slim"}}))
    (env_dir / "Dockerfile").write_text("FROM python:3.11-slim\nRUN pip install numpy\n")

    hook_src = codeagent.STOP_HOOK_SCRIPT.format(need=json.dumps([]), image_outputs="True",
                                                 lint_check=codeagent.IMAGE_LINT_CHECK + "\n")
    hook_src = hook_src.replace('Path("/app/out")', f'Path({str(out_dir)!r})')
    hook_src = hook_src.replace('Path("/work/contract/lint_image.py")', f'Path({str(linter)!r})')
    hook_src = hook_src.replace('Path("/work/contract/check_spec.py")', f'Path({str(tmp_path / "no_spec.py")!r})')
    hook_src = hook_src.replace('Path("/work/contract/self_check.py")', f'Path({str(tmp_path / "no_self.py")!r})')
    hook_src = hook_src.replace('Path("/tmp/.tbsgen_stop_blocks")', f'Path({str(tmp_path / ".blocks")!r})')
    hook_py = tmp_path / "stop_check.py"
    hook_py.write_text(hook_src)

    r1 = subprocess.run([sys.executable, str(hook_py)], input="{}", capture_output=True, text=True)
    assert r1.returncode == 0
    decision = json.loads(r1.stdout)
    assert decision["decision"] == "block"
    assert "lint_image.py" in decision["reason"] and "exact version pin" in decision["reason"]

    # Fix Dockerfile -> stop hook allows exit (empty stdout)
    (env_dir / "Dockerfile").write_text("FROM python:3.11-slim\nRUN pip install --no-cache-dir numpy==1.26.4\n")
    r2 = subprocess.run([sys.executable, str(hook_py)], input="{}", capture_output=True, text=True)
    assert r2.returncode == 0 and r2.stdout.strip() == ""


def test_s6i_dockerfile_lint_repair_rescues_exhausted_item(tmp_path, monkeypatch):
    fixed_reply = (
        "=== FILE: task/environment/Dockerfile ===\n"
        "FROM python:3.11-slim\n"
        "RUN pip install --no-cache-dir numpy==1.26.4\n"
        "=== END ===\n"
    )
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "taskimage": {"enabled": True},
        "code": {"dockerfile_lint_repair": True},
    })
    ledger = Ledger(tmp_path / "run" / "ledger.sqlite", cfg)
    fake = FakeClient(ledger, cfg, [{"stage": "S8", "text": fixed_reply}])
    P = Pipeline(cfg, clients={"teacher": fake})
    it = P.store.item("doi-lint-fix")
    it.state.update(stage="S6I", status="active", attempts={"S5G:job": 2})
    env = it.p("task", "environment")
    env.mkdir(parents=True)
    (env / "Dockerfile").write_text("FROM python:3.11-slim\nRUN pip install numpy\n")
    write_json(it.p("_spec", "spec.json"), {"image": {"base": "python:3.11-slim", "packages": ["numpy"], "notes": "py"}})
    it.save()

    res = taskimage.lint_failure(["pip: expected an exact version pin, got 'numpy'"])
    monkeypatch.setattr(taskimage, "build", lambda *args, **kwargs: res)
    stages_a.s6i(P, it)
    it.load()
    assert it.state["stage"] == "S6I" and it.state["status"] == "active"
    assert it.state["dockerfile_lint_repaired"] is True
    assert not it.state.get("image_retry_used")
    assert "numpy==1.26.4" in (env / "Dockerfile").read_text()
    rec = read_json(it.p("S6I_lint_repair.json"))
    assert rec["ok"] is True
    assert len(fake.log) == 1
    assert fake.log[-1]["effort"] == "low"


def test_s6i_dockerfile_lint_repair_invalid_falls_through(tmp_path, monkeypatch):
    bad_reply = (
        "=== FILE: task/environment/Dockerfile ===\n"
        "FROM python:latest\n"
        "RUN pip install numpy\n"
        "=== END ===\n"
    )
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "taskimage": {"enabled": True},
        "code": {"dockerfile_lint_repair": True, "authoring_max_jobs": 1},
    })
    ledger = Ledger(tmp_path / "run" / "ledger.sqlite", cfg)
    fake = FakeClient(ledger, cfg, [{"stage": "S8", "text": bad_reply}])
    P = Pipeline(cfg, clients={"teacher": fake})
    it = P.store.item("doi-lint-bad")
    it.state.update(stage="S6I", status="active", attempts={"S5G:job": 1})
    env = it.p("task", "environment")
    env.mkdir(parents=True)
    orig = "FROM python:3.11-slim\nRUN pip install numpy\n"
    (env / "Dockerfile").write_text(orig)
    write_json(it.p("_spec", "spec.json"), {"image": {"base": "python:3.11-slim", "packages": ["numpy"], "notes": "py"}})
    it.save()

    res = taskimage.lint_failure(["pip: expected an exact version pin, got 'numpy'"])
    monkeypatch.setattr(taskimage, "build", lambda *args, **kwargs: res)
    stages_a.s6i(P, it)
    it.load()
    assert (env / "Dockerfile").read_text() == orig  # unchanged on rejected repair
    assert read_json(it.p("S6I_lint_repair.json"))["ok"] is False
    assert it.state["status"] == "dropped" and "image_build_failed:lint" in it.state["reason"]


def test_budget_item_review_usd_cap_and_index(tmp_path):
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "budget": {"daily_usd_total": 500.0, "item_review_usd_cap": 10.0, "item_usd_cap": 25.0},
    })
    ledger = Ledger(tmp_path / "run" / "ledger.sqlite", cfg)
    # Verify calls_item_stage index was created
    with ledger._db() as db:
        idxs = {r[1] for r in db.execute("PRAGMA index_list(calls)")}
    assert "calls_item_stage" in idxs

    # Reserve and settle $7 on S9R for item A
    c1 = ledger.reserve("claude-opus-5-5", "S9R", "itemA", True, est_usd=6.0)
    ledger.settle(c1, 7.0, status="ok")
    # The next estimate is clamped to the remaining $3. Both settled and outstanding spend count.
    call = ledger.reserve("claude-opus-5-5", "S9R", "itemA", True, est_usd=5.0)
    with ledger._db() as db:
        assert db.execute("SELECT est_usd FROM calls WHERE id=?", (call,)).fetchone() == (3.0,)
    with pytest.raises(BudgetStop) as exc:
        ledger.reserve("claude-opus-5-5", "S9R", "itemA", True, est_usd=5.0)
    assert exc.value.reason == "item_review_usd"
    # Other items and non-review stages are unaffected
    c2 = ledger.reserve("claude-opus-5-5", "S9R", "itemB", True, est_usd=6.0)
    assert c2 > 0
    c3 = ledger.reserve("claude-opus-5-5", "S8", "itemA", True, est_usd=2.0)
    assert c3 > 0


def test_pipeline_drops_item_on_item_review_usd_cap(tmp_path, monkeypatch):
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "budget": {"daily_usd_total": 500.0, "item_review_usd_cap": 10.0},
    })
    P = Pipeline(cfg, clients={})
    it = P.store.item("doi-rev-cap")
    it.state.update(stage="S9R", status="active")
    it.save()

    rec = {"reservation_key": "review-retry"}
    save = lambda row: write_json(it.p("retry.json"), row)
    reserve = lambda: P.ledger.reserve_job(rec, save, "opus", "S9R", it.item_id, 1)
    rec["ledger_call"] = reserve()
    P.ledger.cancel_unstarted(rec)
    other = P.ledger.reserve("opus", "S9R", it.item_id, True, est_usd=10)
    P.ledger.settle(other, 10)
    monkeypatch.setitem(__import__("tbsgen.pipeline", fromlist=["HANDLERS"]).HANDLERS,
                        "S9R", lambda pipeline, item: reserve())
    res = P.step(it)
    assert read_json(it.p("retry.json"))["state"] == "cancelled_unstarted"
    assert res == "ok"  # model stays available for other items
    it.load()
    assert it.state["status"] == "dropped" and it.state["reason"] == "item_review_usd_cap"


def test_early_stop_medium_preserves_wave():
    cfg = _cfg(ds4_teacher_on_medium=True, ds4_teacher_early_stop=True)
    runs = [_r("glm", "pass")] * 2 + [_r("glm", "fail")] * 2
    assert calib.ds4_plan(runs, cfg) == ("run", "teacher", 2)


def _lint_item(tmp_path, monkeypatch, reply=""):
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "code": {"dockerfile_lint_repair": True, "authoring_max_jobs": 1},
        "budget": {"daily_usd_total": 100},
    })
    pipeline = Pipeline(cfg, clients={})
    client = FakeClient(pipeline.ledger, cfg, [{"stage": "S8", "text": reply}])
    pipeline._clients["repair"] = client
    item = pipeline.store.item("repair")
    item.state.update(stage="S6I", status="active", attempts={"S5G:job": 1})
    item.p("task/environment").mkdir(parents=True)
    item.p("task/environment/Dockerfile").write_text("FROM python:3.11-slim\nRUN pip install numpy\n")
    write_json(item.p("_spec/spec.json"), {"image": {"base": "python:3.11-slim"}})
    item.save()
    monkeypatch.setattr(taskimage, "build", lambda *a, **kw: taskimage.lint_failure(["unpinned"]))
    return pipeline, item, client


@pytest.mark.parametrize("refusal", ["budget", "item_budget", "no_price", "stopped", "breaker", "no_dockerfile", "missing_flag"])
def test_lint_repair_admission(tmp_path, monkeypatch, refusal):
    patch = "=== FILE: task/environment/Dockerfile ===\nFROM python:3.11-slim\n=== END ===\n"
    pipeline, item, client = _lint_item(tmp_path, monkeypatch, patch)
    if refusal == "stopped":
        pipeline.stopped_models.add(client.name)
    elif refusal == "breaker":
        pipeline.ledger.open_breaker(client.name, "unavailable")
    elif refusal == "budget":
        pipeline.cfg["budget"]["daily_calls_per_model"][client.name] = 0
    elif refusal == "item_budget":
        pipeline.cfg["budget"]["item_usd_cap"] = 0.01
        pipeline.cfg["models"]["prices"][client.name] = {"in": 5, "out": 25}
        client.real = True
    elif refusal == "no_price":
        client.name = "unpriced"
        client.real = True  # exercise real pricing and ledger paths with offline transport
    elif refusal == "missing_flag":
        del pipeline.cfg["code"]["dockerfile_lint_repair"]
    else:
        item.p("task/environment/Dockerfile").unlink()
    result = pipeline.step(item)
    assert not item.load().state.get("dockerfile_lint_repaired")
    assert not client.log
    assert result == "ok"
    assert item.state["status"] == "dropped"
    assert item.state["image_retry_used"]


def test_lint_repair_replays_partial_install(tmp_path, monkeypatch):
    patch = ("=== FILE: task/environment/Dockerfile ===\nFROM python:3.12-slim\n=== END ===\n"
             "=== FILE: _spec/image_base.txt ===\npython:3.12-slim\n=== END ===\n")
    pipeline, item, client = _lint_item(tmp_path, monkeypatch, patch)
    spec_path = item.p("_spec/spec.json")
    def crash(path, obj, *args, **kwargs):
        if path == spec_path:
            raise OSError("worker interrupted")
        return write_json(path, obj, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(stages_a, "write_json", crash)
        with pytest.raises(OSError, match="worker interrupted"):
            stages_a.s6i(pipeline, item)
    assert "3.12" in item.p("task/environment/Dockerfile").read_text()
    assert read_json(spec_path)["image"]["base"] == "python:3.11-slim"
    assert not read_json(item.p("S6I_lint_repair.json"), {}).get("ok")
    stages_a.s6i(pipeline, item)
    assert read_json(spec_path)["image"]["base"] == "python:3.12-slim"
    assert read_json(item.p("S6I_lint_repair.json"))["ok"]
    assert len(client.log) == 1 and item.load().state["stage"] == "S6I"


def test_lost_response_keeps_estimate_after_reauthor_exhausted(tmp_path, monkeypatch):
    pipeline, item, client = _lint_item(tmp_path, monkeypatch)
    client.real = True
    pipeline.cfg["models"]["prices"][client.name] = {"in": 5, "out": 25}
    client.script = [{"stage": "S8", "error": "network"}]
    pipeline.step(item)
    with pipeline.ledger._db() as db:
        [(estimate, charge)] = db.execute("SELECT est_usd, usd FROM calls").fetchall()
    assert charge == estimate and estimate > 0
    assert item.load().state["image_retry_used"] and item.state["status"] == "dropped"
    item.state.pop("image_retry_used")
    item.goto("S6I", "resume same job")
    pipeline.step(item)
    assert len(client.log) == 1


def test_charged_failure_has_no_paid_retry(tmp_path, monkeypatch):
    from tbsgen import retry
    pipeline, item, client = _lint_item(tmp_path, monkeypatch)
    client.real = True
    pipeline.cfg["models"]["prices"][client.name] = {"in": 5, "out": 25}
    client.script = [{"stage": "S8", "error": "stream", "usage": {"input_tokens": 300}}]
    pipeline.step(item)
    assert retry.policy_for("S6I", item.state["status"], item.state["reason"], pipeline.cfg) is None
    assert len(client.log) == 1


def test_changed_manifest_cannot_buy_second_repair(tmp_path, monkeypatch):
    pipeline, item, client = _lint_item(tmp_path, monkeypatch)
    client.real = True
    pipeline.cfg["models"]["prices"][client.name] = {"in": 5, "out": 25}
    client.script = [{"stage": "S8", "error": "stream", "usage": {"input_tokens": 300}}]
    pipeline.step(item)
    item.p("task/environment/requirements.txt").write_text("numpy==2.2.0")
    # Reopen the same job as an operator would, including with fresh retry state.
    for flag in ("image_retry_used", "dockerfile_lint_repaired"):
        item.state.pop(flag, None)
    item.goto("S6I", "resume")
    pipeline.step(item)
    assert len(client.log) == 1
    assert item.load().state["image_retry_used"]


@pytest.mark.parametrize("received", [True, False])
def test_lint_repair_crash_at_response(tmp_path, monkeypatch, received):
    patch = "=== FILE: task/environment/Dockerfile ===\nFROM python:3.11-slim\n=== END ===\n"
    pipeline, item, client = _lint_item(tmp_path, monkeypatch, patch)
    calls = []
    chat = client.chat
    def send(*args, **kwargs):
        calls.append(kwargs)
        response = chat(*args, **kwargs)
        if not received and len(calls) == 1:
            raise KeyboardInterrupt
        return response
    monkeypatch.setattr(client, "chat", send)
    with monkeypatch.context() as m:
        if received:
            def crash(*args):
                raise KeyboardInterrupt
            m.setattr(stages_a, "save_raw", crash)
        with pytest.raises(KeyboardInterrupt):
            stages_a.s6i(pipeline, item)
    pipeline.step(item)
    assert len(calls) == 1
    assert item.load().state["status"] == ("active" if received else "dropped")
    if not received:
        assert item.state["image_retry_used"]
    if received:
        assert read_json(item.p("S6I_lint_repair.json"))["ok"]

@pytest.mark.parametrize("boundary", ["before_reservation", "ledger_sent"])
def test_lint_repair_restart_at_reservation(tmp_path, monkeypatch, boundary):
    patch = "=== FILE: task/environment/Dockerfile ===\nFROM python:3.11-slim\n=== END ===\n"
    pipeline, item, client = _lint_item(tmp_path, monkeypatch, patch)
    client.real = True
    pipeline.cfg["models"]["prices"][client.name] = {"in": 5, "out": 25}
    reserve = pipeline.ledger.reserve
    def stop(*args, **kwargs):
        if boundary == "ledger_sent":
            reserve(*args, **kwargs)
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(pipeline.ledger, "reserve", stop)
        with pytest.raises(KeyboardInterrupt):
            stages_a.s6i(pipeline, item)
    pipeline.step(item)
    if boundary == "before_reservation":
        assert item.load().state.get("dockerfile_lint_repaired")
        assert len(client.log) == 1
    else:
        assert item.load().state["image_retry_used"] and item.state["status"] == "dropped"
        assert not client.log
        with pipeline.ledger._db() as db:
            [(estimate, charge, status)] = db.execute("SELECT est_usd, usd, status FROM calls").fetchall()
        assert charge == estimate and estimate > 0 and status == "error"


@pytest.mark.parametrize("partial,edited", [(True, "Dockerfile"), (True, "requirements.txt"),
                                           (False, "Dockerfile"), (False, "requirements.txt")])
def test_lint_replay_preserves_newer_edit(tmp_path, monkeypatch, partial, edited):
    patch = ("=== FILE: task/environment/Dockerfile ===\nFROM python:3.12-slim\n=== END ===\n"
             "=== FILE: _spec/image_base.txt ===\npython:3.12-slim\n=== END ===\n")
    p, it, client = _lint_item(tmp_path, monkeypatch, patch)
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        if partial:
            original = stages_a.write_json
            def write(path, obj, **kwargs):
                if path == it.p("_spec/spec.json"):
                    interrupt()
                original(path, obj, **kwargs)
            m.setattr(stages_a, "write_json", write)
        else:
            m.setattr(stages_a, "save_raw", interrupt)
        with pytest.raises(KeyboardInterrupt):
            p.step(it)
    changed = it.p("task/environment", edited)
    changed.write_text("newer edit")
    p.step(it)
    assert changed.read_text() == "newer edit"
    assert it.load().state["image_retry_used"] and len(client.log) == 1


@pytest.mark.parametrize("limiting_cap", ["item", "day", "stage"])
def test_lint_repair_preserves_reauthor_admission(tmp_path, monkeypatch, limiting_cap):
    from test_codeagent import _agent_item

    P, it, _ = _agent_item(tmp_path, monkeypatch, {}, stage="S6I", authoring_max_jobs=2,
                           dockerfile_lint_repair=True, authoring_max_usd=2)
    it.state["attempts"] = {"S5G:job": 1}
    it.save()
    it.p("task/environment").mkdir(parents=True)
    it.p("task/environment/Dockerfile").write_text("FROM python:3.11-slim\nRUN pip install numpy\n")
    monkeypatch.setattr(taskimage, "build", lambda *a, **kw: taskimage.lint_failure(["unpinned"]))
    client = FakeClient(P.ledger, P.cfg, [{"stage": "S8", "error": "network"}])
    client.real = True
    P._clients["repair"] = client
    P.cfg["models"]["prices"][client.name] = {"in": 5, "out": 25}
    P.cfg["budget"]["est_usd_per_call"] = 1.5
    if limiting_cap == "item":
        P.cfg["budget"]["item_usd_cap"] = 2
    elif limiting_cap == "day":
        P.cfg["budget"]["daily_usd_total"] = 2
    else:
        P.cfg["budget"]["daily_usd_per_stage"]["S5G"] = 1.99
    P.step(it)
    assert not client.log
    assert it.load().state["stage"] == "S5G"
    P.step(it)
    if limiting_cap == "stage":
        assert it.load().state["reason"] == "budget:daily_stage"
    else:
        rec = read_json(it.p("S5G/run.json"))
        assert rec["launch_attempted"] and rec["est_usd"] == 2


def _repair_with_fallback(tmp_path, monkeypatch, reply):
    from test_codeagent import _agent_item

    p, it, _ = _agent_item(tmp_path, monkeypatch, {}, stage="S6I", authoring_max_jobs=2,
                           dockerfile_lint_repair=True, authoring_max_usd=2)
    it.state["attempts"] = {"S5G:job": 1}
    it.save()
    it.p("task/environment").mkdir(parents=True)
    it.p("task/environment/Dockerfile").write_text("FROM python:3.11-slim\nRUN pip install numpy\n")
    monkeypatch.setattr(taskimage, "build", lambda *a, **kw: taskimage.lint_failure(["unpinned"]))
    client = FakeClient(p.ledger, p.cfg, [reply], name=codeagent.stage_model(p.cfg, "S5G"))
    client.real = True
    p._clients["repair"] = client
    p.cfg["models"]["prices"][client.name] = {"in": 5, "out": 25}
    return p, it, client


def test_exhausted_lint_repair_auth_preserves_model_breaker(tmp_path, monkeypatch):
    p, it, client = _repair_with_fallback(tmp_path, monkeypatch, {"stage": "S8", "error": "auth"})
    p.cfg["code"]["authoring_max_jobs"] = 1
    p.step(it)
    assert len(client.log) == 1 and it.load().state["status"] == "dropped"
    assert p.ledger.breaker(client.name) is None


def test_exhausted_lint_repair_settles_actual_usage(tmp_path, monkeypatch):
    usage = {"input_tokens": 80, "output_tokens": 4000}
    p, it, client = _repair_with_fallback(tmp_path, monkeypatch, {"stage": "S8", "text": "invalid", "usage": usage})
    p.cfg["code"]["authoring_max_jobs"] = 1
    p.step(it)
    assert len(client.log) == 1 and it.load().state["status"] == "dropped"
    with p.ledger._db() as db:
        [(estimate, charge)] = db.execute("SELECT est_usd, usd FROM calls").fetchall()
    assert charge == pytest.approx(0.1004)
    assert estimate >= charge


@pytest.mark.parametrize("role,stage,name", [("spec", "S5G", "S5G_spec_repair"),
                                             ("repair", "S8", "S6I_lint_repair")])
def test_missing_repair_credential_skips_reservation(tmp_path, monkeypatch, role, stage, name):
    from tbsgen.models import TeacherClient

    p, it, _ = _lint_item(tmp_path, monkeypatch)
    p.cfg["models"]["teacher"].update(url="http://unused.invalid", key_env="TBS_TEST_REPAIR_KEY")
    monkeypatch.delenv("TBS_TEST_REPAIR_KEY", raising=False)
    p._clients[role] = TeacherClient(p.ledger, p.cfg)
    with pytest.raises(stages_a.RepairUnavailable, match="TBS_TEST_REPAIR_KEY"):
        stages_a._repair_response(p, it, role, stage, name, {"job": "a", "trial": "b"}, "repair", 4000)
    with p.ledger._db() as db:
        assert db.execute("SELECT count(*) FROM calls").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM breaker").fetchone() == (0,)


@pytest.mark.parametrize("enabled", [False, True])
def test_lint_reauthor_launches_with_sibling_hold(tmp_path, monkeypatch, enabled):
    usage = {"input_tokens": 80, "output_tokens": 4000}
    p, it, client = _repair_with_fallback(tmp_path, monkeypatch, {"stage": "S8", "text": "invalid", "usage": usage})
    p.cfg["code"]["dockerfile_lint_repair"] = enabled
    p.cfg["budget"]["daily_usd_total"] = 3.50
    p.step(it)
    p.ledger.reserve(client.name, "S8", "sibling", True, est_usd=1.45)
    p.step(it)
    assert it.load().state["reason"] == "S5G:agent_running"
    assert not client.log


@pytest.mark.parametrize("enabled", [False, True])
def test_spec_repair_preserves_s5g_infra_retry(tmp_path, monkeypatch, enabled):
    from test_codeagent import _agent_failure, _agent_item

    p, it, _ = _agent_item(tmp_path, monkeypatch, {}, stage="S5G", spec_repair=enabled)
    client = FakeClient(p.ledger, p.cfg, [])
    p._clients["spec"] = client
    p.step(it)
    _agent_failure(it, "S5G", "SyntheticApiError")
    p.step(it.load())
    run = read_json(it.p("S5G/run.json"))
    assert run["retry"]
    p.step(it.load())
    assert read_json(it.p("S5G/run.json"))["job_name"] != run["job_name"]
    assert not client.log


def test_one_repair_per_job_across_stages_despite_trial_spelling(tmp_path, monkeypatch):
    """A spec-repair journal for the same authoring job (trial path spelled with a trailing slash) consumes the
    job's single repair purchase: the S6I lint repair must not send a second request."""
    pipeline, item, client = _lint_item(tmp_path, monkeypatch)
    trial = str(item.p("S5G", "trial"))
    write_json(item.p("S5G/run.json"), {"trial": trial})
    write_json(item.p("S5G_result.json"), {"job": None})
    write_json(item.p("S5G_spec_repair-prior.json"), {
        "identity": {"job": None, "trial": trial + "/"}, "state": "response", "call_id": None})
    item.save()
    pipeline.step(item)
    assert client.log == []
    assert item.load().state["image_retry_used"]


def test_one_repair_per_named_job_across_stages(tmp_path, monkeypatch):
    pipeline, item, client = _lint_item(tmp_path, monkeypatch)
    write_json(item.p("S5G/run.json"), {"trial": str(item.p("S5G", "trial"))})
    write_json(item.p("S5G_result.json"), {"job": "tbsgen-repair-s5g1"})
    write_json(item.p("S5G_spec_repair-prior.json"), {
        "identity": {"job": "tbsgen-repair-s5g1", "trial": "/elsewhere/trial-x/"}, "state": "response",
        "call_id": None})
    item.save()
    pipeline.step(item)
    assert client.log == []
