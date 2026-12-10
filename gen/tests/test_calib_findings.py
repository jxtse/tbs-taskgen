"""Regression cases from the calibration cutover review."""
import json
from pathlib import Path

import pytest

from tbsgen import calib, retry, stages_b
from tbsgen.state import read_json, write_json
from test_calib_ds4 import _cfg, _r
from test_calib_ds4_review import _ds4_env
from test_calib_s9 import _finish, _runs, _trial
from test_retry_policy import item, pipeline


def test_infra_limit_drains_siblings():
    runs = [dict(_r("glm", None), wave=1) for _ in range(3)]
    runs += [dict(_r("glm", "infra"), wave=w) for w in range(1, 5)]
    assert calib.ds4_plan(runs, _cfg(infra_retries=1)) == ("wait", None, 0)


def test_api_outage_is_infra(tmp_path):
    for status, message, reward, outcome in [(503, "", 0, "infra"), (None, "rate limit exceeded", 0, "infra"),
                                              (503, "", 1, "pass")]:
        trial = _trial(tmp_path, reward=reward)
        (trial / "agent").mkdir(exist_ok=True)
        (trial / "agent/claude-code.txt").write_text(json.dumps(
            dict(type="result", api_error_status=status, result=message)))
        assert calib.classify_trial(trial)["outcome"] == outcome


def test_paid_quota_rollover(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    now = 1700000000
    book = {"paid_day": retry.today(now - 86400), "paid_count": 50}
    retry._maybe(p, it, now, p.cfg, book, False)
    assert retry._maybe(p, it, now + 600, p.cfg, book, False)["applied"]
    assert book["paid_count"] == 1


def test_first_retry_is_available(tmp_path):
    p = pipeline(tmp_path, retry=dict(classes={"model_error": dict(max_attempts=1, backoff=[10])}))
    item(p, "S8", "parked", "model_error:S8:server")
    assert retry.sweep(p, now=100, force=True)[0]["action"] == "scheduled"
    assert retry.sweep(p, now=101, force=True) == []
    assert retry.sweep(p, now=110, force=True)[0]["applied"]


@pytest.fixture(params=["watch", "run"])
def entry(request):
    return request.param


def test_parked_sibling_ingests(tmp_path):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    for rec in runs[-2:]:
        rec.update(state="remote_unknown", remote_route=True)
    write_json(it.p("calib", "runs.json"), runs)
    it.finish("parked", "remote_unknown: " + runs[-1]["job_name"])
    _finish(jobs, runs[0]["job_name"], reward=1)
    assert stages_b.poll_calibration(P, it)["action"] == "ingest"
    assert it.load().state["status"] == "parked"
    assert _runs(P, iid)[0]["outcome"] == "pass"
    P.cfg["calib"]["stale_remote_grace_s"] = 0
    for rec, status in [(runs[-1], "parked"), (runs[-2], "active")]:
        _finish(jobs, rec["job_name"], reward=1, cost=1)
        Path(rec["log"] + ".exit").write_text("0")
        assert stages_b.poll_calibration(P, it)["action"] == "reconciled_ingest"
        assert it.load().state["status"] == status


def test_paused_job_drains(tmp_path, entry):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    it.finish("paused", "budget:run_total_actual")
    _finish(jobs, runs[0]["job_name"], reward=1)
    if entry == "watch":
        assert iid in stages_b.watch_tick(P, only=[iid])["open"]
    else:
        P.run(only=[iid])
    assert _runs(P, iid)[0]["outcome"] == "pass"
    assert it.load().state["status"] == "paused"


def test_paused_proven_nonstart_settles_without_resuming(tmp_path):
    import shutil

    P, [iid], _, _ = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    failed = runs[-1]
    shutil.rmtree(failed["job_dir"])
    Path(failed["log"] + ".exit").write_text("1")
    it.finish("paused", "budget:run_total_actual")
    stages_b.watch_tick(P, only=[iid])
    assert _runs(P, iid)[-1]["cost_kind"] == "not_launched"
    assert it.load().state["status"] == "paused"


def test_s10_refuses_easy(tmp_path):
    from test_review_s9r import V, _env, _finish as finish_review, _to_label

    P, iid, jobs = _env(tmp_path, keep_labels=["easy"])
    _to_label(P, iid, jobs, seq=(1.0, 1.0))
    it = P.store.item(iid)
    [rec] = read_json(it.p("review", "runs.json"))
    finish_review(jobs, rec["job_name"], verdict=V("pass"))
    stages_b.watch_tick(P, only=[iid])
    assert stages_b._live_release(P, iid)["review"]["verdict"] == "pass"
    P.cfg["calib"]["policy"] = "ds4"
    stages_b.s10(P, it)
    assert stages_b._live_release(P, iid) is None
    assert it.load().state["stage"] == "S9"


def test_legacy_medium_requires_rescore(tmp_path):
    from test_review_s9r import V, _env, _finish as finish_review, _to_label

    P, iid, jobs = _env(tmp_path)
    _to_label(P, iid, jobs, seq=(1.0, 0.0))
    it = P.store.item(iid)
    assert it.state["calib_label"] == "unstable"
    [rec] = read_json(it.p("review", "runs.json"))
    finish_review(jobs, rec["job_name"], verdict=V("pass"))
    stages_b.ingest(P, it, rec["job_dir"])
    P.cfg["calib"]["policy"] = "ds4"
    stages_b.s9r(P, it)
    assert it.load().state["stage"] == "S9"
    assert stages_b._live_release(P, iid) is None


def test_previously_migrated_medium_requires_rescore(tmp_path):
    P, [iid], _, _ = _ds4_env(tmp_path)
    it = P.store.item(iid)
    it.state.update(stage="S10", status="active", calib_label="unstable")
    calib.migrate_label(P.cfg, it.state)
    it.save()
    stages_b.s10(P, it)
    assert it.load().state["stage"] == "S9"
    assert stages_b._live_release(P, iid) is None


def test_abandoned_job_keeps_estimate(tmp_path, monkeypatch):
    from test_calib_ds4_review import _settled

    P, [iid], _, _ = _ds4_env(tmp_path)
    P.run()
    monkeypatch.setattr(calib, "stop_job", lambda *_: False)
    it = P.store.item(iid)
    stages_b.finish_job_stage(P, it, "dropped", "operator drop")
    assert all(usd == 30 for usd, _, _ in _settled(P, iid))
    assert stages_b.running_jobs(P)
    assert it.load().state["pending_job_finish"]["status"] == "dropped"


def test_abandoned_partial_trials_preserve_unknown_cost(tmp_path, monkeypatch):
    from test_calib_ds4_review import _settled

    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    for rec in runs[:2]:
        jd = jobs / rec["job_name"]
        (jd / "result.json").unlink()
        _trial(jd, cost=2.5)
    _trial(jobs / runs[1]["job_name"], cost=None, name="another_attempt")
    monkeypatch.setattr(calib, "session_alive", lambda *_: False)
    stages_b.finish_job_stage(P, it, "dropped", "operator drop")
    assert [usd for usd, _, _ in _settled(P, iid)][:2] == [2.5, 30]


@pytest.mark.parametrize("entrypoint", ["auto", "manual", "budget_resume"])
def test_stale_intent_cancelled(tmp_path, entrypoint):
    P, [iid], _, _ = _ds4_env(tmp_path, allow_submit=False)
    it = P.store.item(iid)
    P.cfg["calib"]["policy"] = "sequential"
    stages_b.s9(P, it)
    [old] = _runs(P, iid)
    P.cfg["calib"].update(policy="ds4", allow_submit=True)
    it.goto("S9", "cutover")
    if entrypoint == "manual":
        with pytest.raises(ValueError, match="current ds4"):
            stages_b.manual_launch(P, it, old["job_name"], old["n"])
    else:
        if entrypoint == "budget_resume":
            write_json(it.p("calib", "runs.json"), [dict(old, state="cancelled_unstarted")])
        stages_b.s9(P, it)
    assert _runs(P, iid)[0]["state"] == "cancelled_unstarted"
    assert not Path(old["job_dir"]).exists()


def test_harbor_retry_selects_final_trial(tmp_path):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    rec = _runs(P, iid)[0]
    jd = _finish(jobs, rec["job_name"], reward=0, cost=1, exc="EnvironmentStartTimeoutError")
    final = _trial(jd, reward=1, cost=2, name="trial__z")
    for trial, hour in [(jd / "trial__a", "01"), (final, "04")]:
        path = trial / "result.json"
        write_json(path, dict(read_json(path), started_at=f"2026-11-09T{hour}:00:00Z"))
    stages_b.ingest(P, P.store.item(iid), str(jd))
    got = _runs(P, iid)[0]
    assert (got["outcome"], got["cost_usd"]) == ("pass", 3)


def test_release_uses_planner_cohort(tmp_path):
    P, [iid], _, _ = _ds4_env(tmp_path)
    it = P.store.item(iid)
    runs = [_r("glm", o) for o in ("pass", "pass", "fail", "fail")]
    runs += [_r("teacher", "fail"), _r("teacher", "fail")]
    for i, run in enumerate(runs):
        run.update(job_name=f"job{i}", pkg_sha=calib.pkg_sha(it.p("pkg")), epoch=0)
    runs.insert(0, dict(runs[-1], policy="sequential", job_name="obsolete", outcome="pass"))
    write_json(it.p("calib", "runs.json"), runs)
    it.state.update(stage="S10", status="active", calib_label="medium", calib_counts={"ds_n": 99})
    it.save()
    stages_b.s10(P, it)
    manifest = stages_b._live_release(P, iid)
    assert manifest["calib_counts"]["ds_n"] == 4
    assert [r["job_name"] for r in manifest["calib_runs"]] == [r["job_name"] for r in runs[1:]]


@pytest.fixture(params=["hash", "epoch"])
def mutation(request):
    return request.param


def test_same_limits_require_package_identity(tmp_path, mutation):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    for rec in _runs(P, iid):
        _finish(jobs, rec["job_name"], reward=1)
        stages_b.ingest(P, it, rec["job_dir"])
    if mutation == "hash":
        it.p("pkg", "instruction.md").write_text("Replacement task")
    else:
        it.state["calib_epoch"] = 1
        it.save()
    stages_b.s9(P, it)
    assert it.load().state["status"] == "waiting"
    assert len(_runs(P, iid)) == 8


def test_newer_pending_wave_cannot_hide_outage():
    runs = [_r("glm", "infra", wave=w) for w in (1, 2)]
    runs.append(_r("glm", None, wave=3))
    assert calib.ds4_plan(runs, _cfg(infra_retries=1)) == ("wait", None, 0)


def test_reserved_local_attempt_holds_slot(tmp_path, monkeypatch):
    P, [iid], _, _ = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    rec = _runs(P, iid)[0]
    rec.update(state="reserved", launch_attempted=1)
    write_json(it.p("calib", "runs.json"), [rec])
    it.finish("paused", "budget")
    assert stages_b.paused_jobs(P, it)
    monkeypatch.setattr(calib, "session_alive", lambda *_: True)
    monkeypatch.setattr(calib, "stop_job", lambda *_: False)
    stages_b.finish_job_stage(P, it, "dropped", "operator")
    assert stages_b.running_jobs(P) == [rec["job_name"]]
    Path(rec["log"] + ".exit").write_text("1")
    stages_b.poll_calibration(P, it)
    assert not stages_b.running_jobs(P)
    assert it.load().state["status"] == "dropped"


def test_paused_unknown_drains_siblings(tmp_path):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    for rec in runs[:2]:
        rec.update(state="remote_unknown", remote_route=True)
    write_json(it.p("calib", "runs.json"), runs)
    it.finish("paused", "budget")
    P.cfg["calib"]["stale_remote_grace_s"] = 0
    _finish(jobs, runs[1]["job_name"], reward=1, cost=1)
    Path(runs[1]["log"] + ".exit").write_text("0")
    Path(runs[-1]["log"] + ".exit").write_text("1")
    for _ in range(2):
        stages_b.poll_calibration(P, it)
    assert [r["outcome"] for r in _runs(P, iid)] == [None, "pass", None, "infra"]
    assert it.load().state["status"] == "paused"


@pytest.mark.parametrize("second_reward,expected", [(0, "infra"), (1, "pass")])
def test_finished_retry_drains(tmp_path, second_reward, expected):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    jd = _finish(jobs, runs[0]["job_name"], reward=1, cost=1)
    trial = _trial(jd, reward=second_reward, cost=2, name="retry") / "result.json"
    result = read_json(trial)
    result["agent_execution"]["finished_at"] = "2026-11-09T04:00:00Z"
    write_json(trial, result)
    _finish(jobs, runs[1]["job_name"], reward=0, cost=1)
    it.finish("paused", "budget")
    for _ in range(2):
        stages_b.poll_calibration(P, it)
    first, sibling = _runs(P, iid)[:2]
    assert (first["outcome"], first.get("cost_usd"), sibling["outcome"]) == (expected, 3, "fail")
    if second_reward == 0:
        assert first["result_type"] == "ambiguous_retry"


def test_rescore_binds_only_source_package(tmp_path, monkeypatch):
    P, [iid], _, _ = _ds4_env(tmp_path)
    it = P.store.item(iid)
    runs = [_r("glm", "pass", pkg_sha=sha, epoch=epoch, job_name=str(i))
            for i, (sha, epoch) in enumerate([("other", 0), ("source", 1), ("source", 0)])]
    write_json(it.p("calib", "runs.json"), runs)
    it.state["rescore_pending"] = dict(source_sha="source", source_epoch=0)
    checked = []

    def rescore(cfg, directory, cohort):
        checked.extend(r["job_name"] for r in cohort)
        return dict(keep=True, checked=len(cohort), missing=[], changed=[], details=[])

    monkeypatch.setattr(stages_b.review, "rescore_item", rescore)
    stages_b._rescore_pending(P, it)
    assert checked == ["2"]
    assert stages_b._package_runs(it, _runs(P, iid)) == [_runs(P, iid)[2]]


def test_normal_result_with_quota_words(tmp_path):
    trial = _trial(tmp_path, reward=0)
    (trial / "agent").mkdir(exist_ok=True)
    (trial / "agent/claude-code.txt").write_text(json.dumps(
        dict(type="result", subtype="success", result="Processed 429 rows within quota.")))
    assert calib.classify_trial(trial)["outcome"] == "fail"


def test_frontier_manifest_counts_teacher_infra(tmp_path, monkeypatch):
    P, [iid], _, _ = _ds4_env(tmp_path)
    it = P.store.item(iid)
    runs = [_r("glm", "fail") for _ in range(4)]
    runs.extend(_r("teacher", outcome) for outcome in ("infra", "fail", "fail"))
    for i, rec in enumerate(runs):
        rec.update(pkg_sha=calib.pkg_sha(it.p("pkg")), epoch=0, job_name=f"job{i}")
    runs.append(dict(runs[-1], pkg_sha="old", job_name="old"))
    write_json(it.p("calib", "runs.json"), runs)
    it.state.update(stage="S10", status="active", calib_label="frontier")
    it.save()
    monkeypatch.setattr(stages_b, "review_gate", lambda *_: None)
    stages_b._release_reviewed(P, it, None, [])
    record = stages_b._live_release(P, iid)
    assert record["frontier"]["teacher_runs"] == 3
    assert record["frontier"]["teacher_infra"] == 1
    assert len(record["calib_runs"]) == 6


def test_unpublished_regate_preserves_s8_repair(tmp_path, monkeypatch):
    P = pipeline(tmp_path)
    it = item(P, "S8", "active", "")
    it.state.update(repair_from="gates:reference", regen_6c=True, repair_rounds=1)
    it.save()
    write_json(it.p("thresholds.json"), {"thresholds": {}})
    write_json(it.p("gates/attempt-2.json"), dict(attempt=2, ok=False, probe_policy_version=2, blocking=["reference"]))
    assert stages_b.migrate_probe_report(P, it)
    assert it.state["regen_6c"] and it.state["repair_from"] == "gates:reference"
    assert it.state["gates_attempt"] is None
    it.goto("S7", "remeasured")
    write_json(it.p("_spec/spec.json"), {"depgraph": {}})
    monkeypatch.setattr(stages_b.gates, "run_gates", lambda *_: dict(ok=False, blocking=["reference"]))
    stages_b.s7(P, it)
    assert it.state["stage"] == "S8"

    class OrdinaryRepair(Exception):
        pass
    def client(role):
        assert role == "repair"
        raise OrdinaryRepair
    monkeypatch.setattr(P, "client", client)
    with pytest.raises(OrdinaryRepair):
        stages_b.s8(P, it)
    assert it.state["repair_rounds"] == 1



def _stale_gate(it):
    write_json(it.p("thresholds.json"), {"thresholds": {}})
    write_json(it.p("gates/attempt-1.json"), {"attempt": 1})
    it.state["gates_attempt"] = 1
    it.save()


def test_regate_drains_entire_student_wave(tmp_path):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    _stale_gate(it)
    assert P.step(it) == "ok"
    for index, rec in enumerate(runs):
        assert stages_b.job_stage(it) == "S9"
        assert it.state["status"] == "waiting"
        assert set(stages_b.running_jobs(P)) == {r["job_name"] for r in runs[index:]}
        _finish(jobs, rec["job_name"], reward=1, cost=1)
        assert P.step(it) == "ok"
        it.load()
    assert (it.state["stage"], it.state["status"]) == ("S6A_run", "active")
    assert not stages_b.running_jobs(P)



@pytest.mark.parametrize("status", ["waiting", "paused"])
def test_stale_gate_drains_sibling_before_remote_hold(tmp_path, status):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    runs[0].update(state="remote_unknown", remote_route=True)
    write_json(it.p("calib/runs.json"), runs)
    it.state["status"] = status
    _stale_gate(it)
    _finish(jobs, runs[1]["job_name"], reward=1, cost=2)
    assert P.step(it) == "ok"
    assert _runs(P, iid)[1]["cost_usd"] == 2
    assert P.step(it.load()) == "skipped"
    assert stages_b.job_stage(it) == "S9"



def test_regate_recovers_named_base_ds4_runs(tmp_path, monkeypatch):
    P, [iid], _, _ = _ds4_env(tmp_path)
    it = P.store.item(iid)
    runs = [_r("glm", "pass", n=i, item=iid, model="student", epoch=0, job_name=f"student-{i}",
               job_dir=f"/jobs/student-{i}", result_type="pass", cost_usd=1, cost_kind="reported")
            for i in range(1, 9)]
    # c6107c5 _write_calib_summary stored job metadata and reward, with limits only on runs.json.
    rows = [{k: r[k] for k in ("who", "n", "model", "job_name", "outcome", "result_type", "minutes",
                                  "cost_usd", "cost_kind", "job_dir", "policy", "epoch")} | {"reward": 1}
            for r in runs[:-1]]
    rows.append(rows[4].copy())
    rows[5]["epoch"] = 1
    runs[6]["pkg_sha"] = "different"
    write_json(it.p("calib/summary.json"), dict(item_id=iid, epoch=0, pkg_sha="source", label="easy",
               policy=calib.policy_tag(P.cfg), runs=rows))
    write_json(it.p("calib/runs.json"), runs)
    it.state["rescore_pending"] = dict(reason="regate", source_sha="source", source_epoch=0)
    monkeypatch.setattr(stages_b.review, "rescore_item", lambda cfg, directory, cohort:
                        dict(keep=True, checked=len(cohort), missing=[], changed=[], details=[]))
    stages_b._rescore_pending(P, it)
    retained = stages_b._package_runs(it, _runs(P, iid))
    assert [r["n"] for r in retained] == [1, 2, 3, 4]
    assert calib.ds4_plan(retained, P.cfg) == ("label", "easy", 0)



@pytest.mark.parametrize("reward,expected", [(1, "pass"), (0, "infra")])
def test_malformed_retry_time_settles_all_costs(tmp_path, reward, expected):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    first = _runs(P, iid)[0]
    jd = _finish(jobs, first["job_name"], reward=1, cost=1)
    path = _trial(jd, reward=reward, cost=2, name="retry") / "result.json"
    write_json(path, dict(read_json(path), started_at="invalid"))
    assert stages_b.poll_calibration(P, it)["action"] == "ingest"
    settled = _runs(P, iid)[0]
    assert (settled["outcome"], settled["cost_usd"]) == (expected, 3)


def test_rescore_retains_teacher_infra(tmp_path):
    P, [iid], _, _ = _ds4_env(tmp_path)
    it = P.store.item(iid)
    runs = [_r("teacher", result, n=n, pkg_sha="source", epoch=0, job_name=f"teacher-{n}",
               result_type="infra" if result == "infra" else "fail_no_output")
            for n, result in enumerate(("fail", "infra", "fail"), 1)]
    write_json(it.p("calib/runs.json"), runs)
    it.state["rescore_pending"] = dict(source_sha="source", source_epoch=0)
    stages_b._rescore_pending(P, it)
    retained = stages_b._package_runs(it, _runs(P, iid))
    assert [r["outcome"] for r in retained] == ["fail", "infra", "fail"]
    evidence = calib.frontier_evidence(retained, P.cfg)
    assert (evidence["teacher_runs"], evidence["teacher_decisive"], evidence["teacher_infra"]) == (3, 2, 1)
