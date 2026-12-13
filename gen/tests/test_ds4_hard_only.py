"""Tests for Option B hard-only ds4 calibration and easy-prior queue ordering:
- calib.ds4_keep_medium=False (drop medium items, skip teacher/S9R/S10)
- calib.ds4_student_early_stop=True (settle & stop remaining student runs once ds_pass >= ds4_medium_min)
- calib.ds4_drop_teacher_all_pass=True (drop 0-1/4 student items where teacher passed every run, e.g. 2/2)
- schedule.easy_priors_path (prioritize targets with lower historical shrunk easy rate)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tbsgen import calib, review, stages_b
from tbsgen.config import load_config
from tbsgen.pipeline import Pipeline
from tbsgen.state import read_json, write_json

from test_calib_ds4 import LIMITS, _cfg, _ds4_env, _finish, _r, _runs, watch_tick


def test_config_validation_hard_only_flags():
    with pytest.raises(ValueError, match="ds4_keep_medium = false"):
        load_config(overrides={"calib": {"ds4_student_early_stop": True, "ds4_keep_medium": True}})
    with pytest.raises(ValueError, match="cannot be combined"):
        load_config(overrides={"calib": {"ds4_drop_teacher_all_pass": True, "ds4_teacher_early_stop": True}})
    with pytest.raises(ValueError, match="ds4_teacher_runs >= 2"):
        load_config(overrides={"calib": {"ds4_drop_teacher_all_pass": True, "ds4_teacher_runs": 1}})
    with pytest.raises(ValueError, match="must be a boolean"):
        load_config(overrides={"calib": {"ds4_keep_medium": "no"}})
    # Valid hard-only combination loads cleanly.
    cfg = load_config(overrides={"calib": {
        "policy": "ds4",
        "ds4_keep_medium": False,
        "ds4_student_early_stop": True,
        "ds4_drop_teacher_all_pass": True,
    }})
    assert calib.keep_labels(cfg) == {"hard", "frontier"}
    assert not review.reviewable(cfg, "medium")
    assert not review.reviewable(cfg, "teacher_easy")
    assert review.reviewable(cfg, "hard")
    assert review.reviewable(cfg, "frontier")


def test_ds4_keep_medium_false_skips_teacher():
    cfg = _cfg(ds4_keep_medium=False, ds4_teacher_on_medium=True)
    assert calib.keep_labels(cfg) == {"hard", "frontier"}
    runs_2 = [_r("glm", "pass"), _r("glm", "pass"), _r("glm", "fail"), _r("glm", "fail")]
    assert calib.ds4_plan(runs_2, cfg) == ("label", "medium", 0)
    runs_1 = [_r("glm", "pass"), _r("glm", "fail"), _r("glm", "fail"), _r("glm", "fail")]
    assert calib.ds4_plan(runs_1, cfg) == ("run", "teacher", 2)


def test_ds4_student_early_stop_plan():
    cfg = _cfg(ds4_keep_medium=False, ds4_student_early_stop=True)
    pend = lambda n: dict(_r("glm", None, n=n), state="launched")
    # 2 passes + 2 still running -> immediately medium (no wait for remaining 2)
    runs = [_r("glm", "pass", n=1), _r("glm", "pass", n=2), pend(3), pend(4)]
    assert calib.ds4_plan(runs, cfg) == ("label", "medium", 0)
    # 1 pass + 2 fail + 1 pending -> must wait
    runs_wait = [_r("glm", "pass", n=1), _r("glm", "fail", n=2), _r("glm", "fail", n=3), pend(4)]
    assert calib.ds4_plan(runs_wait, cfg) == ("wait", None, 0)
    # 2 passes + 2 infra (even with infra_retries=0) -> still medium, not infra park
    cfg_park = _cfg(ds4_keep_medium=False, ds4_student_early_stop=True, infra_retries=0)
    runs_infra = [_r("glm", "pass", n=1), _r("glm", "pass", n=2), _r("glm", "infra", n=3), _r("glm", "infra", n=4)]
    assert calib.ds4_plan(runs_infra, cfg_park) == ("label", "medium", 0)
    # 4 passes -> still easy
    assert calib.ds4_plan([_r("glm", "pass", n=i) for i in range(1, 5)], cfg) == ("label", "easy", 0)


def test_ds4_drop_teacher_all_pass_plan():
    cfg = _cfg(ds4_keep_medium=False, ds4_drop_teacher_all_pass=True)
    base = [_r("glm", "fail", n=i) for i in range(1, 5)]
    # 2/2 teacher passes -> teacher_easy
    assert calib.ds4_plan(base + [_r("teacher", "pass", n=1), _r("teacher", "pass", n=2)], cfg) == (
        "label", "teacher_easy", 0
    )
    # 1/2 teacher pass -> hard
    assert calib.ds4_plan(base + [_r("teacher", "pass", n=1), _r("teacher", "fail", n=2)], cfg) == (
        "label", "hard", 0
    )
    # 0/2 teacher passes -> frontier
    assert calib.ds4_plan(base + [_r("teacher", "fail", n=1), _r("teacher", "fail", n=2)], cfg) == (
        "label", "frontier", 0
    )


def test_s9_ds4_early_stop_abandons_live_students_and_drops(tmp_path, monkeypatch):
    P, [iid], _counter, _jobs = _ds4_env(tmp_path, ds4_keep_medium=False, ds4_student_early_stop=True)
    it = P.store.item(iid)
    sha = calib.pkg_sha(it.p("pkg"))
    stopped: list[str] = []

    def fake_stop(_cfg, rec):
        stopped.append(rec["job_name"])
        return True

    monkeypatch.setattr(calib, "stop_job", fake_stop)
    monkeypatch.setattr(calib, "pending_launcher", lambda rec, *_a, **_k: rec.get("outcome") is None)
    monkeypatch.setattr(calib, "launcher_failed", lambda rec, _c: "stopped" if rec.get("stopped") else None)
    monkeypatch.setattr(calib, "launcher_died", lambda rec, _c: bool(rec.get("stopped")))

    runs = [
        dict(_r("glm", "pass", n=1), epoch=0, pkg_sha=sha, job_name="j1", job_dir=str(tmp_path / "j1")),
        dict(_r("glm", "pass", n=2), epoch=0, pkg_sha=sha, job_name="j2", job_dir=str(tmp_path / "j2")),
        dict(_r("glm", None, n=3), epoch=0, pkg_sha=sha, state="launched", job_name="j3", job_dir=str(tmp_path / "j3")),
        dict(_r("glm", None, n=4), epoch=0, pkg_sha=sha, state="launched", job_name="j4", job_dir=str(tmp_path / "j4")),
    ]
    for j in ("j1", "j2", "j3", "j4"):
        (tmp_path / j).mkdir(parents=True, exist_ok=True)
    write_json(it.p("calib", "runs.json"), runs)

    # First check reschedulable wakes an already-waiting item via the early-drop branch (not "run").
    assert calib.ds4_plan(stages_b._package_runs(it, runs), P.cfg) == ("label", "medium", 0)
    it.state.update(stage="S9", status="waiting")
    it.save()
    assert stages_b.reschedulable(P.cfg, it, P=P) is True

    # Now step S9: should stop j3 & j4 and drop the item immediately as medium.
    it.state.update(stage="S9", status="active")
    it.save()
    stages_b.s9(P, it)
    it.load()
    assert it.state["status"] == "dropped"
    assert it.state["calib_label"] == "medium"
    assert "ds4_keep_medium=false" in (it.state.get("reason") or "")
    assert set(stopped) == {"j3", "j4"}
    saved = read_json(it.p("calib", "runs.json"), [])
    abandoned = [r for r in saved if r.get("abandoned")]
    assert {r["job_name"] for r in abandoned} == {"j3", "j4"}


def test_s9_ds4_teacher_all_pass_drops_without_review(tmp_path):
    P, [iid], _counter, _jobs = _ds4_env(tmp_path, ds4_keep_medium=False, ds4_drop_teacher_all_pass=True)
    it = P.store.item(iid)
    sha = calib.pkg_sha(it.p("pkg"))
    runs = [
        dict(_r("glm", "fail", n=i), epoch=0, pkg_sha=sha, job_name=f"g{i}", job_dir=str(tmp_path / f"g{i}"))
        for i in range(1, 5)
    ] + [
        dict(_r("teacher", "pass", n=1), epoch=0, pkg_sha=sha, job_name="t1", job_dir=str(tmp_path / "t1")),
        dict(_r("teacher", "pass", n=2), epoch=0, pkg_sha=sha, job_name="t2", job_dir=str(tmp_path / "t2")),
    ]
    write_json(it.p("calib", "runs.json"), runs)
    it.state.update(stage="S9", status="active")
    it.save()
    stages_b.s9(P, it)
    it.load()
    assert it.state["status"] == "dropped"
    assert it.state["calib_label"] == "teacher_easy"
    assert "teacher solved every run" in (it.state.get("reason") or "")
    assert it.state["stage"] == "S9"


def test_schedule_easy_priors_orders_low_easy_targets_first(tmp_path):
    priors = tmp_path / "easy-priors.json"
    priors.write_text(json.dumps({
        "base_easy": 0.68,
        "by_group": {
            "hard-imaging": {"easy_shrunk": 0.44},
            "easy-math": {"easy_shrunk": 0.85},
        },
        "by_target": {
            "method:direct-hard": 0.35,
        },
    }))
    inv = tmp_path / "o70-inventory.json"
    inv.write_text(json.dumps({
        "target_group": {
            "method:img-a": "hard-imaging",
            "method:math-a": "easy-math",
        }
    }))
    cfg = load_config(overrides={
        "run": {"root": str(tmp_path / "run")},
        "schedule": {"order": "round_robin", "easy_priors_path": str(priors)},
        "diversity": {"o70_inventory": str(inv)},
    })
    P = Pipeline(cfg)
    P.ingest([
        {"doi": "10.1/math", "title": "Easy math paper", "_target": "method:math-a"},
        {"doi": "10.1/unk", "title": "Unknown group paper", "_target": "method:unknown-a"},
        {"doi": "10.1/img", "title": "Hard imaging paper", "_target": "method:img-a"},
        {"doi": "10.1/direct", "title": "Direct hard paper", "_target": "method:direct-hard"},
    ])
    items = P.store.items()
    # Give the easy-math paper the highest S2 score to prove the prior governs target order.
    for it in items:
        t = read_json(it.p("S1_candidate.json"), {})["_target"]
        write_json(it.p("S2_screen.json"), {"score": 0.99 if t == "method:math-a" else 0.50})
    ordered_targets = [read_json(it.p("S1_candidate.json"), {})["_target"] for it in P.order(items)]
    assert ordered_targets == [
        "method:direct-hard",  # 0.35
        "method:img-a",        # 0.44 via group
        "method:unknown-a",    # 0.68 base_easy
        "method:math-a",       # 0.85 via group
    ]

    # Missing file falls back cleanly to score order (math-a first because score 0.99).
    P.cfg["schedule"]["easy_priors_path"] = str(tmp_path / "does-not-exist.json")
    fallback_targets = [read_json(it.p("S1_candidate.json"), {})["_target"] for it in P.order(items)]
    assert fallback_targets[0] == "method:math-a"

    # Malformed schemas, non-UTF8 files, and directory paths all fall back cleanly without crashing.
    bad_schema = tmp_path / "bad-schema.json"
    bad_schema.write_text(json.dumps({"by_group": [1, 2, 3], "by_target": "not-a-dict"}))
    P.cfg["schedule"]["easy_priors_path"] = str(bad_schema)
    assert [read_json(it.p("S1_candidate.json"), {})["_target"] for it in P.order(items)][0] == "method:math-a"

    bad_utf8 = tmp_path / "bad-utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    P.cfg["schedule"]["easy_priors_path"] = str(bad_utf8)
    assert [read_json(it.p("S1_candidate.json"), {})["_target"] for it in P.order(items)][0] == "method:math-a"

    P.cfg["schedule"]["easy_priors_path"] = str(tmp_path)  # directory path -> IsADirectoryError
    assert [read_json(it.p("S1_candidate.json"), {})["_target"] for it in P.order(items)][0] == "method:math-a"

    # Boolean path, huge 310-digit int (OverflowError on float()), and deeply nested inventory (RecursionError).
    P.cfg["schedule"]["easy_priors_path"] = True
    assert [read_json(it.p("S1_candidate.json"), {})["_target"] for it in P.order(items)][0] == "method:math-a"

    huge_int = tmp_path / "huge-int.json"
    huge_int.write_text('{"by_target": {"method:math-a": ' + ("9" * 320) + '}}')
    P.cfg["schedule"]["easy_priors_path"] = str(huge_int)
    assert [read_json(it.p("S1_candidate.json"), {})["_target"] for it in P.order(items)][0] == "method:math-a"

    deep_inv = tmp_path / "deep-inv.json"
    deep_inv.write_text("[" * 5000 + "]" * 5000)
    P.cfg["schedule"]["easy_priors_path"] = str(priors)
    P.cfg["diversity"]["o70_inventory"] = str(deep_inv)
    # Direct by_target still works while deeply nested inventory is ignored safely.
    assert [read_json(it.p("S1_candidate.json"), {})["_target"] for it in P.order(items)][0] == "method:direct-hard"


def test_s9_early_stop_ingests_already_finished_siblings_as_easy(tmp_path):
    """P1-1: If all 4 local students finished and passed before S9 early-stops, ingest them so the label is easy (4/4)
    instead of overwriting finished passes as outcome='infra' and mislabelling medium."""
    P, [iid], _counter, jobs = _ds4_env(tmp_path, ds4_keep_medium=False, ds4_student_early_stop=True)
    P.cfg["review"]["enabled"] = True
    P.run()
    runs = _runs(P, iid)
    assert len(runs) == 4
    # All 4 student runs finish on disk with reward=1.0 before the watcher finishes draining them.
    for r in runs:
        _finish(jobs, r["job_name"], reward=1.0, cost=1.0)
    # Ingest only the first 2 via normal watcher/ingest, then enter S9 with runs #3 and #4 finished on disk.
    it = P.store.item(iid)
    for r in runs[:2]:
        stages_b.ingest(P, it, r["job_dir"])
    it.load()
    it.state.update(stage="S9", status="active")
    it.save()
    stages_b.s9(P, it)
    it.load()
    assert it.state["status"] == "dropped"
    assert it.state["calib_label"] == "easy"
    assert it.state["calib_counts"]["ds_pass"] == 4
    assert it.state["calib_counts"]["ds_n"] == 4
    final_runs = _runs(P, iid)
    assert [r["outcome"] for r in final_runs] == ["pass"] * 4
    assert not any(r.get("abandoned") for r in final_runs)


def test_s9_cancels_surplus_student_intent_before_launch_and_under_freeze(tmp_path):
    """P1-2: Restart with 2 student passes + 1 unsent student intent must cancel the intent rather than launching it
    or stranding its reservation under allow_submit=False."""
    P, [iid], counter, _jobs = _ds4_env(tmp_path, ds4_keep_medium=False, ds4_student_early_stop=True)
    it = P.store.item(iid)
    sha = calib.pkg_sha(it.p("pkg"))
    permit = it.p("calib", ".permit-g3")
    permit.parent.mkdir(parents=True, exist_ok=True)
    permit.write_text("ok")
    runs = [
        dict(_r("glm", "pass", n=1), epoch=0, pkg_sha=sha, job_name="g1", job_dir=str(tmp_path / "g1")),
        dict(_r("glm", "pass", n=2), epoch=0, pkg_sha=sha, job_name="g2", job_dir=str(tmp_path / "g2")),
        dict(_r("glm", None, n=3), epoch=0, pkg_sha=sha, state="intent", job_name="g3",
             job_dir=str(tmp_path / "g3"), launch_permit=str(permit)),
    ]
    write_json(it.p("calib", "runs.json"), runs)

    # Under allow_submit=False, reschedulable wakes and poll_calibration cancels g3 and drops the item.
    P.cfg["calib"]["allow_submit"] = False
    it.state.update(stage="S9", status="waiting")
    it.save()
    assert stages_b.reschedulable(P.cfg, it, P=P) is True
    stages_b.poll_calibration(P, it)
    it.load()
    assert it.state["status"] == "dropped"
    assert it.state["calib_label"] == "medium"
    assert not counter.exists() or counter.read_text() == ""
    saved = _runs(P, iid)
    g3 = next(r for r in saved if r["job_name"] == "g3")
    assert g3["outcome"] == "infra" and g3["cost_kind"] == "cancelled_unstarted"


def test_ds4_unkept_drop_bypasses_timeout_review_override_and_s9r_rechecks_eligibility(tmp_path):
    """P1-3: Unkept ds4 drops bypass timeout_fix_requires_review/probe_scopes, and an item already at S9R whose
    label became ineligible (medium or 2/2 teacher_easy) is dropped without launching Opus S9R."""
    P, [iid], counter, _jobs = _ds4_env(tmp_path, ds4_keep_medium=False, ds4_drop_teacher_all_pass=True)
    P.cfg["review"]["enabled"] = True
    it = P.store.item(iid)
    sha = calib.pkg_sha(it.p("pkg"))

    # Case A: timeout_fix_requires_review must not route a dropped medium item into S9R.
    runs_med = [
        dict(_r("glm", "pass", n=1), epoch=0, pkg_sha=sha, job_name="g1", job_dir=str(tmp_path / "g1")),
        dict(_r("glm", "pass", n=2), epoch=0, pkg_sha=sha, job_name="g2", job_dir=str(tmp_path / "g2")),
        dict(_r("glm", "fail", n=3), epoch=0, pkg_sha=sha, job_name="g3", job_dir=str(tmp_path / "g3")),
        dict(_r("glm", "fail", n=4), epoch=0, pkg_sha=sha, job_name="g4", job_dir=str(tmp_path / "g4")),
    ]
    write_json(it.p("calib", "runs.json"), runs_med)
    it.state.update(stage="S9", status="active", timeout_fix_requires_review=True)
    it.save()
    stages_b.s9(P, it)
    it.load()
    assert it.state["status"] == "dropped"
    assert it.state["stage"] == "S9"
    assert it.state["calib_label"] == "medium"

    # Case B: item already parked/waiting at S9R with old hard label backed by 2/2 teacher passes -> dropped at S9R
    # without launching any Opus review job.
    runs_2of2 = [
        dict(_r("glm", "fail", n=i), epoch=0, pkg_sha=sha, job_name=f"f{i}", job_dir=str(tmp_path / f"f{i}"))
        for i in range(1, 5)
    ] + [
        dict(_r("teacher", "pass", n=1), epoch=0, pkg_sha=sha, job_name="t1", job_dir=str(tmp_path / "t1")),
        dict(_r("teacher", "pass", n=2), epoch=0, pkg_sha=sha, job_name="t2", job_dir=str(tmp_path / "t2")),
    ]
    write_json(it.p("calib", "runs.json"), runs_2of2)
    it.state.update(stage="S9R", status="waiting", calib_label="hard", review_round=1)
    it.save()
    assert stages_b.reschedulable(P.cfg, it, P=P) is True
    it.state["status"] = "active"
    it.save()
    stages_b.s9r(P, it)
    it.load()
    assert it.state["status"] == "dropped"
    assert it.state["calib_label"] == "teacher_easy"
    assert not counter.exists() or counter.read_text() == ""


def test_r2_closure_deferred_recompute_s9r_precedence_regate_and_paused_cleanup(tmp_path):
    """Round-2 closure regressions:
    - Deferred early-drop recomputes final label (4/4 -> easy) once remaining runs finish.
    - Decisive current-package ds4_plan (hard under ds4_medium_min=3) takes precedence over stale stored medium label.
    - Frozen polling never drops an item mid-regate (probe_migration_job_stage set).
    - Paused S9 item with surplus student intent under allow_submit=False qualifies for paused_jobs cleanup,
      and waiting zero-pending medium under allow_submit=False is reschedulable.
    """
    for sub in ("c1", "c2", "c3", "c4"):
        (tmp_path / sub).mkdir()
    # 1. Deferred early-drop recompute: 2 passes + 2 deferred runs that both finish as pass -> easy (4/4)
    P, [iid], _counter, jobs = _ds4_env(tmp_path / "c1", ds4_keep_medium=False, ds4_student_early_stop=True)
    P.run()
    runs = _runs(P, iid)
    it = P.store.item(iid)
    for r in runs[:2]:
        _finish(jobs, r["job_name"], reward=1.0, cost=1.0)
        stages_b.ingest(P, it, r["job_dir"])
    # Simulate deferred termination on runs[2] and runs[3] that then finish with pass before dying
    cur = _runs(P, iid)
    cur[2]["abandon_pending"] = True
    cur[3]["abandon_pending"] = True
    write_json(it.p("calib", "runs.json"), cur)
    it.state["pending_job_finish"] = dict(stage="S9", status="dropped",
                                          reason="label:medium (ds4: ds4_keep_medium=false)",
                                          info={}, recompute_ds4=True)
    it.state.update(stage="S9", status="waiting")
    it.save()
    _finish(jobs, cur[2]["job_name"], reward=1.0, cost=1.0)
    _finish(jobs, cur[3]["job_name"], reward=1.0, cost=1.0)
    stages_b.ingest(P, it, cur[2]["job_dir"])
    it.load()
    assert it.state["status"] == "waiting"  # still waiting on cur[3]
    stages_b.ingest(P, it, cur[3]["job_dir"])
    it.load()
    assert it.state["status"] == "dropped"
    assert it.state["calib_label"] == "easy"
    assert it.state["calib_counts"]["ds_pass"] == 4 and it.state["calib_counts"]["ds_n"] == 4

    # 2. Decisive current-package plan (hard under ds4_medium_min=3) overrides stale stored calib_label='medium'
    #    end-to-end through S9R (disabled-review path advances to S10 as hard instead of dropping).
    P2, [iid2], _c2, _j2 = _ds4_env(tmp_path / "c2", ds4_keep_medium=False, ds4_medium_min=3)
    P2.cfg["review"]["enabled"] = False
    it2 = P2.store.item(iid2)
    sha2 = calib.pkg_sha(it2.p("pkg"))
    runs_hard = [
        dict(_r("glm", "pass", n=1), epoch=0, pkg_sha=sha2, job_name="g1", job_dir=str(tmp_path / "c2/g1")),
        dict(_r("glm", "pass", n=2), epoch=0, pkg_sha=sha2, job_name="g2", job_dir=str(tmp_path / "c2/g2")),
        dict(_r("glm", "fail", n=3), epoch=0, pkg_sha=sha2, job_name="g3", job_dir=str(tmp_path / "c2/g3")),
        dict(_r("glm", "fail", n=4), epoch=0, pkg_sha=sha2, job_name="g4", job_dir=str(tmp_path / "c2/g4")),
        dict(_r("teacher", "pass", n=1), epoch=0, pkg_sha=sha2, job_name="t1", job_dir=str(tmp_path / "c2/t1")),
        dict(_r("teacher", "fail", n=2), epoch=0, pkg_sha=sha2, job_name="t2", job_dir=str(tmp_path / "c2/t2")),
    ]
    write_json(it2.p("calib", "runs.json"), runs_hard)
    it2.state.update(stage="S9R", status="active", calib_label="medium", review_round=1)
    it2.save()
    assert stages_b._ds4_ineligible_label(P2, it2) is None
    stages_b.s9r(P2, it2)
    it2.load()
    assert it2.state["stage"] == "S10"
    assert it2.state["calib_label"] == "hard"

    # 2b. Finished local intent without ledger_call gets adopted & bound before ingesting cost.
    (tmp_path / "c5").mkdir()
    P5, [iid5], _c5, jobs5 = _ds4_env(tmp_path / "c5", ds4_keep_medium=False, ds4_student_early_stop=True)
    P5.run()
    runs5 = _runs(P5, iid5)
    it5 = P5.store.item(iid5)
    _finish(jobs5, runs5[0]["job_name"], reward=1.0, cost=2.5)
    # Strip ledger_call and set state='intent' to simulate crash before launch record update
    runs5[0]["state"] = "intent"
    runs5[0].pop("ledger_call", None)
    write_json(it5.p("calib", "runs.json"), runs5)
    drained, err = stages_b._drain_finished_local_s9(P5, it5, runs5)
    assert err is None
    assert drained[0]["outcome"] == "pass"
    assert drained[0].get("ledger_call") is not None

    # 2c. _abandon_run keeps finished local S9 job pending (not abandoned infra) when ingestion fails,
    #     even if ledger settlement fails after _ingest_run sets probe['outcome'], AND watcher retries adoption
    #     for a finished intent marked abandon_pending once its artifacts are repaired.
    bad_jd = Path(drained[1]["job_dir"])
    bad_jd.mkdir(parents=True, exist_ok=True)
    (bad_jd / "result.json").write_text('{"finished_at": "2026-12-13T00:00:00Z"}')
    drained[1]["state"] = "intent"
    drained[1].pop("ledger_call", None)
    write_json(it5.p("calib", "runs.json"), drained)
    stages_b._abandon_run(P5, it5, drained[1], stages_b._save_run, "S9", "dropped")
    after_ab = _runs(P5, iid5)
    assert after_ab[1].get("outcome") is None
    assert after_ab[1].get("abandon_pending") is True
    assert not after_ab[1].get("abandoned")
    # Repair artifacts -> watcher poll adopts and ingests the finished intent cleanly!
    _finish(jobs5, after_ab[1]["job_name"], reward=1.0, cost=1.2)
    it5.state.update(stage="S9", status="waiting")
    it5.save()
    res_poll = stages_b.poll_calibration(P5, it5)
    assert res_poll and res_poll["action"] == "ingest"
    repaired = _runs(P5, iid5)
    assert repaired[1]["outcome"] == "pass" and repaired[1].get("ledger_call") is not None

    # 2d. Decisive current-package parked:* plan parks via S9R with zero review launches (both review on and off),
    #     instead of falling back to stale stored 'medium' or launching an Opus review.
    P2.cfg["calib"]["timeout_no_output"] = "park"
    runs_park = [
        dict(_r("glm", "fail", n=1), epoch=0, pkg_sha=sha2, result_type="timeout_no_output", job_name="p1", job_dir=str(tmp_path / "c2/p1")),
        dict(_r("glm", "fail", n=2), epoch=0, pkg_sha=sha2, job_name="p2", job_dir=str(tmp_path / "c2/p2")),
        dict(_r("glm", "fail", n=3), epoch=0, pkg_sha=sha2, job_name="p3", job_dir=str(tmp_path / "c2/p3")),
        dict(_r("glm", "fail", n=4), epoch=0, pkg_sha=sha2, job_name="p4", job_dir=str(tmp_path / "c2/p4")),
    ]
    write_json(it2.p("calib", "runs.json"), runs_park)
    for rev_on in (True, False):
        P2.cfg["review"]["enabled"] = rev_on
        it2.state.update(stage="S9R", status="active", calib_label="medium", review_round=1)
        it2.save()
        assert calib.ds4_plan(stages_b._package_runs(it2, runs_park), P2.cfg) == ("label", "parked:timeout_no_output", 0)
        assert stages_b._ds4_ineligible_label(P2, it2) is None
        stages_b.s9r(P2, it2)
        it2.load()
        assert it2.state["status"] == "parked"
        assert it2.state["calib_label"] == "parked:timeout_no_output"
        assert not _c2.exists() or _c2.read_text() == ""

    # 3. Frozen poll does not drop mid-regate (probe_migration_job_stage='S9')
    P3, [iid3], _c3, _j3 = _ds4_env(tmp_path / "c3", ds4_keep_medium=False, allow_submit=False)
    it3 = P3.store.item(iid3)
    sha3 = calib.pkg_sha(it3.p("pkg"))
    runs_m3 = [
        dict(_r("glm", "pass", n=1), epoch=0, pkg_sha=sha3, job_name="g1", job_dir=str(tmp_path / "c3/g1")),
        dict(_r("glm", "pass", n=2), epoch=0, pkg_sha=sha3, job_name="g2", job_dir=str(tmp_path / "c3/g2")),
        dict(_r("glm", "fail", n=3), epoch=0, pkg_sha=sha3, job_name="g3", job_dir=str(tmp_path / "c3/g3")),
        dict(_r("glm", "fail", n=4), epoch=0, pkg_sha=sha3, job_name="g4", job_dir=str(tmp_path / "c3/g4")),
    ]
    write_json(it3.p("calib", "runs.json"), runs_m3)
    it3.state.update(stage="S6A_run", status="waiting", probe_migration_job_stage="S9")
    it3.save()
    stages_b.poll_calibration(P3, it3)
    it3.load()
    assert it3.state["status"] != "dropped"

    # 4. Zero-pending waiting medium is reschedulable under allow_submit=False; paused surplus intent qualifies for paused_jobs
    it3.state.pop("probe_migration_job_stage", None)
    it3.state.update(stage="S9", status="waiting")
    it3.save()
    assert stages_b.reschedulable(P3.cfg, it3, P=P3) is True

    P4, [iid4], _c4, _j4 = _ds4_env(tmp_path / "c4", ds4_keep_medium=False, ds4_student_early_stop=True, allow_submit=False)
    it4 = P4.store.item(iid4)
    sha4 = calib.pkg_sha(it4.p("pkg"))
    permit4 = it4.p("calib", ".permit-g3")
    permit4.parent.mkdir(parents=True, exist_ok=True)
    permit4.write_text("ok")
    write_json(it4.p("calib", "runs.json"), [
        dict(_r("glm", "pass", n=1), epoch=0, pkg_sha=sha4, job_name="g1", job_dir=str(tmp_path / "c4/g1")),
        dict(_r("glm", "pass", n=2), epoch=0, pkg_sha=sha4, job_name="g2", job_dir=str(tmp_path / "c4/g2")),
        dict(_r("glm", None, n=3), epoch=0, pkg_sha=sha4, state="intent", job_name="g3",
             job_dir=str(tmp_path / "c4/g3"), launch_permit=str(permit4)),
    ])
    it4.state.update(stage="S9", status="paused")
    it4.save()
    assert stages_b.paused_jobs(P4, it4) is True


