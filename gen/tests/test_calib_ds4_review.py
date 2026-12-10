"""Regression tests for the independent review of calib.policy = "ds4" (PR #80): keep labels, slot / ledger
settlement of a dropped or parked item, infra streaks per launch wave, ingest selection, a paused budget finish,
repackaging under new package limits, the pre-review task.toml, strip_time_budget, hardening under ds4, ingest /
manual launch identity, reschedulable, package limits of the prepared copy, legacy "unstable" labels.  No Docker,
no network, no real jobs."""
import json
from pathlib import Path

import pytest

from tbsgen import calib, package, prereview_flow
from tbsgen.config import load_config
from tbsgen.state import read_json, write_json
from tbsgen.stages_b import ingest, s9, watch_tick

from test_calib_s9 import _env, _finish, _runs, _trial
from test_calib_ds4 import LIMITS, TOML, _cfg, _g, _r


def _ds4_env(tmp_path, **kw):
    P, ids, counter, jobs = _env(tmp_path, policy="ds4", max_concurrent_jobs=8, **kw)
    P.cfg["package"].update(agent_hours=8, task_cpus=4, task_memory_mb=8192)
    for iid in ids:
        P.store.item(iid).p("pkg", "task.toml").write_text(TOML)
    return P, ids, counter, jobs


def _rmix(*outs):
    """A ds4 student run of the reviewer's repro: an infra run with a signature."""
    return [dict(_r("glm", o), **({"error_signature": "sig", "error_signature_short": "sig"} if o == "infra" else {}))
            for o in outs]


def _events(P):
    return [json.loads(line) for line in (P.store.root / "events.jsonl").read_text().splitlines() if line.strip()]


def _settled(P, iid):
    with P.ledger._db() as db:
        return db.execute("SELECT usd, status, cost_kind FROM calls WHERE item=? ORDER BY id", (iid,)).fetchall()


def _drive(P, iid, outcomes, jobs, cost=1.0):
    """Finish the launched runs in the given order (ingest each), then step."""
    runs = _runs(P, iid)
    for r, out in zip(runs, outcomes):
        _finish(jobs, r["job_name"], reward=1.0 if out == "pass" else 0.0, cost=cost)
        ingest(P, P.store.item(iid), str(jobs / r["job_name"]))
    return runs


# ------------------------------------------------------------------ 1 keep_labels under ds4
def test_ds4_keep_labels_helper_and_effective_set(tmp_path):
    from tbsgen import review
    ds4 = _cfg()
    assert calib.keep_labels(ds4) == {"hard", "medium", "frontier"}
    seq = load_config(None, {})
    assert calib.keep_labels(seq) == {"hard", "unstable"}
    assert review.reviewable(_cfg(), "medium") is True
    assert review.reviewable(_cfg(), "unstable") is False           # migrated to medium before review
    assert review.reviewable(_cfg(), "medium") is True
    assert review.reviewable(load_config(None, {"review": {"enabled": True}}), "medium") is False


def test_ds4_medium_reaches_s9r_with_default_keep_labels(tmp_path):
    """Default calib.keep_labels is ['hard', 'unstable']: under ds4 medium is still a kept label and is reviewed."""
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.cfg["review"]["enabled"] = True
    P.run()
    _drive(P, iid, ["pass", "pass", "pass", "fail"], jobs)
    for _ in range(3):
        watch_tick(P, only=[iid])
    assert len(_runs(P, iid)) == 6 and counter.read_text().count("x") == 6
    for r in _runs(P, iid)[4:]:
        _finish(jobs, r["job_name"], reward=0.0, cost=1.0)
    for _ in range(3):
        watch_tick(P, only=[iid])
    st = P.store.item(iid).state
    assert st["calib_label"] == "medium", st
    # medium is routed to the review (S9R); the fixture has no review task files, so only the transition is asserted
    assert any(h.get("to") == "S9R" and "medium" in str(h.get("reason")) for h in st["history"]), st["history"][-4:]


def test_ds4_medium_is_kept_with_review_off(tmp_path):
    """A kept label goes straight to S10 when the review is off -- medium is a kept ds4 label, not dropped."""
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.run()
    _drive(P, iid, ["pass", "pass", "pass", "fail"], jobs)
    for _ in range(3):
        watch_tick(P, only=[iid])
    for r in _runs(P, iid)[4:]:
        _finish(jobs, r["job_name"], reward=0.0, cost=1.0)
    for _ in range(3):
        watch_tick(P, only=[iid])
    st = P.store.item(iid).state
    assert st["calib_label"] == "medium" and st["status"] == "done", st


# ------------------------------------------------------------------ 2 slot / ledger leak on a terminal finish
def test_dropped_item_settles_its_launched_runs_and_frees_its_slots(tmp_path, monkeypatch):
    """A ds4 item dropped (item_usd_cap) while runs are out: every unsettled run is settled as abandoned, its
    job is stopped, and _occupied_slots no longer counts the item."""
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.cfg["calib"]["max_concurrent_jobs"] = 4
    P.run()
    runs = _runs(P, iid)
    assert len(runs) == 4 and len(stages_b.running_jobs(P)) == 4
    assert all(r["state"] == "launched" and r["outcome"] is None for r in runs)
    monkeypatch.setattr(calib, "session_alive", lambda *_: False)
    stages_b.finish_job_stage(P, P.store.item(iid).load(), "dropped", "item_usd_cap")
    it = P.store.item(iid)
    assert it.state["status"] == "dropped"
    runs = _runs(P, iid)
    assert all(r["outcome"] == "infra" and r.get("abandoned") for r in runs), runs
    assert all(r.get("result_type") == "infra" for r in runs)
    assert stages_b.running_jobs(P) == [] and stages_b._occupied_slots(P) == []
    assert _settled(P, iid) and all(st == "error" for _, st, _ in _settled(P, iid))
    kinds = {k for _, _, k in _settled(P, iid)}
    assert kinds == {"reservation"}


def test_budget_pause_keeps_live_runs_and_the_watcher_drains_them(tmp_path):
    """A budget pause is not terminal: launched runs stay live (and keep their slots); poll_calibration goes on
    ingesting the paused item's finished runs, so the slots are freed as the jobs end."""
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.cfg["calib"]["max_concurrent_jobs"] = 2
    P.run()
    runs = _runs(P, iid)
    assert len(runs) == 2 and len(stages_b.running_jobs(P)) == 2
    P.cfg["budget"]["run_usd_total"] = 0.0                    # the remaining runs cannot be launched any more
    _finish(jobs, runs[0]["job_name"], reward=1.0, cost=1.0)
    watch_tick(P, only=[iid])
    it = P.store.item(iid)
    assert it.state["status"] == "paused" and it.state["reason"].startswith("budget:run_total_actual"), it.state
    assert {r["job_name"]: r for r in _runs(P, iid)}[runs[0]["job_name"]]["outcome"] == "pass"
    assert stages_b.running_jobs(P) == [runs[1]["job_name"]]


def test_poll_calibration_drains_a_paused_item(tmp_path):
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.run()
    runs = _runs(P, iid)
    it = P.store.item(iid)
    it.state["status"] = "paused"
    it.state["reason"] = "budget:run_total_actual"
    it.save()
    _finish(jobs, runs[1]["job_name"], reward=0.0, cost=1.0)
    out = stages_b.poll_calibration(P, P.store.item(iid))
    assert out and out.get("job") == runs[1]["job_name"], out
    got = {r["job_name"]: r for r in _runs(P, iid)}
    assert got[runs[1]["job_name"]]["outcome"] == "fail"
    assert P.store.item(iid).state["status"] == "paused"


# ------------------------------------------------------------------ 3 infra streaks per launch wave
def test_ds4_infra_wave_counts_as_one_attempt(tmp_path):
    """4 parallel infra runs of one wave are one infra attempt: infra_retries 2 does not park after one wave."""
    wave1 = [dict(_r("glm", "infra"), wave=1, error_signature="s1", error_signature_short="s1") for _ in range(4)]
    assert calib.ds4_plan(wave1, _cfg(infra_retries=2)) == ("run", "glm", 4)
    # a second all-infra wave is the second attempt: still not parked (2 is allowed)
    wave2 = [dict(_r("glm", "infra"), wave=2, error_signature="s2", error_signature_short="s2") for _ in range(4)]
    assert calib.ds4_plan(wave1 + wave2, _cfg(infra_retries=2)) == ("run", "glm", 4)
    wave3 = [dict(_r("glm", "infra"), wave=3, error_signature="s3", error_signature_short="s3") for _ in range(4)]
    assert calib.ds4_plan(wave1 + wave2 + wave3, _cfg(infra_retries=2))[1] == "parked:infra"


def test_ds4_infra_repeat_needs_two_waves(tmp_path):
    same = dict(error_signature="boom", error_signature_short="boom")
    one = [dict(_r("glm", "infra"), wave=1, **same) for _ in range(4)]
    assert calib.ds4_plan(one, _cfg(infra_repeat_park=2))[1] != "parked:infra_repeat:boom"
    two = one + [dict(_r("glm", "infra"), wave=2, **same) for _ in range(4)]
    assert calib.ds4_plan(two, _cfg(infra_repeat_park=2))[1] == "parked:infra_repeat:boom"


def test_ds4_infra_streak_ordered_by_ingest_time(tmp_path):
    """'In a row' must follow ingest time, not the order runs.json was written: the infra run below was the FIRST
    result to arrive (the three passes followed), so there is no trailing infra streak."""
    a = dict(_r("glm", "infra"), wave=1, error_signature="s", error_signature_short="s", ingested_ts=1.0)
    b = dict(_r("glm", "pass"), wave=1, ingested_ts=2.0)
    c = dict(_r("glm", "pass"), wave=1, ingested_ts=3.0)
    d = dict(_r("glm", "pass"), wave=1, ingested_ts=4.0)
    assert calib.ds4_plan([a, b, c, d], _cfg(infra_retries=0)) == ("run", "glm", 1)


def test_ds4_infra_reads_ingest_order_not_file_order(tmp_path):
    """The infra result arrived LAST (ingested_ts 5, written first): it is a trailing infra wave, so the park stands
    even though the last row of runs.json is a pass."""
    runs = [dict(_r("glm", "infra"), wave=5, error_signature="s", error_signature_short="s", ingested_ts=5.0),
            dict(_r("glm", "pass"), wave=1, ingested_ts=1.0),
            dict(_r("glm", "pass"), wave=1, ingested_ts=2.0),
            dict(_r("glm", "pass"), wave=1, ingested_ts=3.0)]
    assert calib.ds4_plan(runs, _cfg(infra_retries=0))[1] == "parked:infra"


def test_ds4_a_passing_student_in_the_wave_prevents_the_park(tmp_path):
    """Three infra failures and one pass in the same wave: the pass keeps the wave from being an infra attempt."""
    runs = [dict(_r("glm", "infra"), wave=1, error_signature="s", error_signature_short="s"),
            dict(_r("glm", "infra"), wave=1, error_signature="s", error_signature_short="s"),
            dict(_r("glm", "infra"), wave=1, error_signature="s", error_signature_short="s"),
            _r("glm", "pass", wave=1)]
    assert calib.ds4_plan(runs, _cfg(infra_retries=0)) == ("run", "glm", 3)


def test_ds4_does_not_park_when_a_label_is_already_decided(tmp_path):
    runs = _g("pass", "pass", "pass", "pass") + [dict(_r("glm", "infra"), wave=1, error_signature="s",
                                                       error_signature_short="s") for _ in range(4)]
    assert calib.ds4_plan(runs, _cfg(infra_retries=0)) == ("label", "easy", 0)


# ------------------------------------------------------------------ 4 ingest selection
def test_poll_ingests_finished_siblings_before_a_remote_unknown(tmp_path):
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.run()
    runs = _runs(P, iid)
    it = P.store.item(iid)
    # run 0 is an ambiguous remote run, runs 1-3 finished
    for r in runs[1:]:
        _finish(jobs, r["job_name"], reward=1.0, cost=1.0)
    data = read_json(it.p("calib", "runs.json"))
    data[0].update(state="remote_unknown", remote_route=True)
    write_json(it.p("calib", "runs.json"), data)
    out = stages_b.poll_calibration(P, it.load())
    assert out and out["action"] == "ingest", out
    got = {r["job_name"]: r for r in _runs(P, iid)}
    assert got[runs[1]["job_name"]]["outcome"] == "pass"
    assert got[runs[0]["job_name"]]["outcome"] is None
    assert P.store.item(iid).state["status"] != "parked"


# ------------------------------------------------------------------ 5 paused finish is never downgraded
def test_launch_loop_does_not_overwrite_a_budget_pause(tmp_path):
    """The wave launch loop stops on the run that paused the item and returns that finish; it must not overwrite
    "paused budget:run_total_actual" with "waiting awaiting N run(s)" for the runs still scheduled."""
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.cfg["calib"]["max_concurrent_jobs"] = 2
    P.run()
    runs = _runs(P, iid)
    # both runs of the wave finish passing while the budget is exhausted: the next step resumes and pauses at once
    for r in runs:
        _finish(jobs, r["job_name"], reward=1.0, cost=1.0)
    P.cfg["budget"]["run_usd_total"] = 0.0
    watch_tick(P, only=[iid])
    st = P.store.item(iid).state
    assert st["status"] == "paused" and st["reason"].startswith("budget:run_total_actual"), st
    assert st["history"][-1]["result"] == "paused"


# ------------------------------------------------------------------ 6 repackage before launching
def test_old_package_is_decided_before_any_launch(tmp_path):
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.store.item(iid).p("pkg", "task.toml").write_text(TOML.replace("28800.0", "7200.0"))
    s9(P, P.store.item(iid))
    st = P.store.item(iid).state
    assert st["stage"] == "PKG" and counter.exists() is False
    assert not P.store.item(iid).p("calib", "runs.json").exists()


def test_leftover_unstarted_runs_of_the_old_package_are_cancelled(tmp_path):
    """Runs left in intent/reserved of an earlier policy/limits must not be launched on the old package; and a
    package whose limits differ is decided before the reconcile loop launches anything."""
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    it = P.store.item(iid)
    rec = calib.prepare(P.cfg, it.dir, "glm", 1)
    rec.update(policy="sequential", limits=dict(LIMITS, agent_sec=7200.0))
    write_json(it.p("calib", "runs.json"), [rec])
    P.store.item(iid).p("pkg", "task.toml").write_text(TOML.replace("28800.0", "7200.0"))
    s9(P, P.store.item(iid))
    st = P.store.item(iid).state
    cancelled, = _runs(P, iid)
    assert st["stage"] == "PKG" and cancelled["state"] == "cancelled_unstarted"
    assert counter.exists() is False


# ------------------------------------------------------------------ 7 the repackage loop exits
def test_repackage_tries_are_bounded(tmp_path):
    """A PKG that never updates task.toml must not loop S9 -> PKG forever: after 2 tries the item parks."""
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.store.item(iid).p("pkg", "task.toml").write_text(TOML.replace("28800.0", "7200.0"))
    stages = []
    for _ in range(3):
        s9(P, P.store.item(iid))
        it = P.store.item(iid)
        stages.append((it.state["stage"], it.state["status"]))
        if it.state["stage"] == "PKG":
            it.state["stage"], it.state["status"] = "S9", "active"     # PKG ran without updating task.toml
            it.save()
    st = P.store.item(iid).state
    assert stages == [("PKG", "active")] * 2 + [("S9", "parked")], stages
    assert st["status"] == "parked" and st["reason"].startswith("calib:repackage_failed"), st
    assert st["calib_repackage_tries"] == 2
    assert counter.exists() is False


def test_unreadable_task_toml_parks(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.store.item(iid).p("pkg", "task.toml").unlink()
    s9(P, P.store.item(iid))
    st = P.store.item(iid).state
    assert st["status"] == "parked" and st["reason"] == "calib:pkg_limits_unreadable", st
    assert counter.exists() is False


def test_finish_package_carries_the_pipeline_task_toml(tmp_path):
    """A pre-review PKG writes into .prereview-candidate; finish_package copies only the model's documents, which
    leaves the old task.toml in place and loops S9 -> PKG forever.  It must carry the pipeline-owned files."""
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    it = P.store.item(iid)
    it.p("pkg", "instruction.md").write_text("old statement\n")
    cand = it.p(".prereview-candidate")
    cand.mkdir(parents=True, exist_ok=True)
    (cand / "instruction.md").write_text("new statement\n")
    (cand / "task.toml").write_text(TOML)
    (it.p("pkg") / "task.toml").write_text(TOML.replace("28800.0", "7200.0"))
    assert prereview_flow.adopt_pipeline_files(it.p("pkg"), cand) == ["task.toml"]
    assert (it.p("pkg") / "task.toml").read_text() == TOML
    assert calib.task_limits(it.p("pkg")) == LIMITS
    # a candidate written by an older version without task.toml changes nothing
    (cand / "task.toml").unlink()
    (it.p("pkg") / "task.toml").write_text(TOML.replace("28800.0", "7200.0"))
    assert prereview_flow.adopt_pipeline_files(it.p("pkg"), cand) == []


def test_finish_package_keeps_the_new_task_toml(tmp_path):
    """End to end through finish_package: the pre-review candidate's task.toml (the new limits) must reach pkg/, or
    the next S9 reads the old limits and sends the item back to PKG forever."""
    import hashlib
    import shutil
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    it = P.store.item(iid)
    pkg = it.p("pkg")
    (pkg / "instruction.md").write_text("old statement\n")
    (pkg / "task.toml").write_text(TOML.replace("28800.0", "7200.0"))
    write_json(it.p("thresholds.json"), {})
    cand = it.p(".prereview-candidate")
    shutil.copytree(pkg, cand)
    (cand / "instruction.md").write_text("new statement\n")
    (cand / "task.toml").write_text(TOML)
    (cand / "provenance.json").write_text("{}\n")
    it.state["prereview_pending"] = "e0-r1"
    it.save()
    write_json(prereview_flow._record(it), dict(
        status="committing", patch={"instruction.md": "new statement\n"},
        approved={"instruction.md": "new statement\n"}, output_checked=True,
        threshold_hash=hashlib.sha256(it.p("thresholds.json").read_bytes()).hexdigest(), package_check={"ok": True}))
    prereview_flow.finish_package(it, cand, {"ok": True})
    assert (pkg / "instruction.md").read_text() == "new statement\n"
    assert (pkg / "task.toml").read_text() == TOML
    assert calib.task_limits(pkg) == LIMITS


# ------------------------------------------------------------------ 8 strip_time_budget
@pytest.mark.parametrize("text,kept", [
    ("You have 4 hours of sensor readings from a buoy.\n", "sensor readings"),
    ("Two hours of expert time went into this task.\n", "expert time"),
    ("You have about **2 hours** of data.\n", "of data"),
    ("Solve it. Time budget: 2 hours. The verifier runs 600 seconds.\n", "600 seconds"),
    ("Solve it. The verifier runs 600 seconds. Time budget: 2 hours.\n", "600 seconds"),
    ("Solve i. Time budget: 2 hours. Then go.\n", "Then go."),
    ("**Time budget:**\n\nAbout 2 hours.\n\n## Data\n", "## Data"),
    ("## Time budget\n\nThe verifier allows 780 seconds.\n\n## Data\n", "780 seconds"),
])
def test_strip_time_budget_review_cases(text, kept):
    out = package.strip_time_budget(text)
    assert kept in out, out
    assert not package.has_agent_budget(out), out


@pytest.mark.parametrize("text", [
    "You have 2 hours to solve it.\n",
    "You have 2 hours for the task.\n",
    "You have a time budget of 2 hours.\n",
])
def test_strip_time_budget_still_removes_real_budgets(text):
    assert not package.strip_time_budget(text).strip()


def test_production_statements_have_no_agent_budget_after_stripping():
    """READ ONLY sweep of the packaged statements: after stripping, no agent hour budget remains and no
    /app/output path or solution_cli mention is lost."""
    import pathlib
    root = pathlib.Path("/mnt/ecs-tb4/tbs/runs/tbs-prod/items")
    files = sorted(root.glob("*/pkg/instruction.md"))
    if not files:
        pytest.skip("production run not mounted")
    for f in files:
        before = f.read_text(errors="replace")
        after = package.strip_time_budget(before)
        assert not package.has_agent_budget(after), f
        assert after.count("/app/output") >= before.count("/app/output") - 0, f
        assert after.count("solution_cli") >= before.count("solution_cli") - 0, f


# ------------------------------------------------------------------ 9 hardening / variants are off under ds4
def test_ds4_ignores_hardening_and_clears_a_stale_harden_pending(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    it = P.store.item(iid)
    it.p("_spec").mkdir(parents=True, exist_ok=True)
    it.p("_spec", "author_code.json").write_text("{}")
    P.cfg["difficulty"]["harden"] = True            # production has it on; ds4 must ignore it
    it.state["harden_pending"] = True
    it.save()
    P.run()
    it = P.store.item(iid)
    assert it.state["stage"] == "S9" and len(_runs(P, iid)) == 4          # no AttributeError, no S5G
    assert it.state.get("harden_pending") is None
    assert any(e["kind"] == "calib_harden_ignored" for e in _events(P))


def test_ds4_variant_depth_is_ignored(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path, variant_depth=2)
    it = P.store.item(iid)
    it.p("_spec").mkdir(parents=True, exist_ok=True)
    it.p("_spec", "author_code.json").write_text("{}")
    it.save()
    P.run()
    for r in _runs(P, iid):
        _finish(jobs, r["job_name"], reward=1.0, cost=1.0)
    for _ in range(4):
        watch_tick(P, only=[iid])
    st = P.store.item(iid).state
    assert st["status"] == "dropped" and st["calib_label"] == "easy"      # no variant round


# ------------------------------------------------------------------ 10 ingest / manual launch identity
def test_ingest_by_job_dir_selects_that_run(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.run()
    runs = _runs(P, iid)
    third = runs[2]
    _finish(jobs, third["job_name"], reward=1.0, cost=1.0)
    t = ingest(P, P.store.item(iid), str(jobs / third["job_name"]))
    assert t["outcome"] == "pass"
    got = {r["job_name"]: r for r in _runs(P, iid)}
    assert got[third["job_name"]]["outcome"] == "pass"
    assert [got[r["job_name"]]["outcome"] for r in runs if r["job_name"] != third["job_name"]] == [None] * 3


def test_manual_launch_selects_the_named_run(tmp_path):
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path, allow_submit=False)
    P.run()
    runs = _runs(P, iid)
    assert len(runs) == 1 and runs[0]["state"] == "intent"
    rec = calib.prepare(P.cfg, P.store.item(iid).dir, "glm", 2)
    rec["launch_permit"] = calib.new_permit(jobs)
    write_json(P.store.item(iid).p("calib", "runs.json"), runs + [rec])
    P.cfg["calib"]["allow_submit"] = True
    assert stages_b.manual_launch(P, P.store.item(iid), rec["job_name"], rec["n"]) == 0
    got = {r["job_name"]: r for r in _runs(P, iid)}
    assert got[rec["job_name"]]["state"] == "launched" and got[runs[0]["job_name"]]["state"] == "intent"


# ------------------------------------------------------------------ 11 reschedulable uses a free slot
def test_reschedulable_launches_the_remaining_runs_of_a_partial_wave(tmp_path):
    """Two of the four runs wait for slots: once a slot frees, the waiting item must be reschedulable so `run`
    launches the runs the plan still needs (not only items with nothing running)."""
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.cfg["calib"]["max_concurrent_jobs"] = 2
    P.run()
    it = P.store.item(iid)
    assert len(_runs(P, iid)) == 2 and it.state["status"] == "waiting"
    assert stages_b.reschedulable(P.cfg, it, P) is False        # no free slot
    P.cfg["calib"]["max_concurrent_jobs"] = 4                   # a slot frees (another item finished / cap raised)
    it = P.store.item(iid)
    assert stages_b.reschedulable(P.cfg, it, P) is True
    P.run(only=[iid])
    assert len(_runs(P, iid)) == 4


def test_reschedulable_keeps_waiting_when_no_slot_is_free(tmp_path):
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.cfg["calib"]["max_concurrent_jobs"] = 2
    P.run()
    assert stages_b._slots_full(P) is not None and stages_b.reschedulable(P.cfg, P.store.item(iid)) is False


# ------------------------------------------------------------------ 12 prepared copy / tag / config
def test_prepare_uses_the_prepared_copy_limits(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    prepared = tmp_path / "prepared"
    (prepared / iid).mkdir(parents=True)
    (prepared / iid / "task.toml").write_text(TOML.replace("28800.0", "10800.0"))
    P.cfg["calib"]["prepared_tasks_dir"] = str(prepared)
    it = P.store.item(iid)
    rec = calib.prepare(P.cfg, it.dir, "glm", 1)
    assert rec["limits"] == dict(LIMITS, agent_sec=10800.0)
    assert rec["task"] == str((prepared / iid).resolve())


def test_policy_tag_follows_package_helpers():
    cfg = load_config(None, {"package": {"agent_hours": 8, "task_cpus": 4, "task_memory_mb": 8192},
                             "calib": {"policy": "ds4"}})
    assert calib.policy_tag(cfg) == "ds4:8h:4c:8192m"
    cfg["package"]["task_cpus"] = 3
    assert calib.policy_tag(cfg).endswith(":3c:8192m")


@pytest.mark.parametrize("key,value", [("task_cpus", 0), ("task_memory_mb", 0), ("task_memory_mb", -1)])
def test_config_rejects_bad_task_limits(key, value):
    with pytest.raises(ValueError, match=key):
        load_config(None, {"package": {key: value}})


# ------------------------------------------------------------------ 13 legacy "unstable" labels
def test_ds4_legacy_unstable_label_is_kept(tmp_path):
    """An item labelled "unstable" by the older rule, kept under ds4: label migration reads it as medium, so the
    keep set (hard / medium / frontier) still holds it."""
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    it = P.store.item(iid)
    it.state.update(stage="S9", status="active", calib_label="unstable")
    it.save()
    runs = [dict(_r("glm", "pass", wave=1), n=1, job_name="g1", item=iid, job_dir=str(jobs / "g1")),
            dict(_r("glm", "fail", wave=1), n=2, job_name="g2", item=iid, job_dir=str(jobs / "g2")),
            dict(_r("glm", "pass", wave=1), n=3, job_name="g3", item=iid, job_dir=str(jobs / "g3")),
            dict(_r("glm", "fail", wave=1), n=4, job_name="g4", item=iid, job_dir=str(jobs / "g4")),
            dict(_r("teacher", "fail", wave=2), n=1, job_name="t1", item=iid, job_dir=str(jobs / "t1")),
            dict(_r("teacher", "fail", wave=2), n=2, job_name="t2", item=iid, job_dir=str(jobs / "t2"))]
    write_json(it.p("calib", "runs.json"), runs)
    assert calib.effective_label(P.cfg, it.state) == "medium"
    assert "medium" in calib.keep_labels(P.cfg)
    assert calib.migrate_label(P.cfg, it.state) == "medium" and it.state["calib_label"] == "medium"
    assert calib.migrate_label(load_config(None, {}), {"calib_label": "unstable"}) == "unstable"


def test_migrate_legacy_label_helper():
    cfg = _cfg()
    st = {"calib_label": "unstable"}
    assert calib.migrate_label(cfg, st) == "medium" and st["calib_label"] == "medium"
    assert calib.migrate_label(cfg, {"calib_label": "unstable"}) == "medium"     # idempotent
    seq = load_config(None, {})
    assert calib.migrate_label(seq, {"calib_label": "unstable"}) == "unstable"


def test_route_review_never_drops_an_item_with_a_pass_verdict(tmp_path, monkeypatch):
    """A pass verdict for the current package must not be turned into a drop by a keep_labels change."""
    from tbsgen import stages_b
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.cfg["review"]["enabled"] = True
    P.run()
    _drive(P, iid, ["pass", "pass", "pass", "fail"], jobs)
    for _ in range(3):
        watch_tick(P, only=[iid])
    for r in _runs(P, iid)[4:]:
        _finish(jobs, r["job_name"], reward=0.0, cost=1.0)
    for _ in range(3):
        watch_tick(P, only=[iid])
    it = P.store.item(iid)
    assert it.state["stage"] == "S9R"
    P.cfg["calib"]["keep_labels"] = ["hard"]                       # the operator narrows the keep set
    monkeypatch.setattr(stages_b.review, "reviewable", lambda cfg, label: False)
    monkeypatch.setattr(stages_b, "_route_review", lambda *a: (_ for _ in ()).throw(AssertionError("dropped")))
    watch_tick(P, only=[iid])
    assert P.store.item(iid).state["status"] != "dropped"


@pytest.mark.parametrize("text,keep", [
    ("Time budget: about 2 hours; save results in /app/output.", "Save results in /app/output."),
    ("You have 2 hours to solve this, and write results to /app/output/res.csv.", "Write results to /app/output/res.csv."),
    ("Time budget: 2 hours, results go to /app/output/a.csv.", "Results go to /app/output/a.csv."),
    ("Time budget: 2 hours; verifier timeout is 600 seconds.", "Verifier timeout is 600 seconds."),
    ("Time budget: about 2 hours; the verifier runs solution_cli.py with a 900 s limit.",
     "The verifier runs solution_cli.py with a 900 s limit."),
])
def test_strip_time_budget_keeps_a_requirement_in_the_budget_sentence(text, keep):
    from tbsgen import package
    out = package.strip_time_budget(text + "\nNext line.\n")
    assert keep in out and "Next line." in out
    assert not package.has_agent_budget(out)


@pytest.mark.parametrize("medium", [True, False])
@pytest.mark.parametrize("waiting,sibling_started", [(False, True), (True, True), (True, False)])
def test_old_teacher_reservation_after_policy_change(tmp_path, medium, waiting, sibling_started, monkeypatch):
    P, [iid], _, jobs = _ds4_env(tmp_path, allow_submit=False)
    it = P.store.item(iid)
    sha = calib.pkg_sha(it.p("pkg"))
    runs = _g("pass" if medium else "fail", "pass" if medium else "fail", "fail", "fail")
    if not medium:
        runs.append(_r("teacher", "pass"))
    for n, r in enumerate(runs):
        r.update(n=n+1, job_name=f"finished-{n}", epoch=0, pkg_sha=sha)
    call = P.ledger.reserve("opus", "S9", iid, True, est_usd=8, reservation_key="held")
    runs.append(_r("teacher", None, job_name="old", item=iid, n=2, model="opus", state="reserved",
                   job_dir=str(jobs / "old"), ledger_call=call, reservation_key="held", pkg_sha=sha, epoch=0))
    # Legacy sibling acquired external launch evidence after its intent was persisted.
    sibling = dict(runs[-1], job_name="live", job_dir=str(jobs / "live"), n=3, ledger_call=None,
                   reservation_key="live", state="intent", item=iid)
    if sibling_started:
        (jobs / "live").mkdir()
        runs.append(sibling)
    write_json(it.p("calib/runs.json"), runs)
    P.cfg["calib"].update(ds4_teacher_on_medium=not medium, ds4_teacher_early_stop=not medium)
    it.goto("S9", "restart")
    if waiting:
        it.finish("waiting", "submit disabled")
        monkeypatch.setattr(calib, "launch", lambda *a, **kw: pytest.fail("launch during freeze"))
        assert P.step(it) == "ok"
    else:
        s9(P, it)
    records = {r["job_name"]: r for r in _runs(P, iid)}
    assert records["old"]["state"] == "cancelled_unstarted"
    if sibling_started:
        assert records["live"]["state"] == "launched" and records["live"]["recovered"]
    assert _settled(P, iid)[0][0] == 0


@pytest.mark.parametrize("paused", [False, True])
def test_frozen_watcher_isolates_bad_teacher(tmp_path, monkeypatch, paused):
    P, [iid], _, jobs = _ds4_env(tmp_path, allow_submit=False)
    P.cfg["calib"]["ds4_teacher_early_stop"] = True
    for name in (iid, "zz-later"):
        it = P.store.item(name)
        job = jobs / name
        job.mkdir()
        rec = dict(job_name=name, item=name, job_dir=str(job), who="teacher", state="reserved",
                   reservation_key=name, model="opus", n=1)
        rec["ledger_call"] = P.ledger.reserve("opus", "S9", name, True, reservation_key=name)
        write_json(it.p("calib/runs.json"), [rec])
        it.goto("S9", "frozen")
        it.finish("waiting", "submit disabled")
    write_json(jobs / iid / "result.json", {"finished_at": "now"})
    write_json(jobs / iid / "config.json", {"agents": [None]})
    it = P.store.item(iid)
    [bad] = _runs(P, iid)
    sibling = dict(bad, job_name="sibling", job_dir=str(jobs / "sibling"), reservation_key="sibling",
                   ledger_call=P.ledger.reserve("opus", "S9", iid, True, reservation_key="sibling"))
    _finish(jobs, "sibling", cost=1.25)
    write_json(jobs / "sibling/config.json", {"agents": [{"model_name": "opus"}], "job_name": "sibling"})
    if paused:
        for rec in (bad, sibling):
            rec.update(state="launched", remote_route=False)
            P.ledger.reserve("opus", "S9", iid, True, reservation_key=rec["reservation_key"], send=True)
    write_json(it.p("calib/runs.json"), [bad, sibling])
    monkeypatch.setattr(P, "run", lambda **kw: None)
    if paused:
        it.finish("paused", "budget:daily_total")
    actions = watch_tick(P)["actions"]
    assert [(a["item"], a["action"]) for a in actions] == [(iid, "ingest_error"), ("zz-later", "reconciled")]
    if paused:
        [action] = watch_tick(P, only=[iid])["actions"]
        assert action["action"] == "ingest_error" and action["job"] == iid
        assert it.load().state["status"] == "paused" and it.state["reason"] == "budget:daily_total"
    assert P.ledger.settled_usd(sibling["ledger_call"], iid, "S9") == 1.25
    assert any(e["kind"] == "ingest_error" and e["job"] == iid for e in _events(P))
    if paused:
        assert P.ledger.job_was_sent(iid, "S9", iid, bad["ledger_call"])
    else:
        assert P.ledger.reserved_call(iid)


def test_frozen_student_poll_skips_hash(tmp_path, monkeypatch):
    from tbsgen import stages_b
    P, [iid], _, jobs = _ds4_env(tmp_path, allow_submit=False)
    P.cfg["calib"]["ds4_teacher_early_stop"] = True
    it = P.store.item(iid)
    it.finish("waiting", "submit disabled")
    write_json(it.p("calib/runs.json"), [dict(who="glm", state="intent", job_name="student",
                                               job_dir=str(jobs / "student"))])
    hashes = []
    monkeypatch.setattr(calib, "pkg_sha", lambda path: hashes.append(path))
    stages_b.reschedulable(P.cfg, it, P)
    stages_b.poll_calibration(P, it)
    assert hashes == []
