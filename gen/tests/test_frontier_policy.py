"""Tests for calib.policy = 'frontier' (Gemini 4 Neon + Claude Opus 5.5 acceptance & fast-screen)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from tbsgen import calib, pools, review, stages_b
from tbsgen.config import load_config
from tbsgen.pipeline import Pipeline
from tbsgen.state import write_json


def _frontier_cfg(**overrides):
    cal = dict(
        policy="frontier",
        frontier_order=["neon", "teacher"],
        frontier_neon_runs=1,
        frontier_opus_runs=4,
        frontier_expand_on_three=True,
        frontier_expand_runs=8,
        frontier_early_stop=True,
    )
    cal.update(overrides)
    return load_config(None, {
        "calib": cal,
        "package": dict(agent_hours=8, task_cpus=4, task_memory_mb=8192),
    })


def _mk_runs(cfg: dict, who: str, outcomes: list[str | None], *, limits=None, policy="frontier", wave=1,
             model=None, verifier_identity=None, pkg_sha=None, epoch=0):
    lim = limits or dict(agent_sec=28800.0, cpus=4, memory_mb=8192)
    vid = verifier_identity if verifier_identity is not None else calib.frontier_role_identity(cfg, who)
    mdl = model if model is not None else calib.role_model(cfg["calib"], who)
    out = []
    for i, o in enumerate(outcomes):
        rec = dict(
            who=who, n=i + 1, model=mdl, verifier_identity=vid,
            outcome=o, result_type=o or None, minutes=30.0 if o else None,
            policy=policy, limits=lim, wave=wave, epoch=epoch,
            job_name=f"tbsgen-doi-x-{who}{i+1}",
        )
        if pkg_sha is not None:
            rec["pkg_sha"] = pkg_sha
        out.append(rec)
    return out


# ------------------------------------------------------------------ config validation & pool route guard (P1-7)
def test_frontier_config_validation_and_overlay():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "tbs-prod-frontier-fast.toml"
    cfg = load_config(cfg_path)
    assert calib.policy(cfg) == "frontier"
    assert calib.is_wave_policy(cfg) is True
    assert calib.keep_labels(cfg) == {"hard", "frontier"}
    assert calib.frontier_stages(cfg) == [("neon", 1, None), ("teacher", 4, 2)]

    # Alias "opus" normalizes to "teacher"
    cfg_alias = _frontier_cfg(frontier_order=["opus", "neon"])
    assert [w for w, _, _ in calib.frontier_stages(cfg_alias)] == ["teacher", "neon"]

    # Invalid configs rejected cleanly
    with pytest.raises(ValueError, match="frontier_order"):
        _frontier_cfg(frontier_order=["glm"])
    with pytest.raises(ValueError, match="duplicate"):
        _frontier_cfg(frontier_order=["opus", "teacher"])
    with pytest.raises(ValueError, match="runs > 0"):
        _frontier_cfg(frontier_neon_runs=0, frontier_opus_runs=0)
    with pytest.raises(ValueError, match="frontier_expand_runs"):
        _frontier_cfg(frontier_expand_runs=7)
    with pytest.raises(ValueError, match="frontier_neon_batch_size"):
        _frontier_cfg(frontier_neon_batch_size=0)

    # P1-7: [concurrency] enabled with active Neon stage MUST explicitly route S9:neon
    with pytest.raises(ValueError, match="S9:neon"):
        load_config(None, {
            "calib": dict(policy="frontier", frontier_order=["neon", "teacher"], frontier_neon_runs=1,
                          frontier_opus_runs=4),
            "concurrency": {"pools": {"opus": {"cap": 4, "reserve": {}}}},
        })
    # Opus-only frontier with [concurrency] does NOT require S9:neon route
    cfg_opus_only = load_config(None, {
        "calib": dict(policy="frontier", frontier_order=["teacher"], frontier_neon_runs=0, frontier_opus_runs=4),
        "concurrency": {"pools": {"opus": {"cap": 4, "reserve": {}}}},
    })
    assert calib.frontier_stages(cfg_opus_only) == [("teacher", 4, None)]


# ------------------------------------------------------------------ fast-screen (1x neon + opus / pure 1x neon)
def test_frontier_fast_screen_one_neon_then_opus():
    cfg = _frontier_cfg(frontier_neon_runs=1, frontier_opus_runs=2)
    assert calib.frontier_plan([], cfg) == ("run", "neon", 1)
    assert calib.frontier_plan(_mk_runs(cfg, "neon", [None]), cfg) == ("wait", None, 0)
    # 1/1 neon pass -> immediate neon_easy drop without ever launching Opus!
    assert calib.frontier_plan(_mk_runs(cfg, "neon", ["pass"]), cfg) == ("label", "neon_easy", 0)
    # 0/1 neon fail -> advances to Opus (2 runs)
    n0 = _mk_runs(cfg, "neon", ["fail"])
    assert calib.frontier_plan(n0, cfg) == ("run", "teacher", 2)
    assert calib.frontier_plan(n0 + _mk_runs(cfg, "teacher", ["pass", "pass"]), cfg) == ("label", "opus_easy", 0)
    assert calib.frontier_plan(n0 + _mk_runs(cfg, "teacher", ["pass", "fail"]), cfg) == ("label", "hard", 0)
    assert calib.frontier_plan(n0 + _mk_runs(cfg, "teacher", ["fail", "fail"]), cfg) == ("label", "frontier", 0)


def test_frontier_pure_single_neon_screen():
    cfg = _frontier_cfg(frontier_neon_runs=1, frontier_opus_runs=0)
    assert calib.frontier_plan([], cfg) == ("run", "neon", 1)
    assert calib.frontier_plan(_mk_runs(cfg, "neon", ["pass"]), cfg) == ("label", "neon_easy", 0)
    assert calib.frontier_plan(_mk_runs(cfg, "neon", ["fail"]), cfg) == ("label", "frontier", 0)


# ------------------------------------------------------------------ full pass@4 with 3/4 -> expand & dynamic flags (P2-1)
def test_frontier_pass_at_4_expand_on_three_and_early_stop():
    cfg = _frontier_cfg(
        frontier_order=["opus", "neon"],
        frontier_opus_runs=4,
        frontier_neon_runs=4,
        frontier_opus_batch_size=2,
        frontier_neon_batch_size=2,
        frontier_expand_on_three=True,
        frontier_expand_runs=8,
        frontier_early_stop=True,
    )
    assert calib.frontier_plan([], cfg) == ("run", "teacher", 2)
    assert calib.frontier_plan(_mk_runs(cfg, "teacher", ["pass", None]), cfg) == ("wait", None, 0)
    assert calib.frontier_plan(_mk_runs(cfg, "teacher", ["pass", "pass"]), cfg) == ("run", "teacher", 2)
    assert calib.frontier_plan(_mk_runs(cfg, "teacher", ["pass", "pass", "pass", None]), cfg) == ("wait", None, 0)
    assert calib.frontier_plan(_mk_runs(cfg, "teacher", ["pass", "pass", "pass", "pass"]), cfg) == ("label", "opus_easy", 0)
    o3 = _mk_runs(cfg, "teacher", ["pass", "pass", "pass", "fail"])
    assert calib.frontier_plan(o3, cfg) == ("run", "teacher", 2)
    o5 = _mk_runs(cfg, "teacher", ["pass", "pass", "pass", "fail", "pass", "pass"])
    assert calib.frontier_plan(o5, cfg) == ("label", "opus_easy", 0)
    o5_pend = _mk_runs(cfg, "teacher", ["pass", "pass", "pass", "fail", "pass", "pass", None, None])
    assert calib.frontier_plan(o5_pend, cfg) == ("label", "opus_easy", 0)
    o4of8 = _mk_runs(cfg, "teacher", ["pass", "pass", "pass", "fail", "pass", "fail", "fail", "fail"])
    assert calib.frontier_plan(o4of8, cfg) == ("run", "neon", 2)
    n2of4 = _mk_runs(cfg, "neon", ["pass", "fail", "pass", "fail"])
    assert calib.frontier_plan(o4of8 + n2of4, cfg) == ("label", "hard", 0)
    cnt = calib.frontier_counts(o4of8 + n2of4, cfg)
    summ = calib.frontier_summary(cnt, cfg, "hard")
    assert summ["opus_pass"] == 4 and summ["opus_n"] == 8 and "opus_expanded_8" in summ["flags"]
    assert summ["neon_pass"] == 2 and summ["neon_n"] == 4

    # P2-1: non-8 expansion target emits accurate flag (e.g. opus_expanded_6)
    cfg6 = _frontier_cfg(frontier_order=["opus"], frontier_opus_runs=4, frontier_neon_runs=0,
                         frontier_expand_on_three=True, frontier_expand_runs=6)
    o3of6 = _mk_runs(cfg6, "teacher", ["pass", "pass", "pass", "fail", "fail", "fail"])
    assert calib.frontier_plan(o3of6, cfg6) == ("label", "hard", 0)
    s6 = calib.frontier_summary(calib.frontier_counts(o3of6, cfg6), cfg6, "hard")
    assert "opus_expanded_6" in s6["flags"] and "opus_expanded_8" not in s6["flags"]

    # With expand_on_three=False, 3/4 drops immediately on the 3rd pass
    cfg_no_exp = _frontier_cfg(frontier_order=["opus"], frontier_opus_runs=4, frontier_neon_runs=0,
                               frontier_expand_on_three=False, frontier_early_stop=True)
    assert calib.frontier_plan(_mk_runs(cfg_no_exp, "teacher", ["pass", "pass", "pass", None]), cfg_no_exp) == ("label", "opus_easy", 0)


# ------------------------------------------------------------------ P0-1: verifier identity binding
def test_frontier_verifier_identity_prevents_stale_model_or_effort_reuse(tmp_path):
    cfg_old = _frontier_cfg(neon_model="google/gemini-old", teacher_model="claude-opus-old", teacher_effort="medium")
    cfg_new = _frontier_cfg(neon_model="google/gemini-4-neon-xhigh", teacher_model="claude-opus-5-5", teacher_effort="high")

    # Runs recorded under old verifier model / effort MUST NOT count under new official verifier config
    old_runs = _mk_runs(cfg_old, "neon", ["fail"]) + _mk_runs(cfg_old, "teacher", ["pass", "fail", "fail", "fail"])
    assert calib.current_runs(old_runs, cfg_new) == []
    assert calib.frontier_plan(old_runs, cfg_new) == ("run", "neon", 1)

    # Same model but different effort or agent ALSO excluded
    wrong_effort = _mk_runs(
        cfg_new, "teacher", ["fail", "fail", "fail", "fail"],
        verifier_identity=dict(model="claude-opus-5-5", agent="claude-code", effort="low"),
    )
    assert calib.current_runs(wrong_effort, cfg_new) == []

    # S10 _needs_ds4_rescore catches stale verifier evidence even if calib_label matches
    cfg_run = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "calib": dict(policy="frontier", neon_model="google/gemini-4-neon-xhigh", teacher_model="claude-opus-5-5",
                      frontier_order=["neon", "teacher"], frontier_neon_runs=1, frontier_opus_runs=4),
        "package": dict(agent_hours=8, task_cpus=4, task_memory_mb=8192),
    })
    P = Pipeline(cfg_run, clients={})
    it = P.store.item("doi-stale-id")
    pkg = it.p("pkg")
    pkg.mkdir(parents=True)
    (pkg / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    sha = calib.pkg_sha(pkg)
    it.state.update(stage="S10", status="active", calib_epoch=0, calib_label="hard")
    it.save()
    stale = _mk_runs(cfg_old, "neon", ["fail"], pkg_sha=sha) + _mk_runs(cfg_old, "teacher", ["pass", "fail", "fail", "fail"], pkg_sha=sha)
    write_json(it.p("calib", "runs.json"), stale)
    assert stages_b._needs_ds4_rescore(P, it) is True


def test_frontier_availability_and_infra_park():
    cfg_no_neon = _frontier_cfg(neon_available=False)
    assert calib.frontier_plan([], cfg_no_neon) == ("label", "parked:neon_unavailable", 0)
    cfg_no_opus = _frontier_cfg(frontier_neon_runs=1, frontier_opus_runs=2, teacher_available=False)
    assert calib.frontier_plan(_mk_runs(cfg_no_opus, "neon", ["fail"]), cfg_no_opus) == ("label", "parked:teacher_unavailable", 0)
    cfg_inf = _frontier_cfg(frontier_neon_runs=1, frontier_opus_runs=0, infra_retries=1)
    r_inf1 = _mk_runs(cfg_inf, "neon", ["infra"], wave=1)
    assert calib.frontier_plan(r_inf1, cfg_inf) == ("run", "neon", 1)
    r_inf2 = r_inf1 + _mk_runs(cfg_inf, "neon", ["infra"], wave=2)
    act, lab, _ = calib.frontier_plan(r_inf2, cfg_inf)
    assert act == "label" and lab.startswith("parked:")


# ------------------------------------------------------------------ Neon job_config, prepare, & AgyOAuth _api_status (P0-2, P1-1)
def test_neon_job_config_and_prepare(tmp_path):
    pkg = tmp_path / "item" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "task.toml").write_text(
        '[agent]\ntimeout_sec = 28800\nnetwork_mode = "allowlist"\nallowed_hosts = []\n'
        '[environment]\ncpus = 4\nmemory_mb = 8192\n'
    )
    cfg = _frontier_cfg(
        neon_model="google/gemini-4-neon-xhigh",
        neon_agent="agy_oauth:AgyOAuth",
        neon_binary_path="/opt/bin/agy",
        neon_launcher="harbor-neon.sh",
        neon_harbor_root=str(tmp_path),
        neon_environment="tbs_h20_env:Gu26DockerEnvironmentNoSwapGatedNet",
        allow_submit=True,
        jobs_dir=str(tmp_path / "jobs"),
    )
    conf = calib.job_config(cfg, pkg, "neon", "tbsgen-doi-x-neon1")
    ag = conf["agents"][0]
    assert ag["import_path"] == "agy_oauth:AgyOAuth"
    assert ag["model_name"] == "google/gemini-4-neon-xhigh"
    assert ag["kwargs"]["binary_path"] == "/opt/bin/agy"
    assert "daily-cloudcode-pa.googleapis.com" in ag["extra_allowed_hosts"]
    assert conf["environment"]["import_path"] == "tbs_h20_env:Gu26DockerEnvironmentNoSwapGatedNet"

    rec = calib.prepare(cfg, tmp_path / "item", "neon", 1)
    assert rec["who"] == "neon"
    assert rec["model"] == "google/gemini-4-neon-xhigh"
    assert rec["policy"] == "frontier"
    assert rec["verifier_identity"] == calib.frontier_role_identity(cfg, "neon")
    assert "blocked" not in rec


def test_agy_oauth_api_status_precision_and_recall(tmp_path):
    def _mk_trial(name, *, err_txt=None, events=None, reward=0.0):
        t = tmp_path / name
        (t / "agent").mkdir(parents=True)
        (t / "result.json").write_text(json.dumps({
            "verifier_result": {"rewards": {"reward": reward}},
            "agent_execution": {"started_at": "2026-12-27T00:00:00Z", "finished_at": "2026-12-27T00:01:00Z"},
        }))
        if err_txt is not None:
            (t / "agent" / "antigravity-cli.err").write_text(err_txt)
        if events is not None:
            (t / "agent" / "antigravity-stream.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
        return t

    # P0-2 case 1: generic outer message MUST NOT shadow nested structured error {code: 429, status: RESOURCE_EXHAUSTED}
    t_nested = _mk_trial("nested_429", events=[
        {"event": "error", "message": "request failed", "error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}},
    ])
    res_nested = calib.classify_trial(t_nested, "google/gemini-4-neon-xhigh")
    assert res_nested["outcome"] == "infra" and res_nested["api_status"] == 429

    # P0-2 case 2: numeric structured error code without matching prose
    t_num = _mk_trial("num_503", events=[{"event": "error", "error": {"code": 503}}])
    res_num = calib.classify_trial(t_num, "google/gemini-4-neon-xhigh")
    assert res_num["outcome"] == "infra" and res_num["api_status"] == 503

    # P0-2 case 3: later generic error MUST NOT mask earlier provider failure in the same failed turn
    t_masked = _mk_trial("masked_429", events=[
        {"event": "error", "error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}},
        {"event": "error", "message": "agent turn aborted"},
    ])
    res_masked = calib.classify_trial(t_masked, "google/gemini-4-neon-xhigh")
    assert res_masked["outcome"] == "infra" and res_masked["api_status"] == 429

    # P1-1 case 1: benign stderr mentioning OAuth token refresh or internal cache -> real fail, NOT infra!
    t_benign1 = _mk_trial("benign_oauth", err_txt="INFO: OAuth token refreshed successfully\n")
    res_b1 = calib.classify_trial(t_benign1, "google/gemini-4-neon-xhigh")
    assert res_b1["outcome"] == "fail" and res_b1["api_status"] is None

    t_benign2 = _mk_trial("benign_internal", err_txt="WARNING: Internal cache unavailable, falling back to disk\n")
    res_b2 = calib.classify_trial(t_benign2, "google/gemini-4-neon-xhigh")
    assert res_b2["outcome"] == "fail" and res_b2["api_status"] is None

    # P1-1 case 2: recovered HTTP 503 followed by a successful terminal result -> real fail, NOT infra!
    t_recov = _mk_trial("recovered_503", err_txt="HTTP 503 transient retry\n", events=[
        {"event": "error", "error": {"code": 503, "status": "UNAVAILABLE"}},
        {"event": "result", "is_error": False, "result": "completed analysis"},
    ])
    res_recov = calib.classify_trial(t_recov, "google/gemini-4-neon-xhigh")
    assert res_recov["outcome"] == "fail" and res_recov["api_status"] is None

    # Tool result with is_error=True mentioning 429 -> real fail, NOT infra!
    t_tool = _mk_trial("tool_429", err_txt="", events=[
        {"type": "tool_result", "is_error": True, "error": "429 RESOURCE_EXHAUSTED in mock test"},
    ])
    res_tool = calib.classify_trial(t_tool, "google/gemini-4-neon-xhigh")
    assert res_tool["outcome"] == "fail" and res_tool["api_status"] is None

    # Explicit stderr quota failure & official agy >= 1.2.6 AGY_ERROR marker -> infra
    t_err = _mk_trial("stderr_quota", err_txt="Error: HTTP 429 RESOURCE_EXHAUSTED: quota exceeded\n")
    res_err = calib.classify_trial(t_err, "google/gemini-4-neon-xhigh")
    assert res_err["outcome"] == "infra" and res_err["quota"] is True and res_err["api_status"] == 429

    t_agy_marker = _mk_trial(
        "stderr_agy_marker",
        err_txt='AGY_ERROR: {"short_error":"upstream unavailable","status":"UNAVAILABLE","retryable":true}\n',
    )
    res_agy_marker = calib.classify_trial(t_agy_marker, "google/gemini-4-neon-xhigh")
    assert res_agy_marker["outcome"] == "infra" and res_agy_marker["api_status"] == 503


# ------------------------------------------------------------------ P1-2, P1-3, P1-4, P1-5, P1-6, P2-2 integration tests
def test_frontier_availability_and_frozen_reconciliation(tmp_path):
    """P1-2 & P1-3: unbatched unavailable Neon intent is cancelled & item parks cleanly even with allow_submit=false."""
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "calib": {
            "policy": "frontier",
            "allow_submit": False,
            "jobs_dir": str(tmp_path / "jobs"),
            "frontier_order": ["neon", "teacher"],
            "frontier_neon_runs": 1,
            "frontier_opus_runs": 4,
            "frontier_neon_batch_size": None,
            "frontier_opus_batch_size": None,
            "neon_available": True,
        },
        "package": {"agent_hours": 8, "task_cpus": 4, "task_memory_mb": 8192},
        "review": {"enabled": False},
    })
    P = Pipeline(cfg, clients={})
    it = P.store.item("doi-avail")
    pkg = it.p("pkg")
    pkg.mkdir(parents=True)
    (pkg / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    it.state.update(stage="S9", status="active", calib_epoch=0)
    it.save()

    # Step 1: prepare unbatched neon1 intent with allow_submit=false
    stages_b.s9(P, it)
    it.load()
    runs = json.loads(it.p("calib", "runs.json").read_text())
    assert len(runs) == 1 and runs[0]["who"] == "neon" and runs[0]["state"] == "intent"

    # Flip neon_available=False while allow_submit stays False
    cfg["calib"]["neon_available"] = False
    # P1-2: unbatched intent is now surplus and manual_launch refuses to submit it
    assert len(stages_b._surplus_students(P, it, runs)) == 1
    with pytest.raises(ValueError, match="not the current open attempt"):
        stages_b.manual_launch(P, it, runs[0]["job_name"], 1)
    # Intent was cancelled by manual_launch's pre-check; poll_calibration finalizes park while allow_submit=False
    assert stages_b.reschedulable(cfg, it, P) is True
    res = stages_b.poll_calibration(P, it)
    it.load()
    assert res and res["action"] == "parked"
    assert it.state["status"] == "parked"
    assert it.state["calib_label"] == "parked:neon_unavailable"


def test_frontier_stale_hardening_and_s9r_migration(tmp_path):
    """P1-4 & P1-5: stale harden_pending is exempted; S9R ds4-medium item switched to frontier returns to S9 (not dropped)."""
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "calib": {
            "policy": "frontier",
            "allow_submit": False,
            "jobs_dir": str(tmp_path / "jobs"),
            "frontier_order": ["neon", "teacher"],
            "frontier_neon_runs": 1,
            "frontier_opus_runs": 4,
        },
        "package": {"agent_hours": 8, "task_cpus": 4, "task_memory_mb": 8192},
        "review": {"enabled": True},
    })
    P = Pipeline(cfg, clients={})

    # P1-4: unstarted stale harden_pending MUST NOT run under frontier
    it_h = P.store.item("doi-harden-stale")
    it_h.state.update(stage="S9", status="active", harden_pending={"round": 1, "epoch": 0, "base": "x", "trigger": "t"})
    it_h.save()
    assert stages_b.harden_needs_step(it_h, cfg) is False
    # Once materially started (harden_started=True), it still finishes
    it_h.state["harden_started"] = True
    assert stages_b.harden_needs_step(it_h, cfg) is True

    # P1-5: S9R item with DS4 label "medium" switched to frontier -> returns to S9, NEVER dropped!
    it_r = P.store.item("doi-s9r-migrate")
    pkg = it_r.p("pkg")
    pkg.mkdir(parents=True)
    (pkg / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    it_r.state.update(stage="S9R", status="active", calib_epoch=0, calib_label="medium", review_round=1)
    it_r.save()
    assert stages_b._ds4_ineligible_label(P, it_r) is None
    assert stages_b._frontier_needs_recalib(P, it_r) is True
    stages_b.s9r(P, it_r)
    it_r.load()
    assert it_r.state["stage"] == "S9" and it_r.state["status"] == "active"
    assert "calib_label" not in it_r.state


def test_frontier_neon_slot_lock_mutual_exclusion_with_fallback(tmp_path):
    """P1-6: fallback slot_lock(P) and split slot_lock(P, 'neon') acquire the same Neon pool lock."""
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run"), "split_locks": True},
        "calib": {
            "policy": "frontier",
            "frontier_order": ["neon", "teacher"],
            "frontier_neon_runs": 1,
            "frontier_opus_runs": 4,
        },
        "concurrency": {
            "pools": {"neon": {"cap": 1, "reserve": {}}, "opus": {"cap": 2, "reserve": {}}},
            "routes": {"S9:neon": "neon", "S9:teacher": "opus"},
        },
    })
    P = Pipeline(cfg, clients={})
    assert pools.pool_of(cfg, "S9:neon") == ("neon", "neon")

    entered = threading.Event()
    acquired_second = threading.Event()
    release_first = threading.Event()

    def _holder():
        with stages_b.slot_lock(P):  # fallback lock path used by manual_launch
            entered.set()
            release_first.wait(5)

    t1 = threading.Thread(target=_holder)
    t1.start()
    assert entered.wait(5)

    def _contender():
        with stages_b.slot_lock(P, "neon"):  # split lock path used by automatic S9 worker
            acquired_second.set()

    t2 = threading.Thread(target=_contender)
    t2.start()
    time.sleep(0.05)
    assert not acquired_second.is_set(), "split S9:neon lock bypassed fallback slot_lock()"
    release_first.set()
    t1.join(5)
    t2.join(5)
    assert acquired_second.is_set()


def test_frontier_review_note_reflects_actual_roles_and_timeouts(tmp_path):
    """P2-2: frontier review prompt reflects Neon-only runs and timeout counts accurately."""
    cfg = _frontier_cfg(frontier_order=["neon"], frontier_neon_runs=1, frontier_opus_runs=0)
    item = tmp_path / "doi-r"
    (item / "calib").mkdir(parents=True)
    write_json(item / "thresholds.json", {"thresholds": {"acc": {"direction": ">=", "threshold": 0.9}}})
    runs = _mk_runs(cfg, "neon", ["fail"])
    runs[0]["result_type"] = "timeout_with_output"
    write_json(item / "calib" / "runs.json", runs)
    text = review.instruction(cfg, item, {"calib_label": "frontier"}, 1, {"suspected_scopes": [], "digests": []})
    assert "Neon: 0/1 passed, including 1 timeout(s)" in text
    assert "neither the student nor the teacher solved it" not in text


def test_frontier_early_drop_ready():
    cfg = _frontier_cfg(frontier_order=["opus", "neon"], frontier_opus_runs=4, frontier_neon_runs=4,
                        frontier_expand_on_three=False, frontier_early_stop=True)
    pend = [dict(who="teacher", job_name="tbsgen-x-teacher4", outcome=None, remote_route=False)]
    assert stages_b._s9_early_drop_ready(cfg, "opus_easy", pend) is True
    assert stages_b._s9_early_drop_ready(cfg, "hard", pend) is False
    assert stages_b._s9_early_drop_ready(cfg, "frontier", pend) is False
    assert stages_b._s9_early_drop_ready(cfg, "parked:infra", pend) is False
