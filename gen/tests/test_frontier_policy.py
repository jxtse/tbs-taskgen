"""Tests for calib.policy = 'frontier' (Gemini 4 Neon + Claude Opus 5.5 acceptance & fast-screen)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tbsgen import calib, stages_b
from tbsgen.config import load_config


def _mk_runs(who: str, outcomes: list[str | None], *, limits=None, policy="frontier", wave=1):
    lim = limits or dict(agent_sec=28800.0, cpus=4, memory_mb=8192)
    return [
        dict(who=who, n=i + 1, outcome=o, result_type=o or None, minutes=30.0 if o else None,
             policy=policy, limits=lim, wave=wave, job_name=f"tbsgen-doi-x-{who}{i+1}")
        for i, o in enumerate(outcomes)
    ]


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


# ------------------------------------------------------------------ config validation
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


# ------------------------------------------------------------------ fast-screen (1x neon + opus / pure 1x neon)
def test_frontier_fast_screen_one_neon_then_opus():
    cfg = _frontier_cfg(frontier_neon_runs=1, frontier_opus_runs=2)
    assert calib.frontier_plan([], cfg) == ("run", "neon", 1)
    assert calib.frontier_plan(_mk_runs("neon", [None]), cfg) == ("wait", None, 0)
    # 1/1 neon pass -> immediate neon_easy drop without ever launching Opus!
    assert calib.frontier_plan(_mk_runs("neon", ["pass"]), cfg) == ("label", "neon_easy", 0)
    # 0/1 neon fail -> advances to Opus (2 runs)
    n0 = _mk_runs("neon", ["fail"])
    assert calib.frontier_plan(n0, cfg) == ("run", "teacher", 2)
    assert calib.frontier_plan(n0 + _mk_runs("teacher", ["pass", "pass"]), cfg) == ("label", "opus_easy", 0)
    assert calib.frontier_plan(n0 + _mk_runs("teacher", ["pass", "fail"]), cfg) == ("label", "hard", 0)
    assert calib.frontier_plan(n0 + _mk_runs("teacher", ["fail", "fail"]), cfg) == ("label", "frontier", 0)


def test_frontier_pure_single_neon_screen():
    cfg = _frontier_cfg(frontier_neon_runs=1, frontier_opus_runs=0)
    assert calib.frontier_plan([], cfg) == ("run", "neon", 1)
    assert calib.frontier_plan(_mk_runs("neon", ["pass"]), cfg) == ("label", "neon_easy", 0)
    assert calib.frontier_plan(_mk_runs("neon", ["fail"]), cfg) == ("label", "frontier", 0)


# ------------------------------------------------------------------ full pass@4 with 3/4 -> expand to 8 & early-stop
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
    # Wave 1: launches 2 Opus (staged batch boundary)
    assert calib.frontier_plan([], cfg) == ("run", "teacher", 2)
    assert calib.frontier_plan(_mk_runs("teacher", ["pass", None]), cfg) == ("wait", None, 0)
    # 2/2 pass cannot drop yet (could still end 2/4 or 3/4->4/8): opens Wave 2 (2 more)
    assert calib.frontier_plan(_mk_runs("teacher", ["pass", "pass"]), cfg) == ("run", "teacher", 2)
    # 3/3 pass with #4 pending: must wait for #4 to distinguish 3/4 (expand) vs 4/4 (drop)
    assert calib.frontier_plan(_mk_runs("teacher", ["pass", "pass", "pass", None]), cfg) == ("wait", None, 0)
    # 4/4 pass -> immediately opus_easy (NEVER expands to 8 and NEVER launches Neon!)
    assert calib.frontier_plan(_mk_runs("teacher", ["pass", "pass", "pass", "pass"]), cfg) == ("label", "opus_easy", 0)
    # 3/4 pass -> expands target from 4 to 8 (launches next batch of 2: runs 5 & 6)
    o3 = _mk_runs("teacher", ["pass", "pass", "pass", "fail"])
    assert calib.frontier_plan(o3, cfg) == ("run", "teacher", 2)
    # 5 passes during expanded 8-run wave -> immediate early-stop opus_easy (even with #7/#8 unrun or pending!)
    o5 = _mk_runs("teacher", ["pass", "pass", "pass", "fail", "pass", "pass"])
    assert calib.frontier_plan(o5, cfg) == ("label", "opus_easy", 0)
    o5_pend = _mk_runs("teacher", ["pass", "pass", "pass", "fail", "pass", "pass", None, None])
    assert calib.frontier_plan(o5_pend, cfg) == ("label", "opus_easy", 0)
    # 4/8 pass (<= 50%) -> Opus gate PASSED, now launches Neon Wave 1 (2 runs)
    o4of8 = _mk_runs("teacher", ["pass", "pass", "pass", "fail", "pass", "fail", "fail", "fail"])
    assert calib.frontier_plan(o4of8, cfg) == ("run", "neon", 2)
    # Neon 2/4 pass -> both <= 50% -> label "hard" (at least one pass across models)
    n2of4 = _mk_runs("neon", ["pass", "fail", "pass", "fail"])
    assert calib.frontier_plan(o4of8 + n2of4, cfg) == ("label", "hard", 0)
    # Summary tracks both models and expansion flags
    cnt = calib.frontier_counts(o4of8 + n2of4, cfg)
    summ = calib.frontier_summary(cnt, cfg, "hard")
    assert summ["opus_pass"] == 4 and summ["opus_n"] == 8 and "opus_expanded_8" in summ["flags"]
    assert summ["neon_pass"] == 2 and summ["neon_n"] == 4

    # With expand_on_three=False, 3/4 drops immediately on the 3rd pass
    cfg_no_exp = _frontier_cfg(frontier_order=["opus"], frontier_opus_runs=4, frontier_neon_runs=0,
                               frontier_expand_on_three=False, frontier_early_stop=True)
    assert calib.frontier_plan(_mk_runs("teacher", ["pass", "pass", "pass", None]), cfg_no_exp) == ("label", "opus_easy", 0)


def test_frontier_availability_and_infra_park():
    cfg_no_neon = _frontier_cfg(neon_available=False)
    assert calib.frontier_plan([], cfg_no_neon) == ("label", "parked:neon_unavailable", 0)
    cfg_no_opus = _frontier_cfg(frontier_neon_runs=1, frontier_opus_runs=2, teacher_available=False)
    assert calib.frontier_plan(_mk_runs("neon", ["fail"]), cfg_no_opus) == ("label", "parked:teacher_unavailable", 0)
    # Infra wave retries up to infra_retries, then parks
    cfg_inf = _frontier_cfg(frontier_neon_runs=1, frontier_opus_runs=0, infra_retries=1)
    r_inf1 = _mk_runs("neon", ["infra"], wave=1)
    assert calib.frontier_plan(r_inf1, cfg_inf) == ("run", "neon", 1)
    r_inf2 = r_inf1 + _mk_runs("neon", ["infra"], wave=2)
    act, lab, _ = calib.frontier_plan(r_inf2, cfg_inf)
    assert act == "label" and lab.startswith("parked:")


# ------------------------------------------------------------------ Neon job_config, prepare, & AgyOAuth infra detection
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
    assert "blocked" not in rec


def test_agy_oauth_quota_error_classified_as_infra_not_fail(tmp_path):
    # Quota/auth error in antigravity-cli.err -> infra (never falsely marks an easy task as fail/frontier!)
    t1 = tmp_path / "trial_quota"
    (t1 / "agent").mkdir(parents=True)
    (t1 / "result.json").write_text(json.dumps({
        "verifier_result": {"rewards": {"reward": 0.0}},
        "agent_execution": {"started_at": "2026-12-27T00:00:00Z", "finished_at": "2026-12-27T00:01:00Z"},
    }))
    (t1 / "agent" / "antigravity-cli.err").write_text("Error: 429 RESOURCE_EXHAUSTED: quota exceeded\n")
    res = calib.classify_trial(t1, "google/gemini-4-neon-xhigh")
    assert res["outcome"] == "infra" and res["quota"] is True and res["api_status"] == 429

    # Normal agent stream mentioning "oauth token" in tool_result (even with is_error=True) -> real fail
    t2 = tmp_path / "trial_real_fail"
    (t2 / "agent").mkdir(parents=True)
    (t2 / "result.json").write_text(json.dumps({
        "verifier_result": {"rewards": {"reward": 0.0}},
    }))
    (t2 / "agent" / "antigravity-cli.err").write_text("")
    (t2 / "agent" / "antigravity-stream.jsonl").write_text(
        json.dumps({"type": "tool_result", "is_error": True, "error": "429 RESOURCE_EXHAUSTED in mock test"}) + "\n"
    )
    res2 = calib.classify_trial(t2, "google/gemini-4-neon-xhigh")
    assert res2["outcome"] == "fail" and res2["quota"] is False

    # Top-level Antigravity CLI stream event="error" with UNAVAILABLE / 503 -> infra
    t3 = tmp_path / "trial_stream_err"
    (t3 / "agent").mkdir(parents=True)
    (t3 / "result.json").write_text(json.dumps({
        "verifier_result": {"rewards": {"reward": 0.0}},
    }))
    (t3 / "agent" / "antigravity-stream.jsonl").write_text(
        json.dumps({"event": "error", "message": "HTTP 503 UNAVAILABLE: upstream reset"}) + "\n"
    )
    res3 = calib.classify_trial(t3, "google/gemini-4-neon-xhigh")
    assert res3["outcome"] == "infra" and res3["api_status"] == 503


def test_frontier_surplus_intents_and_early_drop_ready():
    cfg = _frontier_cfg(frontier_order=["opus", "neon"], frontier_opus_runs=4, frontier_neon_runs=4,
                        frontier_expand_on_three=False, frontier_early_stop=True)
    pend = [dict(who="teacher", job_name="tbsgen-x-teacher4", outcome=None, remote_route=False)]
    assert stages_b._s9_early_drop_ready(cfg, "opus_easy", pend) is True
    assert stages_b._s9_early_drop_ready(cfg, "hard", pend) is False
    assert stages_b._s9_early_drop_ready(cfg, "frontier", pend) is False
    assert stages_b._s9_early_drop_ready(cfg, "parked:infra", pend) is False


def test_frontier_s9_reschedulable_surplus_and_pools(tmp_path):
    from tbsgen import pools
    from tbsgen.pipeline import Pipeline
    from tbsgen.state import write_json

    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "calib": {
            "policy": "frontier",
            "allow_submit": False,
            "jobs_dir": str(tmp_path / "jobs"),
            "frontier_order": ["neon", "teacher"],
            "frontier_neon_runs": 1,
            "frontier_opus_runs": 4,
            "frontier_opus_batch_size": 2,
            "frontier_expand_on_three": True,
            "frontier_early_stop": True,
            "neon_available": True,
            "teacher_available": True,
        },
        "package": {"agent_hours": 8, "task_cpus": 4, "task_memory_mb": 8192},
        "review": {"enabled": False},
        "concurrency": {
            "pools": {
                "opus": {"cap": 2, "reserve": {}},
                "neon": {"cap": 1, "reserve": {}},
            },
            "routes": {
                "S9:neon": "neon",
                "S9:teacher": "opus",
            },
        },
    })
    P = Pipeline(cfg, clients={})
    it = P.store.item("doi-frontier1")
    pkg = it.p("pkg")
    pkg.mkdir(parents=True)
    (pkg / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    it.state.update(stage="S9", status="active", calib_epoch=0)
    it.save()
    sha = calib.pkg_sha(pkg)
    lim = dict(agent_sec=28800.0, cpus=4, memory_mb=8192)

    # Pool routing works for S9:neon
    assert pools.pool_of(cfg, "S9:neon") == ("neon", "neon")
    assert pools.pool_of(cfg, "neon") == ("neon", "neon")
    assert pools.admit(P, "S9:neon") is None

    # Step 1: allow_submit=False prepares neon1 intent and waits
    stages_b.s9(P, it)
    it.load()
    runs = json.loads(it.p("calib", "runs.json").read_text())
    assert len(runs) == 1 and runs[0]["who"] == "neon" and runs[0]["policy"] == "frontier"
    assert it.state["status"] == "waiting"

    # Neon 1/1 pass -> reschedulable wakes and drops as neon_easy even with allow_submit=False
    runs[0].update(state="finished", outcome="pass", result_type="pass", minutes=12.0, pkg_sha=sha, limits=lim)
    write_json(it.p("calib", "runs.json"), runs)
    assert stages_b.reschedulable(cfg, it, P) is True
    it.state["status"] = "active"
    it.save()
    stages_b.s9(P, it)
    it.load()
    assert it.state["status"] == "dropped"
    assert it.state["calib_label"] == "neon_easy"
    assert "neon_easy" in it.state["reason"]

    # Unbatched frontier must NOT cancel unsent intents when paused/unavailable
    cfg_unbatched = load_config(None, {
        "run": {"root": str(tmp_path / "run2")},
        "calib": {
            "policy": "frontier",
            "frontier_order": ["neon", "teacher"],
            "frontier_neon_runs": 1,
            "frontier_opus_runs": 4,
            "frontier_neon_batch_size": None,
            "frontier_opus_batch_size": None,
            "frontier_early_stop": True,
            "teacher_available": False,
        },
        "package": {"agent_hours": 8, "task_cpus": 4, "task_memory_mb": 8192},
    })
    P2 = Pipeline(cfg_unbatched, clients={})
    it2 = P2.store.item("doi-frontier2")
    pkg2 = it2.p("pkg")
    pkg2.mkdir(parents=True)
    (pkg2 / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    it2.state.update(stage="S9", status="active", calib_epoch=0)
    it2.save()
    sha2 = calib.pkg_sha(pkg2)
    r_unb = [
        dict(who="neon", n=1, outcome="fail", result_type="fail_delivered", policy="frontier",
             limits=lim, pkg_sha=sha2, epoch=0, job_name="j-n1"),
        dict(who="teacher", n=1, outcome=None, state="intent", policy="frontier",
             limits=lim, pkg_sha=sha2, epoch=0, job_name="j-t1", remote_route=False),
    ]
    assert stages_b._surplus_students(P2, it2, r_unb) == []

    # frontier_evidence records both teacher and neon counts under policy="frontier"
    ev = calib.frontier_evidence(
        [dict(who="neon", outcome="fail", result_type="fail_delivered"),
         dict(who="teacher", outcome="fail", result_type="timeout_with_output")],
        cfg,
    )
    assert ev["neon_runs"] == 1 and ev["neon_decisive"] == 1 and ev["neon_timeouts"] == 0
    assert ev["teacher_runs"] == 1 and ev["teacher_timeouts"] == 1
