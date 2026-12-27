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

    # Official agy >= 1.2.6 AGY_ERROR markers (including >8KB long payload without truncation!) -> infra
    t_agy_marker = _mk_trial(
        "stderr_agy_marker",
        err_txt='AGY_ERROR: {"short_error":"upstream unavailable","status":"UNAVAILABLE","retryable":true}\n',
    )
    res_agy_marker = calib.classify_trial(t_agy_marker, "google/gemini-4-neon-xhigh")
    assert res_agy_marker["outcome"] == "infra" and res_agy_marker["api_status"] == 503

    t_agy_long = _mk_trial(
        "stderr_agy_long_payload",
        err_txt='AGY_ERROR: ' + json.dumps({"status": 503, "detail": "x" * 9000}) + "\n",
    )
    res_agy_long = calib.classify_trial(t_agy_long, "google/gemini-4-neon-xhigh")
    assert res_agy_long["outcome"] == "infra" and res_agy_long["api_status"] == 503

    # Any 5xx structured status (e.g. 501, 507) -> infra
    for sc in (501, 507):
        t_5xx = _mk_trial(f"agy_5xx_{sc}", err_txt=f'AGY_ERROR: {{"status": {sc}}}\n')
        assert calib.classify_trial(t_5xx, "google/gemini-4-neon-xhigh")["outcome"] == "infra"

    # Round 2 P0-2 case 1: nested numeric status (not `code`) -> infra
    t_num_status = _mk_trial("nested_num_status", events=[{"event": "error", "error": {"status": 503}}])
    res_ns = calib.classify_trial(t_num_status, "google/gemini-4-neon-xhigh")
    assert res_ns["outcome"] == "infra" and res_ns["api_status"] == 503

    # Round 2 P0-2 case 2: AGY_ERROR marker with numeric status -> infra
    t_agy_num = _mk_trial(
        "agy_num_status",
        err_txt='AGY_ERROR: {"status":429,"short_error":"request failed"}\n',
    )
    res_an = calib.classify_trial(t_agy_num, "google/gemini-4-neon-xhigh")
    assert res_an["outcome"] == "infra" and res_an["api_status"] == 429

    # Round 2 P0-2 case 3: earlier completed turn followed by generic error + fatal AGY_ERROR -> infra (not suppressed!)
    t_post_ok_err = _mk_trial(
        "post_ok_fatal",
        err_txt='AGY_ERROR: {"status":"UNAVAILABLE","short_error":"upstream died"}\n',
        events=[
            {"event": "result", "is_error": False, "result": "turn 1 ok"},
            {"event": "error", "message": "turn 2 aborted"},
        ],
    )
    res_poe = calib.classify_trial(t_post_ok_err, "google/gemini-4-neon-xhigh")
    assert res_poe["outcome"] == "infra" and res_poe["api_status"] == 503

    # Round 2 P1-1 case 1: benign INFO / negated rate-limit stderr -> real fail
    t_not_rl = _mk_trial("info_not_rate_limited", err_txt="INFO: not rate limited\n")
    res_nrl = calib.classify_trial(t_not_rl, "google/gemini-4-neon-xhigh")
    assert res_nrl["outcome"] == "fail" and res_nrl["api_status"] is None

    # Round 2 P1-1 case 2: recovered 503 followed by successful result with empty error="" -> real fail
    t_empty_err = _mk_trial("empty_err_ok", events=[
        {"event": "error", "error": {"status": 503}},
        {"event": "result", "is_error": False, "error": "", "result": "done"},
    ])
    res_ee = calib.classify_trial(t_empty_err, "google/gemini-4-neon-xhigh")
    assert res_ee["outcome"] == "fail" and res_ee["api_status"] is None

    # Round 3 P0-2: failed `done` event, `turn_complete` + fatal AGY_ERROR, and `result` with status=503 -> infra
    t_done_err = _mk_trial(
        "done_is_error_503",
        err_txt='AGY_ERROR: {"status":503,"short_error":"down"}\n',
        events=[
            {"event": "turn_complete"},
            {"event": "done", "is_error": True, "status": 503},
        ],
    )
    assert calib.classify_trial(t_done_err, "google/gemini-4-neon-xhigh")["outcome"] == "infra"

    t_turn_fatal = _mk_trial(
        "turn_complete_then_fatal",
        err_txt='AGY_ERROR: {"status":503,"short_error":"down"}\n',
        events=[{"event": "turn_complete"}],
    )
    assert calib.classify_trial(t_turn_fatal, "google/gemini-4-neon-xhigh")["outcome"] == "infra"

    t_res_503 = _mk_trial("result_status_503", events=[{"event": "result", "status": 503}])
    assert calib.classify_trial(t_res_503, "google/gemini-4-neon-xhigh")["outcome"] == "infra"

    # Normal successful result whose assistant prose mentions HTTP 503 -> real fail, NOT infra
    t_prose_503 = _mk_trial("result_prose_503", events=[
        {"event": "result", "is_error": False, "result": "My script retries HTTP 503 responses."},
    ])
    assert calib.classify_trial(t_prose_503, "google/gemini-4-neon-xhigh")["outcome"] == "fail"

    # Unstructured stderr prose (without AGY_ERROR or Harbor exception_info) NEVER triggers false infra
    for idx, line in enumerate([
        "INFO: no RATE_LIMIT_EXCEEDED errors\n",
        "INFO: no HTTP 429 errors\n",
        "no HTTP 429 errors observed\n",
        "no RATE_LIMIT_EXCEEDED errors\n",
        "no RPC error: UNAVAILABLE\n",
        "no invalid_grant errors\n",
        "[DEBUG] HTTP 429 retry test\n",
        "RPC Error: not UNAVAILABLE\n",
        "Error: no RPC error: RESOURCE_EXHAUSTED\n",
        "Error: no HTTP status 429\n",
    ]):
        t_neg = _mk_trial(f"neg_err_{idx}", err_txt=line)
        r_neg = calib.classify_trial(t_neg, "google/gemini-4-neon-xhigh")
        assert r_neg["outcome"] == "fail" and r_neg["api_status"] is None

    # Round 4 P0-1: failed terminal status MUST NOT erase earlier provider failure; named `code` detected
    t_done_failed = _mk_trial(
        "done_status_failed",
        err_txt='AGY_ERROR: {"status":503}\n',
        events=[
            {"event": "error", "status": 503},
            {"event": "done", "status": "failed"},
        ],
    )
    r_df = calib.classify_trial(t_done_failed, "google/gemini-4-neon-xhigh")
    assert r_df["outcome"] == "infra" and r_df["api_status"] == 503

    t_named_code = _mk_trial("result_named_code", events=[{"event": "result", "code": "RESOURCE_EXHAUSTED"}])
    r_nc = calib.classify_trial(t_named_code, "google/gemini-4-neon-xhigh")
    assert r_nc["outcome"] == "infra" and r_nc["api_status"] == 429

    # Round 5 P1-2: review.trace_digest digests Neon trajectory.json and antigravity-stream.jsonl
    t_stream = tmp_path / "neon_stream_digest"
    (t_stream / "agent").mkdir(parents=True)
    (t_stream / "agent" / "antigravity-stream.jsonl").write_text("\n".join([
        json.dumps({"event": "step_update", "step_update": {
            "step_index": "1", "step_type": "tool", "tool_name": "run_command",
            "tool_info": {"name": "run_command", "parameters": "{'CommandLine': 'pytest -q'}"},
        }}),
        json.dumps({"event": "step_update", "step_update": {
            "step_index": "2", "step_type": "agent_response", "text": "Inspecting hidden video frames.",
        }}),
    ]) + "\n")
    dig_stream = review.trace_digest(t_stream)
    assert "run_command" in dig_stream and "Inspecting hidden video frames." in dig_stream
    assert "no agent/claude-code.txt" not in dig_stream

    t_traj = tmp_path / "neon_traj_digest"
    (t_traj / "agent").mkdir(parents=True)
    (t_traj / "agent" / "trajectory.json").write_text(json.dumps({
        "steps": [
            {"source": "agent", "message": "Checking calibration residuals",
             "tool_calls": [{"function_name": "run_command", "arguments": {"CommandLine": "python3 solve.py"}}],
             "observation": {"results": [{"content": "blink_f1=0.72"}]}},
        ],
    }))
    dig_traj = review.trace_digest(t_traj)
    assert "Checking calibration residuals" in dig_traj and "python3 solve.py" in dig_traj and "blink_f1=0.72" in dig_traj


def test_round6_harbor_provider_exceptions_and_s9r_cohort_invalidation(tmp_path):
    """Round 6 & 7 P0 (Harbor provider/param exceptions -> infra) & P1 (S9R invalidates pass/drop on cohort change,
    manual_launch scopes stale check to current review round only)."""
    cfg = _frontier_cfg(frontier_order=["neon"], frontier_neon_runs=1, frontier_opus_runs=0)
    for exc_name in (
        "ApiError", "ApiRateLimitError", "ApiUsageLimitError", "ApiOverloadedError",
        "ApiInternalServerError", "ApiResponseStalledError", "ApiConnectionClosedError",
        "ApiProviderResourceNotFoundError", "AgentAuthenticationError", "ModelNotFoundError",
        "UnsupportedModelParametersError",
    ):
        t = tmp_path / f"exc_{exc_name}"
        (t / "agent").mkdir(parents=True)
        (t / "result.json").write_text(json.dumps({
            "verifier_result": {"rewards": {"reward": 0.0}},
            "exception_info": {"exception_type": exc_name, "exception_message": "provider failure"},
        }))
        res = calib.classify_trial(t, cfg["calib"]["neon_model"])
        assert res["outcome"] == "infra", f"{exc_name} must classify as infra, got {res}"
        assert calib.frontier_plan(_mk_runs(cfg, "neon", [res["outcome"]]), cfg) == ("run", "neon", 1)

    # Round 8 P1: explicit has_valid_reward=False ALWAYS classifies as infra (even if reward == 1.0)
    for rw in (0.0, 1.0):
        t_inv = tmp_path / f"invalid_reward_{int(rw)}"
        (t_inv / "agent").mkdir(parents=True)
        (t_inv / "result.json").write_text(json.dumps({
            "verifier_result": {"rewards": {"reward": rw}},
            "exception_info": {"exception_type": "CustomProviderError", "policy": {"has_valid_reward": False}},
        }))
        r_inv = calib.classify_trial(t_inv, cfg["calib"]["neon_model"])
        assert r_inv["outcome"] == "infra"
        assert calib.frontier_plan(_mk_runs(cfg, "neon", [r_inv["outcome"]]), cfg) == ("run", "neon", 1)

    # P1: S9R invalidates completed pass AND drop verdicts when frontier cohort changes
    cfg_r = load_config(None, {
        "run": {"root": str(tmp_path / "run_rev")},
        "calib": dict(policy="frontier", allow_submit=False, jobs_dir=str(tmp_path / "jobs_rev"),
                      frontier_order=["neon"], frontier_neon_runs=4, frontier_opus_runs=0),
        "package": dict(agent_hours=8, task_cpus=4, task_memory_mb=8192),
        "review": dict(enabled=True),
    })
    Pr = Pipeline(cfg_r, clients={})
    itr = Pr.store.item("doi-rev-cohort")
    pkg = itr.p("pkg")
    pkg.mkdir(parents=True)
    (pkg / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    sha = calib.pkg_sha(pkg)
    runs4 = _mk_runs(cfg_r, "neon", ["fail", "pass", "fail", "fail"], pkg_sha=sha, epoch=0)
    write_json(itr.p("calib", "runs.json"), runs4)
    old_cohort = calib.frontier_cohort_signature(runs4, cfg_r, "hard")
    itr.state.update(stage="S9R", status="active", calib_epoch=0, calib_label="hard", review_round=1)
    itr.save()
    # Pretend round 1 completed with a "drop" verdict for the old 4-run "hard" cohort
    r1_rec = dict(
        who="review", n=1, job_name="tbsgen-doi-rev-cohort-review1", state="finished", outcome="done",
        verdict="drop", pkg_sha=sha, calib_epoch=0, frontier_review_cohort=old_cohort,
    )
    write_json(itr.p("review", "runs.json"), [r1_rec])
    blocking_issue = [dict(id="i1", severity="blocking", category="core_invalid", fix_kind="fundamental",
                           title="core broken", evidence="repro failed", location="task")]
    v_drop = dict(
        verdict="drop", issues=blocking_issue, checklist={},
        label_assessment=dict(label="hard", trustworthy=True, reason="ok"), summary="drop",
        _normalized=dict(verdict="drop", issues=blocking_issue, checklist={},
                         label_assessment=dict(label="hard", trustworthy=True, reason="ok")),
        pkg_sha=sha, calib_epoch=0, round=1, job="tbsgen-doi-rev-cohort-review1",
        frontier_review_cohort=old_cohort,
    )
    write_json(itr.p("review", "r1", "tbsgen-doi-rev-cohort-review1.verdict.json"), v_drop)
    write_json(itr.p("review", "r1", "verdict.json"), v_drop)
    write_json(itr.p("review", "verdict.json"), dict(v_drop, verdict="pass", issues=[], _normalized=dict(
        verdict="pass", issues=[], checklist={}, label_assessment=dict(trustworthy=True))))
    # Lower frontier_neon_runs 4 -> 1: label becomes "frontier" (cohort [neon1])
    cfg_r["calib"]["frontier_neon_runs"] = 1
    assert stages_b._frontier_review_stale(Pr, itr, [r1_rec]) is True
    assert stages_b.review_gate(Pr, itr) == "frontier review does not match current decision/cohort"
    # Direct _route_review on stale drop MUST NOT drop — it bumps to fresh round 2!
    stages_b._route_review(Pr, itr, r1_rec, 1)
    itr.load()
    assert itr.state["stage"] == "S9R" and itr.state["status"] == "active"
    assert itr.state["calib_label"] == "frontier" and itr.state["review_round"] == 2

    # Same check via _s9r() with stale drop on same-label cohort change (4-run frontier -> 1-run frontier)
    itr2 = Pr.store.item("doi-rev-drop-s9r")
    pkg2 = itr2.p("pkg")
    pkg2.mkdir(parents=True)
    (pkg2 / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    sha2 = calib.pkg_sha(pkg2)
    cfg_r["calib"]["frontier_neon_runs"] = 4
    runs4f = _mk_runs(cfg_r, "neon", ["fail", "fail", "fail", "fail"], pkg_sha=sha2, epoch=0)
    write_json(itr2.p("calib", "runs.json"), runs4f)
    old_f_cohort = calib.frontier_cohort_signature(runs4f, cfg_r, "frontier")
    itr2.state.update(stage="S9R", status="active", calib_epoch=0, calib_label="frontier", review_round=1)
    itr2.save()
    r1_f = dict(
        who="review", n=1, job_name="tbsgen-doi-rev-drop-s9r-review1", state="finished", outcome="done",
        verdict="drop", pkg_sha=sha2, calib_epoch=0, frontier_review_cohort=old_f_cohort,
    )
    write_json(itr2.p("review", "runs.json"), [r1_f])
    v_f = dict(
        verdict="drop", issues=blocking_issue, checklist={},
        label_assessment=dict(label="frontier", trustworthy=True, reason="ok"), summary="drop",
        _normalized=dict(verdict="drop", issues=blocking_issue, checklist={},
                         label_assessment=dict(label="frontier", trustworthy=True, reason="ok")),
        pkg_sha=sha2, calib_epoch=0, round=1, job="tbsgen-doi-rev-drop-s9r-review1",
        frontier_review_cohort=old_f_cohort,
    )
    write_json(itr2.p("review", "r1", "tbsgen-doi-rev-drop-s9r-review1.verdict.json"), v_f)
    write_json(itr2.p("review", "r1", "verdict.json"), v_f)
    cfg_r["calib"]["frontier_neon_runs"] = 1
    stages_b.s9r(Pr, itr2)
    itr2.load()
    assert itr2.state["stage"] == "S9R" and itr2.state["status"] == "active" and itr2.state["review_round"] == 2

    # Round 7 P1-2: round 1 in review history MUST NOT block manual_launch of fresh round 2!
    new_cohort = calib.frontier_cohort_signature(runs4f, cfg_r, "frontier")
    r2_intent = dict(
        who="review", n=2, attempt=1, job_name="tbsgen-doi-rev-drop-s9r-review2", state="intent", outcome=None,
        pkg_sha=sha2, calib_epoch=0, frontier_review_cohort=new_cohort,
        job_dir=str(tmp_path / "jobs_rev" / "r2"), config=str(itr2.p("review", "r2.json")),
        review_contract_version=review.CURRENT_CONTRACT, remote_route=False,
    )
    write_json(itr2.p("review", "runs.json"), [r1_f, r2_intent])
    # Stale check scoped to round 2 is False; manual_launch reaches config validation without cancelling round 2!
    assert stages_b._frontier_review_stale(Pr, itr2, [r2_intent]) is False
    with pytest.raises(ValueError, match="prepared job config is missing"):
        stages_b.manual_launch(Pr, itr2, r2_intent["job_name"], 1)
    r2_after = [r for r in json.loads(itr2.p("review", "runs.json").read_text()) if r["n"] == 2][0]
    assert r2_after["state"] == "intent" and r2_after["outcome"] is None


def test_round3_n_attempts_frozen_seq_adoption_and_epoch_exactness(tmp_path):
    """Round 3 P0-1, P1-2, P2-1 regression tests."""
    # P0-1: n_attempts != 1 rejected by check_job_identity & bind_launch_task
    cfg = _frontier_cfg(neon_model="google/gemini-4-neon-xhigh", neon_agent="agy_oauth:AgyOAuth",
                        jobs_dir=str(tmp_path / "jobs"))
    item = tmp_path / "item"
    pkg = item / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    rec = calib.prepare(cfg, item, "neon", 1)
    conf_multi = json.loads(Path(rec["config"]).read_text())
    conf_multi["n_attempts"] = 2
    jd = tmp_path / "jobs" / rec["job_name"]
    jd.mkdir(parents=True)
    (jd / "config.json").write_text(json.dumps(conf_multi))
    with pytest.raises(ValueError, match="n_attempts == 1"):
        calib.check_job_identity(jd, rec)
    assert "n_attempts == 1" in (calib.bind_launch_task(cfg, item, rec, conf_multi) or "")
    # Explicit null / bool n_attempts is still rejected
    for bad in (None, True, 0):
        conf_bad = dict(conf_multi, n_attempts=bad)
        (jd / "config.json").write_text(json.dumps(conf_bad))
        with pytest.raises(ValueError, match="n_attempts == 1"):
            calib.check_job_identity(jd, rec)
    # Harbor serializes job_dir/config.json with exclude_defaults=True, omitting n_attempts when == 1
    conf_omitted = dict(conf_multi)
    conf_omitted.pop("n_attempts", None)
    (jd / "config.json").write_text(json.dumps(conf_omitted))
    calib.check_job_identity(jd, rec)

    # P1-2: frozen frontier -> sequential adopts started local frontier intent instead of stranding it
    cfg_seq = load_config(None, {
        "run": {"root": str(tmp_path / "run_seq")},
        "calib": dict(policy="sequential", allow_submit=False, jobs_dir=str(tmp_path / "jobs_seq")),
        "package": dict(agent_hours=8, task_cpus=4, task_memory_mb=8192),
    })
    Ps = Pipeline(cfg_seq, clients={})
    its = Ps.store.item("doi-seq-adopt")
    pkgs = its.p("pkg")
    pkgs.mkdir(parents=True)
    (pkgs / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    its.state.update(stage="S9", status="waiting", calib_epoch=0)
    its.save()
    started_jd = tmp_path / "jobs_seq" / "tbsgen-doi-seq-adopt-neon1"
    started_jd.mkdir(parents=True)
    started_rec = dict(
        who="neon", n=1, item="doi-seq-adopt", model="google/gemini-4-neon-xhigh",
        job_name="tbsgen-doi-seq-adopt-neon1", job_dir=str(started_jd), task=str(pkgs.resolve()),
        state="intent", outcome=None, policy="frontier", epoch=0, remote_route=False,
    )
    write_json(its.p("calib", "runs.json"), [started_rec])
    assert stages_b.reschedulable(cfg_seq, its, Ps) is True
    res = stages_b.poll_calibration(Ps, its)
    assert res is not None and res["action"] == "reconciled"
    adopted = json.loads(its.p("calib", "runs.json").read_text())[0]
    assert adopted["state"] == "launched"

    # P2-1: review note uses exact calib.identity_runs (missing epoch is NOT treated as epoch 0)
    cfg_r = _frontier_cfg(frontier_order=["neon"], frontier_neon_runs=1, frontier_opus_runs=0)
    ir = tmp_path / "doi-rev-epoch"
    (ir / "calib").mkdir(parents=True)
    (ir / "pkg").mkdir(parents=True)
    (ir / "pkg" / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    sha_r = calib.pkg_sha(ir / "pkg")
    write_json(ir / "thresholds.json", {"thresholds": {"acc": {"direction": ">=", "threshold": 0.9}}})
    r_missing_ep = _mk_runs(cfg_r, "neon", ["pass"], pkg_sha=sha_r)[0]
    r_missing_ep.pop("epoch")
    r_ep0 = _mk_runs(cfg_r, "neon", ["fail"], pkg_sha=sha_r, epoch=0)[0]
    r_ep0["n"] = 2
    write_json(ir / "calib" / "runs.json", [r_missing_ep, r_ep0])
    prompt = review.instruction(cfg_r, ir, {"calib_label": "frontier", "calib_epoch": 0}, 1,
                                {"suspected_scopes": [], "digests": []})
    assert "Neon: 0/1 passed (no timeouts)" in prompt
    assert "1/1" not in prompt


def test_round2_verifier_config_check_disabled_infra_target_reduction_and_migrations(tmp_path):
    """Round 2 P0-1, P1-2, P1-3, P1-4, P1-5, P2-1 regression tests."""
    # P0-1: check_job_identity & bind_launch_task reject mismatched Harbor agent or reasoning_effort
    cfg = _frontier_cfg(
        neon_model="google/gemini-4-neon-xhigh",
        neon_agent="agy_oauth:AgyOAuth",
        neon_effort=None,
        jobs_dir=str(tmp_path / "jobs"),
    )
    item = tmp_path / "item"
    pkg = item / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    rec = calib.prepare(cfg, item, "neon", 1)

    jd = tmp_path / "jobs" / rec["job_name"]
    jd.mkdir(parents=True)
    # Tampered agent import_path & effort
    bad_conf = json.loads(Path(rec["config"]).read_text())
    bad_conf["agents"][0]["import_path"] = "other:Agent"
    bad_conf["agents"][0]["kwargs"] = {"reasoning_effort": "low"}
    (jd / "config.json").write_text(json.dumps(bad_conf))
    with pytest.raises(ValueError, match="verifier identity mismatch"):
        calib.check_job_identity(jd, rec)
    assert "verifier identity mismatch" in (calib.bind_launch_task(cfg, item, rec, bad_conf) or "")

    # P1-3: disabled teacher infra failures MUST NOT park active Neon stage
    cfg_neon_only = _frontier_cfg(frontier_order=["neon", "teacher"], frontier_neon_runs=1, frontier_opus_runs=0,
                                  infra_retries=1)
    dead_tea = _mk_runs(cfg_neon_only, "teacher", ["infra"], wave=1) + _mk_runs(cfg_neon_only, "teacher", ["infra"], wave=2)
    assert calib.frontier_plan(dead_tea, cfg_neon_only) == ("run", "neon", 1)

    # P1-4: target reduced from 2 -> 1 while attempt #1 is pending and attempt #2 passed MUST wait for #1
    cfg_t1 = _frontier_cfg(frontier_order=["neon"], frontier_neon_runs=1, frontier_opus_runs=0)
    runs_order = _mk_runs(cfg_t1, "neon", [None, "pass"])
    assert calib.frontier_plan(runs_order, cfg_t1) == ("wait", None, 0)
    # If #1 fails -> frontier; if #1 passes -> neon_easy
    assert calib.frontier_plan(_mk_runs(cfg_t1, "neon", ["fail", "pass"]), cfg_t1) == ("label", "frontier", 0)
    assert calib.frontier_plan(_mk_runs(cfg_t1, "neon", ["pass", None]), cfg_t1) == ("label", "neon_easy", 0)

    # P1-2: frozen migration (model change + DS4 glm intent) cancels obsolete intent AND reschedulable=True prepares replacement
    cfg_mig = load_config(None, {
        "run": {"root": str(tmp_path / "run_mig")},
        "calib": dict(policy="frontier", allow_submit=False, jobs_dir=str(tmp_path / "jobs_mig"),
                      neon_model="google/gemini-old", frontier_order=["neon"], frontier_neon_runs=1, frontier_opus_runs=0),
        "package": dict(agent_hours=8, task_cpus=4, task_memory_mb=8192),
    })
    Pm = Pipeline(cfg_mig, clients={})
    itm = Pm.store.item("doi-mig")
    pkgm = itm.p("pkg")
    pkgm.mkdir(parents=True)
    (pkgm / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    itm.state.update(stage="S9", status="active", calib_epoch=0)
    itm.save()
    stages_b.s9(Pm, itm)
    # Also inject a stale unstarted DS4 glm intent
    cur_r = json.loads(itm.p("calib", "runs.json").read_text())
    cur_r.append(dict(who="glm", n=1, model="deepseek", job_name="tbsgen-doi-mig-glm1",
                      job_dir=str(tmp_path / "jobs_mig" / "glm1"), state="intent", outcome=None,
                      policy="ds4", remote_route=False))
    write_json(itm.p("calib", "runs.json"), cur_r)
    # Switch neon_model while allow_submit stays False
    cfg_mig["calib"]["neon_model"] = "google/gemini-4-neon-xhigh"
    stages_b.poll_calibration(Pm, itm)
    itm.load()
    assert stages_b.reschedulable(cfg_mig, itm, Pm) is True
    # Stepping S9 prepares the replacement manual command without submitting, then reschedulable becomes False
    itm.state["status"] = "active"
    itm.save()
    stages_b.s9(Pm, itm)
    itm.load()
    runs_after = json.loads(itm.p("calib", "runs.json").read_text())
    live_intents = [r for r in runs_after if r.get("outcome") is None]
    assert len(live_intents) == 1 and live_intents[0]["model"] == "google/gemini-4-neon-xhigh"
    assert stages_b.reschedulable(cfg_mig, itm, Pm) is False

    # P1-5: switching from frontier -> sequential cancels obsolete Neon intent instead of launching it
    cfg_seq = load_config(None, {
        "run": {"root": str(tmp_path / "run_mig")},
        "calib": dict(policy="sequential", allow_submit=False, jobs_dir=str(tmp_path / "jobs_mig")),
        "package": dict(agent_hours=8, task_cpus=4, task_memory_mb=8192),
    })
    Ps = Pipeline(cfg_seq, clients={})
    its = Ps.store.item("doi-mig")
    assert len(stages_b._obsolete_policy_intents(Ps, runs_after)) == 1
    with pytest.raises(ValueError, match="not the current open attempt|not a current sequential attempt"):
        stages_b.manual_launch(Ps, its, live_intents[0]["job_name"], live_intents[0]["n"])
    its.state["status"] = "active"
    its.save()
    stages_b.s9(Ps, its)
    seq_runs = json.loads(its.p("calib", "runs.json").read_text())
    assert [r for r in seq_runs if r.get("outcome") is None][0]["who"] == "glm"

    # P2-1: review note uses exact counted cohort (Neon-only target 1 with [Neon fail, Neon pass, teacher pass])
    cfg_r = _frontier_cfg(frontier_order=["neon"], frontier_neon_runs=1, frontier_opus_runs=0)
    ir = tmp_path / "doi-rev-exact"
    (ir / "calib").mkdir(parents=True)
    (ir / "pkg").mkdir(parents=True)
    (ir / "pkg" / "task.toml").write_text('[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n')
    sha_r = calib.pkg_sha(ir / "pkg")
    write_json(ir / "thresholds.json", {"thresholds": {"acc": {"direction": ">=", "threshold": 0.9}}})
    mixed = (_mk_runs(cfg_r, "neon", ["fail", "pass"], pkg_sha=sha_r)
             + _mk_runs(cfg_r, "teacher", ["pass"], pkg_sha=sha_r))
    write_json(ir / "calib" / "runs.json", mixed)
    prompt = review.instruction(cfg_r, ir, {"calib_label": "frontier", "calib_epoch": 0}, 1,
                                {"suspected_scopes": [], "digests": []})
    assert "Neon: 0/1 passed (no timeouts)" in prompt
    assert "0/2" not in prompt and "teacher:" not in prompt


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
