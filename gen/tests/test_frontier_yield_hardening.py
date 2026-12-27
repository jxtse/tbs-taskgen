"""Tests for PR #104: near-zero threshold headroom, S5G difficulty-design / S6I build repair,
and opt-in frontier hardening on neon_easy / opus_easy."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tbsgen import calib, difficulty, stages_a, stages_b, taskimage
from tbsgen.budget import Ledger
from tbsgen.config import load_config
from tbsgen.models import FakeClient
from tbsgen.pipeline import Pipeline
from tbsgen.spec import set_thresholds
from tbsgen.state import read_json, write_json


# ------------------------------------------------------------------ #1: near-zero non-separating threshold headroom
def test_near_zero_ref_headroom_prevents_clamped_floor_false_hard():
    """Reproduces doi-17a82f1b9cb30398: measure.py floors relerr at 1e-6, ref==mid==1e-6, naive>>1e-3."""
    cfg = load_config()
    spec = {
        "metrics": [
            {"name": "public_summary_max_relerr", "direction": "<="},
            {"name": "public_threshold_max_relerr", "direction": "<="},
            {"name": "hidden_summary_max_relerr", "direction": "<="},
        ]
    }
    meas = {
        "ref": {"0": {"public_summary_max_relerr": 1e-6, "public_threshold_max_relerr": 1e-6,
                      "hidden_summary_max_relerr": 1e-6}},
        "mid": {"0": {"public_summary_max_relerr": 1e-6, "public_threshold_max_relerr": 1e-6,
                      "hidden_summary_max_relerr": 1.0}},
        "naive": {"0": {"public_summary_max_relerr": 19.705, "public_threshold_max_relerr": 0.0681,
                        "hidden_summary_max_relerr": 26.58}},
    }
    th = set_thresholds(spec, meas, cfg)["thresholds"]
    pub_sum = th["public_summary_max_relerr"]["threshold"]
    pub_thr = th["public_threshold_max_relerr"]["threshold"]
    hid_sum = th["hidden_summary_max_relerr"]["threshold"]
    # Widened to geometric midpoint (~0.0045 and ~0.00027), NOT stuck at 1.6e-6
    assert 0.001 < pub_sum < 0.01
    assert 1e-4 < pub_thr < 1e-3
    assert pub_sum < 19.705 and pub_thr < 0.0681
    # Independent float implementation at 4.57e-6 easily passes!
    assert 4.57175e-6 <= pub_sum
    # Separating metric unchanged (~0.0011)
    assert hid_sum == pytest.approx(0.0011, rel=0.1)


def test_near_zero_ref_headroom_guards_small_scale_resource_and_disable():
    spec = {
        "metrics": [
            {"name": "small_phys_err", "direction": "<="},
            {"name": "hidden_runtime_sec", "direction": "<=", "kind": "time"},
        ]
    }
    meas = {
        "ref": {"0": {"small_phys_err": 1e-5, "hidden_runtime_sec": 1e-5}},
        "mid": {"0": {"small_phys_err": 1e-5, "hidden_runtime_sec": 1e-5}},
        "naive": {"0": {"small_phys_err": 3e-5, "hidden_runtime_sec": 10.0}},
    }
    th = set_thresholds(spec, meas, load_config())["thresholds"]
    # Small genuine scale (naive only 3x worse and < 1e-3): stays tight (1.5e-5 -> 1.6e-5)
    assert th["small_phys_err"]["threshold"] <= 2e-5
    # Resource metric is never widened by near-zero error floor logic
    assert th["hidden_runtime_sec"]["threshold"] == pytest.approx(3e-5, rel=0.1)

    # Disabling via near_zero_ref_headroom_max=0 restores old 1.6e-6 behavior
    cfg0 = load_config(None, {"thresholds": {"near_zero_ref_headroom_max": 0}})
    spec2 = {"metrics": [{"name": "pub_err", "direction": "<="}]}
    meas2 = {"ref": {"0": {"pub_err": 1e-6}}, "mid": {"0": {"pub_err": 1e-6}}, "naive": {"0": {"pub_err": 10.0}}}
    assert set_thresholds(spec2, meas2, cfg0)["thresholds"]["pub_err"]["threshold"] == pytest.approx(1.6e-6, rel=0.1)

    with pytest.raises(ValueError, match="near_zero_ref_headroom_max"):
        load_config(None, {"thresholds": {"near_zero_ref_headroom_max": -1}})
    with pytest.raises(ValueError, match="near_zero_ref_headroom_max"):
        load_config(None, {"thresholds": {"near_zero_ref_headroom_max": True}})


# ------------------------------------------------------------------ #2: S5G difficulty_design_repair & S6I build repair
def test_s5g_difficulty_design_repair_fixes_invalid_schema(tmp_path):
    prof_path = tmp_path / "frontier.md"
    prof_path.write_text(
        "---\nprofile_id: frontier-test-v1\npreferred: [FRW01]\n---\n"
        "## FRW01 Coupled estimation\n- Lever: joint solve\n"
    )
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "code": {"difficulty_design_repair": True},
        "difficulty": {"profile_path": str(prof_path)},
    })
    prof = difficulty.load_profile(cfg)
    spec = {"metrics": [{"name": "hidden_mae", "direction": "<="}]}
    bad_design = {"profile": "frontier-test-v1", "levers": [{"weakness_id": None}]}
    derrs = difficulty.validate_design(bad_design, prof, spec, 0)
    assert derrs

    fixed = {
        "profile": "frontier-test-v1",
        "levers": [{
            "weakness_id": "FRW01",
            "lever": "Joint latent-parameter estimation",
            "paper_evidence": "Section 3 Eq. 4",
            "code_evidence": "solver.py:42",
            "why_naive_fails": "Ignores coupling",
            "why_mid_fails": "Sequential fit drifts",
            "reference_handles": "Joint EM update",
            "metrics": ["hidden_mae"],
        }],
        "artificial_difficulty_check": "Grounded in Eq. 4 with clean tolerances.",
    }
    ledger = Ledger(tmp_path / "run" / "ledger.sqlite", cfg)
    fake = FakeClient(ledger, cfg, [{"stage": "S5G", "text": json.dumps(fixed)}])
    P = Pipeline(cfg, clients={"teacher": fake})
    it = P.store.item("doi-diff-fix")
    it.state.update(stage="S5G", status="active")
    it.save()
    trial = tmp_path / "trial"
    out = trial / "output"
    (out / "_spec").mkdir(parents=True)
    (out / "task").mkdir(parents=True)
    (out / "_spec" / "difficulty_design.json").write_text(json.dumps(bad_design))
    (out / "task" / "instruction.md").write_text("Solve joint system.")
    (out / "report.md").write_text("Coupled solver report.")
    rec = {"job_name": "tbsgen-doi-diff-fix-s5g1", "trial": str(trial)}

    res = stages_a._repair_difficulty_design(P, it, bad_design, derrs, prof, spec, 0, out, rec)
    assert res is not None
    repaired_design, new_errs = res
    assert new_errs == []
    assert repaired_design["levers"][0]["weakness_id"] == "FRW01"
    receipt = read_json(it.p("S5G_difficulty_repair.json"))
    assert receipt["ok"] is True
    assert len(fake.log) == 1

    # Re-calling with same identity replays cached receipt without a second model call
    res2 = stages_a._repair_difficulty_design(P, it, bad_design, derrs, prof, spec, 0, out, rec)
    assert res2 is not None and len(fake.log) == 1


def test_s6i_dockerfile_build_repair_rescues_before_reauthor_and_falls_back(tmp_path, monkeypatch):
    fixed_reply = (
        "=== FILE: task/environment/Dockerfile ===\n"
        "FROM python:3.11.11-slim-bookworm\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0=2.74.6-2+deb12u5 "
        "&& rm -rf /var/lib/apt/lists/*\n"
        "RUN pip install --no-cache-dir pyopenms==3.2.0\n"
        "=== END ===\n"
    )
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "taskimage": {"enabled": True},
        "code": {"dockerfile_build_repair": True, "authoring_max_jobs": 2},
    })
    ledger = Ledger(tmp_path / "run" / "ledger.sqlite", cfg)
    fake = FakeClient(ledger, cfg, [{"stage": "S8", "text": fixed_reply}])
    P = Pipeline(cfg, clients={"teacher": fake})
    it = P.store.item("doi-build-fix")
    # Only 1 S5G job used so _can_reauthor() is True — build repair must STILL rescue before re-authoring!
    it.state.update(stage="S6I", status="active", attempts={"S5G:job": 1})
    env = it.p("task", "environment")
    env.mkdir(parents=True)
    (env / "Dockerfile").write_text("FROM python:3.11.11-slim-bookworm\nRUN pip install --no-cache-dir pyopenms==3.2.0\n")
    write_json(it.p("_spec", "spec.json"), {"image": {"base": "python:3.11.11-slim-bookworm", "packages": ["pyopenms"], "notes": "py"}})
    write_json(it.p("_spec", "author_code.json"), {"pin": "abc"})
    it.save()

    build_err = dict(ok=False, failed_gate="built", error="ImportError: libgthread-2.0.so.0: cannot open shared object file",
                     gates={"resolve_base": True, "lint": True, "built": False}, base="python:3.11.11-slim-bookworm",
                     image_tag="tbsgen-task:test")
    monkeypatch.setattr(taskimage, "build", lambda *a, **k: build_err)
    stages_a.s6i(P, it)
    it.load()
    assert it.state["stage"] == "S6I" and it.state["status"] == "active"
    assert it.state["dockerfile_build_repaired"] is True
    assert not it.state.get("image_retry_used")
    assert "libglib2.0-0" in (env / "Dockerfile").read_text()
    assert read_json(it.p("S6I_build_repair.json"))["ok"] is True
    assert len(fake.log) == 1

    # If rebuild STILL fails after build repair, cleanly falls through to _image_failure -> S5G re-author
    stages_a.s6i(P, it)
    it.load()
    assert it.state["stage"] == "S5G" and it.state["image_retry_used"] is True
    assert len(fake.log) == 1


# ------------------------------------------------------------------ #3: Neon final message + frontier hardening loop
def test_difficulty_final_message_supports_neon_trajectory_and_stream(tmp_path):
    trial = tmp_path / "pkg__neon1"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / "trajectory.json").write_text(json.dumps({
        "steps": [
            {"source": "user", "message": "Solve task"},
            {"source": "agent", "message": "Exploring data..."},
            {"source": "agent", "message": "Implemented coupled EM solver and verified all metrics."},
        ]
    }))
    assert "Implemented coupled EM solver" in difficulty._final_message(trial)

    # Fallback to antigravity-stream.jsonl when trajectory.json is absent
    (trial / "agent" / "trajectory.json").unlink()
    (trial / "agent" / "antigravity-stream.jsonl").write_text(
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "Stream final summary."}}) + "\n"
    )
    assert difficulty._final_message(trial) == "Stream final summary."


def _setup_frontier_item(tmp_path, *, harden_easy=True, max_rounds=1):
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "calib": {
            "policy": "frontier",
            "allow_submit": False,
            "neon_model": "google/gemini-4-neon-xhigh",
            "neon_agent": "agy_oauth:AgyOAuth",
            "frontier_neon_runs": 1,
            "frontier_opus_runs": 4,
            "frontier_harden_easy": harden_easy,
            "jobs_dir": str(tmp_path / "jobs"),
        },
        "difficulty": {"harden": True, "harden_max_rounds": max_rounds},
        "package": {"agent_hours": 8, "task_cpus": 4, "task_memory_mb": 8192},
        "review": {"enabled": False},
    })
    P = Pipeline(cfg, clients={})
    it = P.store.item("doi-fr-harden")
    it.state.update(stage="S9", status="active", calib_epoch=0)
    (it.p("pkg")).mkdir(parents=True, exist_ok=True)
    (it.p("pkg", "task.toml")).write_text("[agent]\ntimeout_sec = 28800\n[environment]\ncpus = 4\nmemory_mb = 8192\n")
    (it.p("task")).mkdir(parents=True, exist_ok=True)
    (it.p("task", "instruction.md")).write_text("Task statement")
    write_json(it.p("_spec", "author_code.json"), {"pin": "abc"})
    write_json(it.p("thresholds.json"), {"thresholds": {"hidden_mae": {"threshold": 0.1, "direction": "<="}}})
    it.save()
    return cfg, P, it


def _neon_pass_run(tmp_path, it, cfg, job_name="tbsgen-doi-fr-harden-neon1"):
    jd = tmp_path / "jobs" / job_name
    trial = jd / "pkg__abc"
    (trial / "agent").mkdir(parents=True, exist_ok=True)
    (trial / "verifier").mkdir(parents=True, exist_ok=True)
    (trial / "agent" / "trajectory.json").write_text(json.dumps({
        "steps": [{"source": "agent", "message": "Used standard least squares and passed cleanly."}]
    }))
    (trial / "verifier" / "metrics.jsonl").write_text(json.dumps({"name": "hidden_mae", "value": 0.02}) + "\n")
    return {
        "who": "neon", "n": 1, "item": it.item_id, "model": "google/gemini-4-neon-xhigh",
        "job_name": job_name, "state": "launched", "outcome": "pass", "result_type": "pass",
        "minutes": 20.5, "cost_usd": None, "epoch": int(it.state.get("calib_epoch", 0)),
        "policy": "frontier", "pkg_sha": calib.pkg_sha(it.p("pkg")),
        "limits": {"agent_sec": 28800.0, "cpus": 4, "memory_mb": 8192},
        "verifier_identity": {"model": "google/gemini-4-neon-xhigh", "agent": "agy_oauth:AgyOAuth", "effort": None},
        "job_dir": str(jd), "trial": {"trial": "pkg__abc", "job_dir": str(jd), "minutes": 20.5},
    }


def test_frontier_neon_easy_triggers_hardening_then_drops_when_exhausted(tmp_path):
    cfg, P, it = _setup_frontier_item(tmp_path, harden_easy=True, max_rounds=1)
    run1 = _neon_pass_run(tmp_path, it, cfg)
    write_json(it.p("calib", "runs.json"), [run1])

    stages_b.s9(P, it)
    it.load()
    # Entered hardening round 1 back at S5G with Neon's feedback staged!
    assert it.state["stage"] == "S5G" and it.state["status"] == "active"
    assert it.state["harden_round"] == 1 and it.state["harden_active"] is True
    assert it.state["calib_epoch"] == 1
    fb = read_json(it.p("harden", "round-1", "feedback.json"))
    assert "standard least squares" in fb["student_final_message"]
    assert fb["metric_margins"][0]["metric"] == "hidden_mae"
    assert (it.p("harden", "round-1", "prev", "DONE")).exists()

    # Simulate round 1 returning to S9 and Neon passing AGAIN -> rounds exhausted -> dropped as neon_easy
    it.state.update(stage="S9", status="active")
    it.save()
    run2 = _neon_pass_run(tmp_path, it, cfg, job_name="tbsgen-doi-fr-harden-neon2")
    write_json(it.p("calib", "runs.json"), [run2])
    stages_b.s9(P, it)
    it.load()
    assert it.state["stage"] == "S9" and it.state["status"] == "dropped"
    assert it.state["calib_label"] == "neon_easy"


def test_frontier_harden_revert_restores_previous_version_and_drops(tmp_path):
    cfg, P, it = _setup_frontier_item(tmp_path, harden_easy=True, max_rounds=1)
    write_json(it.p("calib", "runs.json"), [_neon_pass_run(tmp_path, it, cfg)])
    stages_b.s9(P, it)
    it.load()
    assert it.state["stage"] == "S5G" and it.state["harden_active"] is True

    # Hardening round 1 drops in S5G (non-infra budget stop) -> harden_needs_step triggers revert -> S9 -> drop
    it.finish("dropped", "s5g_budget_exhausted")
    it.load()
    assert stages_b.harden_needs_step(it, cfg) is True
    stages_b.harden_step(P, it)
    it.load()
    assert it.state["stage"] == "S9" and it.state["status"] == "active"
    assert it.state.get("harden_exhausted") is True
    stages_b.s9(P, it)
    it.load()
    assert it.state["status"] == "dropped" and it.state["calib_label"] == "neon_easy"


def test_frontier_fast_overlay_config_loads_new_flags():
    overlay = Path(__file__).resolve().parents[1] / "configs" / "tbs-prod-frontier-fast.toml"
    cfg = load_config(overlay)
    assert cfg["code"]["authoring_timeout_s"] == 12600
    assert cfg["code"]["difficulty_design_repair"] is True
    assert cfg["code"]["dockerfile_build_repair"] is True
    assert cfg["thresholds"]["near_zero_ref_headroom_max"] == pytest.approx(1e-4)
    assert cfg["calib"]["frontier_harden_easy"] is True
    assert cfg["difficulty"]["harden"] is True and cfg["difficulty"]["harden_max_rounds"] == 1


def test_codex_round1_regressions(tmp_path):
    """Regressions for all 5 Codex Round 1 P1 findings."""
    import math
    # P1-5: frac=1.0 or nextafter(1.0, 0) must NOT widen threshold to admit naive
    for frac in (1.0, math.nextafter(1.0, 0.0)):
        cfg = load_config(None, {"thresholds": {"frac": frac}})
        spec = {"metrics": [{"name": "x", "direction": "<="}]}
        meas = {"ref": {"0": {"x": 1e-4}}, "mid": {"0": {"x": 1e-4}}, "naive": {"0": {"x": 1e-2}}}
        t = set_thresholds(spec, meas, cfg)["thresholds"]["x"]
        assert t["threshold"] < 1e-2

    # P1-4: symlinked trial dir is rejected by _trial_dir and _inside_trial
    ext = tmp_path / "external_trial"
    (ext / "agent").mkdir(parents=True)
    (ext / "agent" / "trajectory.json").write_text(json.dumps({"steps": [{"source": "agent", "message": "LEAK"}]}))
    (ext / "result.json").write_text("{}")
    jd = tmp_path / "job"
    jd.mkdir()
    link = jd / "pkg__sym"
    link.symlink_to(ext, target_is_directory=True)
    assert difficulty._trial_dir({"job_dir": str(jd), "trial": {"trial": "pkg__sym"}}) is None
    assert difficulty._inside_trial(link, link / "agent" / "trajectory.json") is False

    # P1-3: symlinked task/environment is rejected by _install_build_candidate before overwriting external file
    ext_env = tmp_path / "ext_env"
    ext_env.mkdir()
    (ext_env / "Dockerfile").write_text("FROM python:3.11-slim\n")
    cfg_r = load_config(None, {"run": {"root": str(tmp_path / "run_sym")}, "code": {"dockerfile_build_repair": True}})
    Pr = Pipeline(cfg_r, clients={})
    it = Pr.store.item("doi-sym")
    it.p("task").mkdir(parents=True, exist_ok=True)
    (it.p("task") / "environment").symlink_to(ext_env, target_is_directory=True)
    write_json(it.p("_spec", "spec.json"), {"image": {"base": "python:3.11-slim"}})
    rp = it.p("S6I_build_repair-abc.json")
    write_json(rp, {"state": "response", "attempt_key": "abc", "files": {"task/environment/Dockerfile": {"before": "x", "after": "y", "body": "PWN"}}, "receipt": {"files": [], "usd": 0.01}})
    with pytest.raises(stages_a.RepairUnavailable, match="symlink"):
        stages_a._install_build_candidate(Pr, it, rp, read_json(rp))
    assert (ext_env / "Dockerfile").read_text() == "FROM python:3.11-slim\n"

    # P1-1: harden_revert re-binds rescored_epoch alongside epoch so rescored passes stay valid
    cfg_f, Pf, itf = _setup_frontier_item(tmp_path / "f1", harden_easy=True, max_rounds=1)
    run_res = _neon_pass_run(tmp_path / "f1", itf, cfg_f)
    run_res["pkg_sha"] = "old_sha_before_rescore"
    run_res["rescored_pkg_sha"] = calib.pkg_sha(itf.p("pkg"))
    run_res["rescored_epoch"] = 0
    write_json(itf.p("calib", "runs.json"), [run_res])
    stages_b.s9(Pf, itf)
    itf.load()
    assert itf.state["stage"] == "S5G" and itf.state["harden_active"] is True
    itf.finish("dropped", "s5g_budget_exhausted")
    stages_b.harden_step(Pf, itf)
    itf.load()
    restored = read_json(itf.p("calib", "runs.json"))
    assert restored[0]["rescored_epoch"] == itf.state["calib_epoch"]
    stages_b.s9(Pf, itf)
    itf.load()
    assert itf.state["status"] == "dropped" and itf.state["calib_label"] == "neon_easy"

    # P1-2: optional repair respects fallback_job=(s5g_model, 1.0) so it never starves fallback S5G re-author
    prof_path = tmp_path / "p_fb.md"
    prof_path.write_text("---\nprofile_id: fb-v1\n---\n## FB01 Test\n")
    cfg_b = load_config(None, {
        "run": {"root": str(tmp_path / "run_fb")},
        "code": {"difficulty_design_repair": True, "authoring_max_jobs": 2},
        "difficulty": {"profile_path": str(prof_path)},
        "budget": {"item_usd_cap": 1.05, "item_usd_cap_stages": ["S5G", "S8"]},
    })
    led = Ledger(tmp_path / "run_fb" / "ledger.sqlite", cfg_b)
    seen_fb = []
    class RealishClient(FakeClient):
        real = True
        name = "claude-opus-5-5"
        def _api_key(self): return "k"
        def _repair_estimate(self, *a, **k): return 0.10
        def chat(self, *a, **k):
            seen_fb.append(k.get("fallback_job"))
            return super().chat(*a, **k)
    Pb = Pipeline(cfg_b, clients={"teacher": RealishClient(led, cfg_b, [{"stage": "S5G", "text": "{}"}])})
    itb = Pb.store.item("doi-fb")
    itb.state.update(stage="S5G", status="active", attempts={"S5G:job": 1})
    itb.save()
    out = tmp_path / "fb_trial" / "output"
    (out / "_spec").mkdir(parents=True)
    (out / "task").mkdir(parents=True)
    (out / "_spec" / "difficulty_design.json").write_text("{}")
    with pytest.raises(stages_a.RepairUnavailable):
        stages_a._repair_difficulty_design(
            Pb, itb, {}, ["profile must be 'fb-v1'"], difficulty.load_profile(cfg_b),
            {"metrics": [{"name": "m", "direction": "<="}]}, 0, out,
            {"job_name": "j1", "trial": str(tmp_path / "fb_trial")},
        )
    assert seen_fb and seen_fb[0][1] == 1.0


def test_codex_round2_regressions(tmp_path):
    """Regressions for all 4 Codex Round 2 P1 findings."""
    # R2-1: near-zero widening MUST NOT admit nop (empty-output) value
    spec = {"metrics": [
        {"name": "public_a", "direction": "<="}, {"name": "hidden_a", "direction": "<="},
        {"name": "public_b", "direction": "<="}, {"name": "hidden_b", "direction": "<="},
    ]}
    meas = {
        "ref": {"0": {"public_a": 0.01, "hidden_a": 0.01, "public_b": 1e-6, "hidden_b": 1e-6}},
        "mid": {"0": {"public_a": 0.25, "hidden_a": 0.25, "public_b": 1e-6, "hidden_b": 1e-6}},
        "naive": {"0": {"public_a": 1.0, "hidden_a": 1.0, "public_b": 4e6, "hidden_b": 4e6}},
        "nop": {"0": {"public_a": 1.0, "hidden_a": 1.0, "public_b": 1.0, "hidden_b": 1.0}},
    }
    th = set_thresholds(spec, meas, load_config())["thresholds"]
    assert th["public_b"]["threshold"] < 1.0
    assert th["hidden_b"]["threshold"] < 1.0

    # R2-2: fallback_job reserves full S5G fallback estimate ($14) against run_usd_total=20
    prof_path = tmp_path / "p_r2.md"
    prof_path.write_text("---\nprofile_id: r2-v1\n---\n## R201 Test\n")
    cfg_r2 = load_config(None, {
        "run": {"root": str(tmp_path / "run_r2")},
        "code": {"difficulty_design_repair": True, "authoring_max_jobs": 2, "authoring_max_usd": 20.0, "authoring_est_usd": 15.0},
        "difficulty": {"profile_path": str(prof_path)},
        "budget": {"daily_usd_total": 100.0, "run_usd_total": 20.0, "item_usd_cap": None},
    })
    led2 = Ledger(tmp_path / "run_r2" / "ledger.sqlite", cfg_r2)
    cid = led2.reserve("claude-opus-5-5", "S5G", "doi-r2", True, "s1", est_usd=6.0)
    led2.settle(cid, 6.0)
    class RealishClient2(FakeClient):
        real = True
        name = "claude-opus-5-5"
        def _api_key(self): return "k"
        def _repair_estimate(self, *a, **k): return 0.10
    P2 = Pipeline(cfg_r2, clients={"teacher": RealishClient2(led2, cfg_r2, [{"stage": "S5G", "text": "{}"}])})
    it2 = P2.store.item("doi-r2")
    it2.state.update(stage="S5G", status="active", attempts={"S5G:job": 1})
    write_json(it2.p("S5G", "spent.json"), {"j1": {"usd": 6.0, "sec": 1000.0}})
    it2.save()
    fb_res = stages_a._s5g_fallback_reservation(P2, it2)
    assert fb_res is not None and fb_res[1] == pytest.approx(14.0)
    out2 = tmp_path / "r2_trial" / "output"
    (out2 / "_spec").mkdir(parents=True)
    (out2 / "task").mkdir(parents=True)
    (out2 / "_spec" / "difficulty_design.json").write_text("{}")
    with pytest.raises(stages_a.RepairUnavailable):
        stages_a._repair_difficulty_design(
            P2, it2, {}, ["profile must be 'r2-v1'"], difficulty.load_profile(cfg_r2),
            {"metrics": [{"name": "m", "direction": "<="}]}, 0, out2,
            {"job_name": "j1", "trial": str(tmp_path / "r2_trial")},
        )

    # R2-3: stale sequential variant harden_pending is NOT executed under frontier (and ignored when harden=false)
    cfg_f, Pf, itf = _setup_frontier_item(tmp_path / "r2_3", harden_easy=True, max_rounds=1)
    cfg_f["difficulty"]["harden"] = False
    itf.state["harden_pending"] = {"kind": "variant", "round": 1, "epoch": 0, "trigger": "glm2", "base": {"jobs": 1, "sec": 100, "usd": 6, "round": 1}}
    itf.save()
    assert stages_b.harden_needs_step(itf, cfg_f) is False

    # R2-4: harden_cmd refuses when a review run in review/runs.json is still live
    cfg_f4, Pf4, itf4 = _setup_frontier_item(tmp_path / "r2_4", harden_easy=True, max_rounds=1)
    itf4.state.update(stage="S9R", status="waiting", calib_label="hard", review_round=1)
    itf4.save()
    write_json(itf4.p("calib", "runs.json"), [_neon_pass_run(tmp_path / "r2_4", itf4, cfg_f4)])
    write_json(itf4.p("review", "runs.json"), [{"n": 1, "job_name": "rev1", "state": "launched", "outcome": None}])
    with pytest.raises(ValueError, match="review run is still pending"):
        stages_b.harden_cmd(Pf4, itf4, "manual")


def test_codex_round3_regressions(tmp_path):
    """Regressions for Codex Round 3 findings (mixed-seed nop, cap_left>s5g_left, sequential vs manual frontier
    harden_pending, and symlinked temp file in _install_build_candidate)."""
    # R3-1: mixed-seed nop={0: 1.0, 1: 0.0} still bounds widening below 1.0
    spec = {"metrics": [{"name": "pub_b", "direction": "<="}]}
    meas = {
        "ref": {"0": {"pub_b": 1e-6}, "1": {"pub_b": 1e-6}},
        "mid": {"0": {"pub_b": 1e-6}, "1": {"pub_b": 1e-6}},
        "naive": {"0": {"pub_b": 4e6}, "1": {"pub_b": 4e6}},
        "nop": {"0": {"pub_b": 1.0}, "1": {"pub_b": 0.0}},
    }
    assert set_thresholds(spec, meas, load_config())["thresholds"]["pub_b"]["threshold"] < 1.0

    # R3-2: item_usd_cap=30, spent=4, authoring_max_usd=20, authoring_est_usd=15 -> _agent_stage reserves $16
    cfg_c = load_config(None, {
        "run": {"root": str(tmp_path / "run_r3")},
        "code": {"authoring_max_jobs": 2, "authoring_max_usd": 20.0, "authoring_est_usd": 15.0},
        "budget": {"daily_usd_total": 100.0, "run_usd_total": 20.0, "item_usd_cap": 30.0, "item_usd_cap_stages": ["S5G", "S8"]},
    })
    led = Ledger(tmp_path / "run_r3" / "ledger.sqlite", cfg_c)
    cid = led.reserve("claude-opus-5-5", "S5G", "doi-r3", True, "s1", est_usd=4.0)
    led.settle(cid, 4.0)
    Pc = Pipeline(cfg_c, clients={})
    itc = Pc.store.item("doi-r3")
    itc.state.update(stage="S5G", status="active", attempts={"S5G:job": 1})
    write_json(itc.p("S5G", "spent.json"), {"j1": {"usd": 4.0, "sec": 1000.0}})
    itc.save()
    fb = stages_a._s5g_fallback_reservation(Pc, itc)
    assert fb is not None and fb[1] == pytest.approx(16.0)

    # R3-4: stale sequential harden_pending (no policy='frontier') is NOT stepped under frontier
    cfg_f, Pf, itf = _setup_frontier_item(tmp_path / "r3_4", harden_easy=True, max_rounds=1)
    itf.state["harden_pending"] = {"kind": "harden", "round": 1, "epoch": 0, "trigger": "tbsgen-x-glm1", "base": {"jobs": 1, "sec": 100, "usd": 6, "round": 1}}
    itf.save()
    assert stages_b.harden_needs_step(itf, cfg_f) is False

    # R3-5: manual frontier harden_pending IS recovered even when frontier_harden_easy=false
    cfg_m, Pm, itm = _setup_frontier_item(tmp_path / "r3_5", harden_easy=False, max_rounds=1)
    itm.state["harden_pending"] = {"kind": "harden", "policy": "frontier", "manual": True, "round": 1, "epoch": 0, "trigger": "tbsgen-x-teacher1", "base": {"jobs": 1, "sec": 100, "usd": 6, "round": 1}}
    itm.save()
    assert stages_b.harden_needs_step(itm, cfg_m) is True

    # R3-6: pre-existing S6I_build_install.tmp symlink is ignored by _atomic_write_text_no_symlink
    ext = tmp_path / "victim.txt"
    ext.write_text("SAFE")
    env = tmp_path / "env_r3"
    env.mkdir()
    df = env / "Dockerfile"
    df.write_text("FROM python:3.11-slim\n")
    (tmp_path / "S6I_build_install.tmp").symlink_to(ext)
    stages_a._atomic_write_text_no_symlink(df, "FROM python:3.11-slim\nRUN true\n")
    assert ext.read_text() == "SAFE"
    assert not df.is_symlink() and "RUN true" in df.read_text()



