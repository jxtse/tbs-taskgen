"""Tests for PR #105: Gemini 4 Neon (agy_oauth:AgyOAuth) S5G authoring + Path B frontier authoring contract."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tbsgen import codeagent, prompts_code
from tbsgen.config import load_config


def test_neon_s5g_agent_job_config_and_routing(tmp_path):
    """When code.authoring_agent is agy_oauth:AgyOAuth, S5G job config uses AgyOAuth kwargs/hosts/launcher
    without Claude Code version/max_budget_usd/AGENT_ENV, even when base config sets Claude teacher defaults."""
    cfg = load_config(None, {
        "code": {
            "agent_launcher": "batch-teacher.sh",
            "agent_harbor_root": "/tmp/teacher-root",
            "agent_allowed_hosts": ["10.213.13.1"],
            "authoring_agent": "agy_oauth:AgyOAuth",
            "authoring_model": "google/gemini-4-neon-xhigh",
            "authoring_binary_path": "/opt/bin/agy",
        },
        "calib": {
            "policy": "frontier",
            "neon_launcher": "batch-neon.sh",
            "neon_harbor_root": "/tmp/neon-root",
            "neon_agent_allowed_hosts": ["daily-cloudcode-pa.googleapis.com", "oauth2.googleapis.com"],
            "teacher_launcher": "batch-teacher.sh",
            "teacher_agent": "s9t_agent:ClaudeCodeS9Teacher",
        },
    })
    assert codeagent.is_agy_agent(codeagent.stage_agent_ref(cfg, "S5G")) is True
    assert codeagent.is_agy_agent(codeagent.stage_agent_ref(cfg, "S4c")) is False
    assert codeagent.stage_launcher(cfg, "S5G") == "batch-neon.sh"
    assert codeagent.stage_harbor_root(cfg, "S5G") == "/tmp/neon-root"
    assert codeagent.stage_launcher(cfg, "S4c") == "batch-teacher.sh"
    assert codeagent.stage_model(cfg, "S5G") == "google/gemini-4-neon-xhigh"

    task = tmp_path / "task"
    task.mkdir()
    conf = codeagent.agent_job_config(cfg, task, "tbsgen-doi-x-s5g1", tmp_path / "jobs", 16.0, kind="S5G")
    ag = conf["agents"][0]
    assert ag["import_path"] == "agy_oauth:AgyOAuth"
    assert ag["model_name"] == "google/gemini-4-neon-xhigh"
    assert ag["kwargs"] == {"binary_path": "/opt/bin/agy"}
    assert "env" not in ag
    assert ag["extra_allowed_hosts"] == ["daily-cloudcode-pa.googleapis.com", "oauth2.googleapis.com"]

    # S4c keeps full Claude Code config untouched
    conf_s4c = codeagent.agent_job_config(cfg, task, "tbsgen-doi-x-s4c1", tmp_path / "jobs", 5.0, kind="S4c")
    ag4 = conf_s4c["agents"][0]
    assert ag4["import_path"] == "s9t_agent:ClaudeCodeS9Teacher"
    assert "version" in ag4["kwargs"] and "max_budget_usd" in ag4["kwargs"]
    assert ag4["extra_allowed_hosts"] == ["10.213.13.1"]


def test_neon_s5g_build_agent_task_and_manual_stop_check(tmp_path):
    cfg = load_config(None, {
        "code": {
            "authoring_agent": "agy_oauth:AgyOAuth",
            "authoring_model": "google/gemini-4-neon-xhigh",
            "stop_hook": True,
            "image_lint_contract": True,
        }
    })
    work = tmp_path / "work"
    (work / "contract").mkdir(parents=True)
    (work / "contract" / "check_spec.py").write_text("import sys; sys.exit(0)\n")
    out = tmp_path / "out_task"
    codeagent.build_agent_task(
        cfg, "S5G", "doi-neon-s5g", work, out, "Author task", ["_spec/spec.json"], 7200, image_outputs=True
    )
    df = (out / "environment" / "Dockerfile").read_text()
    # Claude-specific .claude/settings.json is NOT injected for AgyOAuth, while stop_check.py IS staged
    assert ".claude/settings.json" not in df
    stop_py = out / "environment" / "work" / "contract" / "stop_check.py"
    assert stop_py.is_file()
    # --check mode runs repeatedly without hitting MAX_BLOCKS=2 and exits 1 when deliverables are missing
    for _ in range(3):
        r = subprocess.run([sys.executable, str(stop_py), "--check"], capture_output=True, text=True)
        assert r.returncode == 1
        assert "Missing required deliverables" in r.stdout


def test_collect_agent_marks_agy_rate_limit_as_agent_error(tmp_path):
    cfg = load_config(None, {"run": {"root": str(tmp_path / "run")}})
    jd = tmp_path / "jobs" / "tbsgen-doi-x-s5g1"
    tr = jd / "task__abc"
    (tr / "agent").mkdir(parents=True)
    (tr / "result.json").write_text(json.dumps({
        "verifier_result": {"rewards": {"reward": 0.0}},
        "agent_execution": {"started_at": "2026-12-28T00:00:00Z", "finished_at": "2026-12-28T00:05:00Z"},
    }))
    (tr / "agent" / "antigravity-cli.err").write_text(
        'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","code":429,"message":"quota exhausted"}\n'
    )
    recp = tmp_path / "run.json"
    rec = {
        "job_name": "tbsgen-doi-x-s5g1", "job_dir": str(jd), "ledger_stage": "S5G",
        "model": "google/gemini-4-neon-xhigh", "state": "launched",
    }
    res = codeagent.collect_agent(cfg, recp, rec, ledger=None)
    assert res["outcome"] == "agent_error"
    assert res["api_status"] == 429


def test_frontier_neon_author_overlay_and_prompt_contract():
    overlay = Path(__file__).resolve().parents[1] / "configs" / "tbs-prod-frontier-neon-author.toml"
    cfg = load_config(overlay)
    assert cfg["code"]["authoring_agent"] == "agy_oauth:AgyOAuth"
    assert cfg["code"]["authoring_model"] == "google/gemini-4-neon-xhigh"
    assert cfg["code"]["frontier_authoring"] is True
    assert cfg["calib"]["frontier_harden_easy"] is True
    assert cfg["review"]["enabled"] is True
    assert cfg["models"]["prices"]["google/gemini-4-neon-xhigh"] == {"in": 0.0, "out": 0.0, "cache_read": 0.0}
    assert "Strong, independent `baselines/mid.py`" in prompts_code.FRONTIER_AUTHORING
    assert "Frontier hardening bar" in prompts_code.FRONTIER_HARDEN_EXTRA
    with pytest.raises(ValueError, match="frontier_authoring"):
        load_config(None, {"code": {"frontier_authoring": "yes"}})


def test_env_ok_accepts_neon_only_harbor_root():
    cfg = load_config(None, {
        "sandbox": {"backend": "ssh"},
        "code": {
            "host": "local",
            "remote_root": "/tmp/code",
            "authoring_agent": "agy_oauth:AgyOAuth",
            "authoring_harbor_root": "/tmp/neon-harbor",
        },
    })
    assert codeagent.env_ok(cfg, agent=True) is None
