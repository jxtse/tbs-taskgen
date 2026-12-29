"""Tests for PR #106: Claude Code premature-exit classification in S9 calib + empirical_holdout contract."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tbsgen import calib, codeagent, prompts_code
from tbsgen.config import load_config


def _make_trial(trial: Path, *, reward: float = 0.0, last_msg: dict, result_ev: dict, exc: str | None = None):
    (trial / "agent").mkdir(parents=True, exist_ok=True)
    (trial / "verifier").mkdir(parents=True, exist_ok=True)
    res = {
        "verifier_result": {"rewards": {"reward": reward}},
        "agent_execution": {"started_at": "2026-12-28T00:00:00Z", "finished_at": "2026-12-28T00:12:00Z"},
        "agent_result": {"cost_usd": 0.45},
    }
    if exc:
        res["exception_info"] = {"exception_type": exc, "exception_message": "boom"}
    (trial / "result.json").write_text(json.dumps(res))
    lines = [
        {"type": "system", "subtype": "init", "model": "claude-opus-5-5"},
        {"type": "assistant", "message": last_msg},
        result_ev,
    ]
    (trial / "agent" / "claude-code.txt").write_text(
        "\n".join(json.dumps(x, separators=(",", ":")) for x in lines) + "\n"
    )


def test_stopped_early_catches_tool_use_truncated_result(tmp_path):
    """Batch 3 H20 relay shape: result event ends with stop_reason='tool_use'."""
    _make_trial(
        tmp_path,
        reward=0.0,
        last_msg={"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}],
                  "stop_reason": "tool_use"},
        result_ev={"type": "result", "subtype": "success", "is_error": False, "stop_reason": "tool_use",
                   "terminal_reason": "completed", "num_turns": 6},
    )
    assert codeagent.stopped_early(tmp_path) == "tool_use_truncated"


@pytest.mark.parametrize("last_msg,result_ev,expected_stop", [
    # Exact Batch 3 teacher6/11/12/13 trace shape (thinking-only assistant + result stop_reason=tool_use)
    (
        {"content": [{"type": "thinking", "thinking": "..."}], "stop_reason": None},
        {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "tool_use",
         "terminal_reason": "completed", "num_turns": 6},
        "empty_turn",
    ),
    # Truncated tool_use without execution
    (
        {"content": [{"type": "tool_use", "name": "Bash", "input": {}}], "stop_reason": "tool_use"},
        {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "tool_use", "num_turns": 5},
        "tool_use_truncated",
    ),
    # Output hit max_tokens
    (
        {"content": [{"type": "thinking", "thinking": ""}], "stop_reason": "max_tokens"},
        {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "max_tokens", "num_turns": 8},
        "max_tokens",
    ),
])
def test_calib_classify_trial_marks_premature_claude_stop_as_infra(tmp_path, last_msg, result_ev, expected_stop):
    _make_trial(tmp_path, reward=0.0, last_msg=last_msg, result_ev=result_ev)
    out = calib.classify_trial(tmp_path, model="claude-opus-5-5")
    assert out["outcome"] == "infra"
    assert out["result_type"] == "infra"
    assert out["stopped_early"] == expected_stop


def test_calib_classify_trial_keeps_normal_fail_and_pass(tmp_path):
    # Genuine completed fail (end_turn with normal final text) stays fail
    t_fail = tmp_path / "fail_trial"
    _make_trial(
        t_fail,
        reward=0.0,
        last_msg={"content": [{"type": "text", "text": "Finished solution_cli.py."}], "stop_reason": "end_turn"},
        result_ev={"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn", "num_turns": 40},
    )
    out_fail = calib.classify_trial(t_fail, model="claude-opus-5-5")
    assert out_fail["outcome"] == "fail"
    assert "stopped_early" not in out_fail

    # Passing trial (reward=1.0) stays pass even if last turn was odd
    t_pass = tmp_path / "pass_trial"
    _make_trial(
        t_pass,
        reward=1.0,
        last_msg={"content": [{"type": "thinking", "thinking": "..."}], "stop_reason": None},
        result_ev={"type": "result", "subtype": "success", "is_error": False, "stop_reason": "tool_use", "num_turns": 10},
    )
    out_pass = calib.classify_trial(t_pass, model="claude-opus-5-5")
    assert out_pass["outcome"] == "pass"


def test_empirical_holdout_config_overlay_and_prompt():
    overlay = Path(__file__).resolve().parents[1] / "configs" / "tbs-prod-frontier-neon-author.toml"
    cfg = load_config(overlay)
    assert cfg["code"]["empirical_holdout"] is True
    assert "NEVER use an unconverged iterative solver output as ground truth" in prompts_code.FRONTIER_EMPIRICAL_HOLDOUT
    assert "Convergence-monotonicity self-audit" in prompts_code.FRONTIER_EMPIRICAL_HOLDOUT
    with pytest.raises(ValueError, match="empirical_holdout"):
        load_config(None, {"code": {"empirical_holdout": "yes"}})
