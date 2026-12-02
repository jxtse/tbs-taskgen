"""Agent sessions that end on an empty or truncated turn (no exception, no deliverables) are retried like other agent
errors.  Trace shapes copied from tbs-prod 12-01..12-02 S5G trials (claude-code.txt stream-json)."""
import json
from pathlib import Path

import pytest

from tbsgen import codeagent
from tbsgen.state import read_json, write_json
from test_codeagent import _agent_item


def _trace(trial: Path, last: dict, result: dict | None = None):
    lines = [
        {"type": "system", "subtype": "init", "model": "claude-opus-5-5"},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}],
                                          "stop_reason": "tool_use"}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "x"}]}},
        {"type": "assistant", "message": last},
    ]
    res = {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn", "num_turns": 15}
    res.update(result or {})
    lines.append(res)
    (trial / "agent").mkdir(parents=True, exist_ok=True)
    (trial / "agent" / "claude-code.txt").write_text("\n".join(json.dumps(l, separators=(",", ":")) for l in lines) + "\n")


THINKING_ONLY = {"content": [{"type": "thinking", "thinking": "I'm sketching out a programming task where..."}],
                 "stop_reason": None, "usage": {"output_tokens": 3}}
MAX_TOKENS = {"content": [{"type": "thinking", "thinking": "", "signature": "Ev..."}], "stop_reason": "max_tokens",
              "usage": {"output_tokens": 64000}}
FINAL_TEXT = {"content": [{"type": "text", "text": "All deliverables are in /app/out."}], "stop_reason": "end_turn"}
TOOL_CALL = {"content": [{"type": "thinking", "thinking": "t"}, {"type": "tool_use", "name": "Bash", "input": {}}],
             "stop_reason": "tool_use"}


@pytest.mark.parametrize("last,result,expected", [
    (THINKING_ONLY, None, "empty_turn"),
    ({"content": [], "stop_reason": "end_turn"}, None, "empty_turn"),
    ({"content": [{"type": "text", "text": "  "}], "stop_reason": "end_turn"}, None, "empty_turn"),
    (MAX_TOKENS, {"stop_reason": "max_tokens"}, "max_tokens"),
    (FINAL_TEXT, None, None),                       # a real final answer: the stage judges the deliverables
    (TOOL_CALL, None, None),
    (THINKING_ONLY, {"is_error": True, "result": "API Error: Connection dropped (ECONNRESET)"}, None),
])
def test_stopped_early(tmp_path, last, result, expected):
    _trace(tmp_path, last, result)
    assert codeagent.stopped_early(tmp_path) == expected


def test_stopped_early_without_a_trace(tmp_path):
    assert codeagent.stopped_early(tmp_path) is None and codeagent.stopped_early(None) is None
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "claude-code.txt").write_text('{"type":"system"}\n')
    assert codeagent.stopped_early(tmp_path) is None


def _stopped(it, stage, last, result=None):
    """The fake launcher's finished job, rewritten as an agent that stopped on `last` without deliverables."""
    rec = read_json(it.p(stage, "run.json"))
    jd = Path(rec["job_dir"])
    trial = jd / (rec["job_name"] + "__x")
    tr = read_json(trial / "result.json")
    tr["verifier_result"]["rewards"]["reward"] = 0
    tr["agent_result"]["cost_usd"] = 0.55
    tr["agent_execution"]["finished_at"] = tr["agent_execution"]["started_at"]
    write_json(trial / "result.json", tr)
    _trace(trial, last, result)
    Path(rec["log"] + ".exit").write_text("0\n")


@pytest.mark.parametrize("stage,reason", [("S5G", "s5g_missing_files"), ("S4c", "code_runnability_agent_failed")])
@pytest.mark.parametrize("last", [THINKING_ONLY, MAX_TOKENS])
def test_empty_turn_is_retried_then_drops(tmp_path, monkeypatch, stage, reason, last):
    P, it, launcher = _agent_item(tmp_path, monkeypatch, {}, stage=stage)
    for attempt in (1, 2, 3):
        P.step(it.load())
        _stopped(it, stage, last, {"stop_reason": "max_tokens"} if last is MAX_TOKENS else None)
        P.step(it.load())
        rec = read_json(it.p(stage, "run.json"))
        assert rec["outcome"] == "agent_error" and rec["stopped_early"] in ("empty_turn", "max_tokens")
        st = it.load().state
        if attempt < 3:
            assert st["status"] == "active" and st["stage"] == stage and rec["retry"], st
        else:
            assert st["status"] == "dropped" and st["reason"] == reason
    assert len(launcher.calls) == 3


def test_final_answer_without_files_still_drops_at_once(tmp_path, monkeypatch):
    P, it, launcher = _agent_item(tmp_path, monkeypatch, {}, stage="S5G")
    P.step(it.load())
    _stopped(it, "S5G", FINAL_TEXT)
    P.step(it.load())
    st = it.load().state
    assert st["status"] == "dropped" and st["reason"] == "s5g_missing_files"
    assert "stopped_early" not in read_json(it.p("S5G", "run.json"))
    assert len(launcher.calls) == 1
