import io
import json

import pytest

from tbsgen import models, stages_a, stages_b
from tbsgen.config import load_config
from tbsgen.pipeline import Pipeline
from tbsgen.state import write_json


@pytest.mark.parametrize("stage", ["S6A", "S6M", "S6C", "S8"])
@pytest.mark.parametrize("continuations", [1, 2])
@pytest.mark.parametrize("cache", [False, True])
def test_stage_request(tmp_path, monkeypatch, stage, cache, continuations):
    cfg = load_config(None, {"run": {"root": str(tmp_path)}, "budget": {"daily_usd_total": 100}, "gen": {
        "s6a_max_tokens": 1000, "s6c_max_tokens": 1000, "continue_calls": continuations, "prompt_cache": cache},
        "models": {"teacher": {"url": "http://localhost/messages", "key_env": None}}})
    p = Pipeline(cfg)
    client = models.TeacherClient(p.ledger, cfg, "teacher")
    monkeypatch.setattr(p, "client", lambda role: client)
    item = p.store.item("example")
    item.save()
    write_json(item.p("_spec/spec.json"), {"depgraph": {}})
    write_json(item.p("thresholds.json"), {"thresholds": {}})
    write_json(item.p("S6A_measure.json"), {"ref": {}, "mid": {}, "naive": {}, "runs": {}})
    solve = item.p("task/solution/solve.py")
    solve.parent.mkdir(parents=True)
    solve.touch()
    sent = []

    class Opener:
        def open(self, req, **kw):
            sent.append(json.loads(req.data)["messages"][0]["content"])
            return io.BytesIO(b'{"content":[{"type":"text","text":"incomplete"}],"stop_reason":"end_turn"}')

    monkeypatch.setattr(models.urllib.request, "build_opener", lambda *args: Opener())
    if stage == "S8":
        files = stages_b.repair.files_for_repair(item.p("task"), None)
        expected = stages_b.S8_REPAIR.format(gates="null", depgraph="{}", files=files, metrics_api=stages_b.METRICS_API)
        stages_b.s8(p, item)
        assert sent == [expected]
    else:
        {"S6A": stages_a.s6a, "S6C": stages_b.s6c, "S6M": stages_a.s6m}[stage](p, item)
        assert isinstance(sent[0], str)
        assert len(sent) == 1 + continuations
        if cache and stage == "S6C" and continuations > 1:
            assert sent[1][0] == {"type": "text", "text": sent[0], "cache_control": {"type": "ephemeral"}}
        else:
            assert sent[1].startswith(sent[0])


def test_s8_continuations_reuse_prefix(tmp_path, monkeypatch):
    cfg = load_config(None, {"run": {"root": str(tmp_path)}, "gen": {
        "s6a_max_tokens": 1000, "prompt_cache": True}, "budget": {"daily_usd_total": 100},
        "models": {"teacher": {"url": "http://localhost/messages", "key_env": None}}})
    p = Pipeline(cfg)
    client = models.TeacherClient(p.ledger, cfg, "teacher")
    monkeypatch.setattr(p, "client", lambda role: client)
    item = p.store.item("example")
    write_json(item.p("_spec/spec.json"), {"depgraph": {}})
    item.p("task").mkdir()
    sent = []

    class Opener:
        def open(self, req, **kw):
            sent.append(json.loads(req.data)["messages"][0]["content"])
            return io.BytesIO(b'{"content":[{"type":"text","text":"incomplete"}],"stop_reason":"end_turn"}')

    monkeypatch.setattr(models.urllib.request, "build_opener", lambda *a: Opener())
    for message in ("first failure", "second failure"):
        item.state["repair_rounds"] = 1
        write_json(item.p("S6_failure.json"), {"why": message})
        stages_b.s8(p, item)
    assert sent[0][0] == sent[1][0]
    assert sent[0][0]["cache_control"] == {"type": "ephemeral"}
    assert "second failure" in sent[1][1]["text"]
