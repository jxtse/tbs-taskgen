from tbsgen.config import load_config
from tbsgen.pipeline import Pipeline
from tbsgen.state import write_json


def test_bounded_free_pool(tmp_path, monkeypatch):
    cfg = load_config(None, {"run": {"root": str(tmp_path)}, "concurrency": {
        "pools": {"opus": {"cap": 1}, "student": {"cap": 1}},
        "routes": {"S5G": "opus", "S4c": "student"}}})
    p = Pipeline(cfg)
    live, queued = p.ingest([{"doi": "10.1/live"}, {"doi": "10.1/free"}])
    for iid, stage, reason in [(live, "S5G", "agent_running"), (queued, "S4c", "queued: pool student full")]:
        it = p.store.item(iid)
        it.state.update(stage=stage, status="waiting", reason=reason)
        it.save()
    write_json(p.store.item(live).p("S5G/run.json"), {"state": "launched"})
    seen = []
    monkeypatch.setattr(p, "step", lambda it: seen.append(it.item_id) or "ok")
    for _ in range(2):
        p.run(max_steps=1, stopping=lambda: False, summary=False)
    assert set(seen) == {live, queued}


def test_idle_loop_keeps_status(tmp_path, monkeypatch, capsys):
    import json
    from tbsgen import cli

    def loop(root, delay, run_pass):
        for _ in range(2):
            run_pass(lambda: False)
        return 0

    monkeypatch.setattr(cli, "_worker_loop", loop)
    cli.main(["run", "--run", str(tmp_path), "--loop", "1"])
    output = capsys.readouterr().out.strip()
    decoder = json.JSONDecoder()
    _, offset = decoder.raw_decode(output)
    assert json.loads(output[offset:])["by_stage"] == {}
