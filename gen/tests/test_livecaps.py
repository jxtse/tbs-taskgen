"""Live job caps (<run>/limits.override.toml): validated, re-read at each worker pass, enforced by the existing
S4c/S5G and S9/S9R admission checks.  Offline."""
import json
import os
from pathlib import Path

import pytest

from tbsgen import cli, livecaps
from tbsgen.config import load_config
from tbsgen.livecaps import LiveCaps, parse
from tbsgen.pipeline import Pipeline
from tbsgen.state import read_json, write_json

from test_codeagent import _agent_item
from test_difficulty import _files


def _cfg(tmp_path, **code):
    cfg = load_config(None, {"run": {"root": str(tmp_path)}})
    cfg["code"]["max_concurrent_agent_jobs"] = 4
    cfg["calib"]["max_concurrent_jobs"] = 16
    cfg["calib"]["max_concurrent_jobs_by_who"] = {"teacher": 1, "review": 1}
    return cfg


def _write(tmp_path, text):
    p = tmp_path / livecaps.FILE_NAME
    p.write_text(text)
    st = p.stat()                                # distinct version even within one mtime tick
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    return p


def test_parse_accepts_only_the_job_caps():
    assert parse("[code]\nmax_concurrent_agent_jobs = 8\n[calib]\nmax_concurrent_jobs_by_who = { teacher = 2 }\n") == {
        "code": {"max_concurrent_agent_jobs": 8}, "calib": {"max_concurrent_jobs_by_who": {"teacher": 2}}}
    for bad in ("[budget]\ndaily_usd_total = 1e9\n",                     # never budgets
                "[code]\nauthoring_max_usd = 99\n",                     # never other code keys
                "[code]\nmax_concurrent_agent_jobs = -1\n",
                "[code]\nmax_concurrent_agent_jobs = 1000\n",
                "[code]\nmax_concurrent_agent_jobs = true\n",
                "[code]\nmax_concurrent_agent_jobs = 2.5\n",
                "[calib]\nmax_concurrent_jobs_by_who = 3\n",
                "[calib]\nmax_concurrent_jobs_by_who = { teacher = \"2\" }\n"):
        with pytest.raises(ValueError):
            parse(bad)


def test_apply_overrides_merges_and_restores(tmp_path):
    cfg = _cfg(tmp_path)
    events = []
    caps = LiveCaps(cfg, tmp_path, lambda kind, **d: events.append((kind, d)), worker="t")
    assert caps.apply() is None                                     # no file: config.toml values, nothing to do
    _write(tmp_path, "[code]\nmax_concurrent_agent_jobs = 8\n[calib]\nmax_concurrent_jobs_by_who = { teacher = 2 }\n")
    assert caps.apply() is not None
    assert cfg["code"]["max_concurrent_agent_jobs"] == 8
    assert cfg["calib"]["max_concurrent_jobs_by_who"] == {"teacher": 2, "review": 1}   # review keeps its cap
    assert cfg["calib"]["max_concurrent_jobs"] == 16
    assert caps.apply() is None                                     # same file version: not re-read
    # an invalid file keeps the last good values
    _write(tmp_path, "[code]\nmax_concurrent_agent_jobs = 'lots'\n")
    assert caps.apply() is None and cfg["code"]["max_concurrent_agent_jobs"] == 8
    assert events[-1][1]["status"] == "rejected"
    # removing the file restores config.toml
    (tmp_path / livecaps.FILE_NAME).unlink()
    assert caps.apply() is not None
    assert cfg["code"]["max_concurrent_agent_jobs"] == 4
    assert cfg["calib"]["max_concurrent_jobs_by_who"] == {"teacher": 1, "review": 1}
    applied = [d for k, d in events if k == "live_caps" and d["status"] == "applied"]
    assert [d["source"] for d in applied] == ["override", "config"] and all(d["pid"] == os.getpid() for d in applied)
    st = json.loads((tmp_path / "livecaps-status" / f"{os.getpid()}.json").read_text())
    assert st["status"] == "applied" and st["caps"]["code"]["max_concurrent_agent_jobs"] == 4 and st["worker"] == "t"


def test_live_cap_drives_s5g_admission_without_stopping_running_jobs(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    P.cfg["code"]["max_concurrent_agent_jobs"] = 1
    caps = LiveCaps(P.cfg, P.store.root, P.store.event)
    # another paper's S5G job is running and holds the only slot
    [b] = P.ingest([{"doi": "10.1/b", "title": "Other"}])
    itb = P.store.item(b)
    itb.state.update(stage="S5G", status="waiting", reason="S5G:agent_running")
    itb.save()
    write_json(itb.p("S5G", "run.json"), {"state": "launched", "job_name": "jb"})
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    st = P.store.item(it.item_id).state
    assert st["status"] == "waiting" and "agent slots full (1/1)" in st["reason"] and not fl.calls
    # night profile: the next pass admits it
    _write(P.store.root, "[code]\nmax_concurrent_agent_jobs = 2\n")
    caps.apply()
    it = P.store.item(it.item_id)
    it.state.update(status="active")
    it.save()
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    assert len(fl.calls) == 1
    # day profile again: both jobs keep running (nothing is cancelled), a third paper waits
    _write(P.store.root, "[code]\nmax_concurrent_agent_jobs = 1\n")
    caps.apply()
    assert read_json(itb.p("S5G", "run.json"))["state"] == "launched"
    [c] = P.ingest([{"doi": "10.1/c", "title": "Third"}])
    itc = P.store.item(c)
    itc.p("fulltext.txt").write_text("paper")
    write_json(itc.p("S3c_code.json"), {"ok": True, "pin": "p", "remote_dir": "/r/z"})
    itc.state["stage"] = "S5G"
    itc.save()
    P.run(max_steps=1, only=[c], until="S5G")
    sc = P.store.item(c).state
    assert sc["status"] == "waiting" and "agent slots full" in sc["reason"] and len(fl.calls) == 1


def test_live_cap_drives_calib_role_slots(tmp_path):
    from tbsgen import stages_b
    cfg = _cfg(tmp_path)
    P = Pipeline(cfg)
    caps = LiveCaps(P.cfg, P.store.root)
    busy = [("job-t1", "teacher"), ("job-r1", "review")]
    stages_b_occupied = stages_b._occupied_slots
    try:
        stages_b._occupied_slots = lambda P: list(busy)
        assert "teacher 1/1" in (stages_b._slots_full(P, who="teacher") or "")
        _write(tmp_path, "[calib]\nmax_concurrent_jobs_by_who = { teacher = 2 }\n")
        caps.apply()
        assert stages_b._slots_full(P, who="teacher") is None
        assert "review 1/1" in (stages_b._slots_full(P, who="review") or "")     # untouched role keeps its cap
        _write(tmp_path, "[calib]\nmax_concurrent_jobs = 2\n")                 # global calib cap also live
        caps.apply()
        assert "2/2" in (stages_b._slots_full(P, who="teacher") or "")
    finally:
        stages_b._occupied_slots = stages_b_occupied


def test_run_loop_rereads_the_file_every_pass(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    (root / "config.toml").write_text("[code]\nmax_concurrent_agent_jobs = 4\n")
    seen = []

    def fake_run(self, *a, **kw):
        seen.append(self.cfg["code"]["max_concurrent_agent_jobs"])
        if len(seen) == 1:
            _write(root, "[code]\nmax_concurrent_agent_jobs = 7\n")
        elif len(seen) == 2:
            (root / livecaps.FILE_NAME).unlink()
        else:
            (root / "driver.stop").write_text("")
        return {"progress": True}

    monkeypatch.setattr(Pipeline, "run", fake_run)
    monkeypatch.setattr(Pipeline, "status", lambda self: {})
    assert cli.main(["run", "--run", str(root), "--config", str(root / "config.toml"), "--stages", "S5G",
                     "--loop", "1"]) in (0, None)
    assert seen == [4, 7, 4]
    ev = [json.loads(x) for x in (root / "events.jsonl").read_text().splitlines()]
    applied = [e for e in ev if e["kind"] == "live_caps" and e["status"] == "applied"]
    assert [e["caps"]["code"]["max_concurrent_agent_jobs"] for e in applied] == [7, 4]
    assert applied[0]["worker"] == "run:S5G"


def test_a_long_pass_takes_a_new_cap_between_items(tmp_path, monkeypatch):
    """One pass can step >1000 waiting items; the cap must change mid-pass, not at the next pass."""
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    P.cfg["code"]["max_concurrent_agent_jobs"] = 0
    P.live_caps = LiveCaps(P.cfg, P.store.root, P.store.event)
    seen = []
    real_step = Pipeline.step

    def step(self, item):
        seen.append(self.cfg["code"]["max_concurrent_agent_jobs"])
        if len(seen) == 1:
            _write(self.store.root, "[code]\nmax_concurrent_agent_jobs = 3\n")
        return real_step(self, item)

    monkeypatch.setattr(Pipeline, "step", step)
    [b] = P.ingest([{"doi": "10.1/b", "title": "Other"}])
    itb = P.store.item(b)
    itb.p("fulltext.txt").write_text("paper")
    write_json(itb.p("S3c_code.json"), {"ok": True, "pin": "p", "remote_dir": "/r/y"})
    itb.state["stage"] = "S5G"
    itb.save()
    P.run(max_steps=2, until="S5G")
    assert seen == [0, 3]                    # the second item of the same pass already sees the new cap
    assert len(fl.calls) == 1
