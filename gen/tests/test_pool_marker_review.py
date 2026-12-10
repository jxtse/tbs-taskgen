import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

from tbsgen import pools
from tbsgen.state import write_json


def publish(root):
    write_json(root / "items/i/S5G/run.json", {"state": "reserved"}, pool_index=True)


def test_prune_preserves_publication(tmp_path, monkeypatch):
    marker = tmp_path / ".pool-active/i"
    marker.parent.mkdir()
    marker.touch()
    os.utime(marker, (0, 0))
    original = Path.stat
    fired = False

    def stat(path, *args, **kwargs):
        nonlocal fired
        old = original(path, *args, **kwargs)
        if path == marker and not fired:
            fired = True
            child = multiprocessing.get_context("fork").Process(target=publish, args=(tmp_path,))
            child.start()
            child.join(10)
            assert child.exitcode == 0
        return old

    monkeypatch.setattr(Path, "stat", stat)
    p = SimpleNamespace(cfg={"run": {"pool_index": True}}, store=SimpleNamespace(root=tmp_path))
    pools._prune_inactive(p, ["i"], set())
    assert fired and marker.is_file()


def test_marker_failure_forces_scan(tmp_path):
    index = tmp_path / ".pool-active"
    index.mkdir()
    (index / pools.INDEX_READY).touch()
    (index / "i").mkdir()
    publish(tmp_path)
    assert pools.active_item_ids(SimpleNamespace(cfg={"run": {"pool_index": True}}, store=SimpleNamespace(root=tmp_path))) is None


def test_unresolved_legacy_intent_stays_indexed(tmp_path, monkeypatch):
    from tbsgen.config import load_config
    from tbsgen.pipeline import Pipeline
    p = Pipeline(load_config(overrides={"run": {"root": str(tmp_path), "pool_index": True}}))
    it = p.store.item("legacy")
    it.goto("S9", "restart")
    job = tmp_path / "late-job"
    write_json(it.p("calib/runs.json"), [dict(job_name="late", who="glm", state="intent", job_dir=str(job))], pool_index=it.pool_index)
    monkeypatch.setattr(pools, "INDEX_MIN_ITEMS", 0)
    assert pools.running(p) == []
    marker = tmp_path / pools.INDEX_DIR / "legacy"
    assert marker.exists()
    os.utime(marker, (0, 0))
    assert pools.running(p) == [] and marker.exists()
    job.mkdir()
    assert [r["job"] for r in pools.running(p)] == ["late"]
    p.cfg["run"]["pool_index"] = False
    assert pools.active_item_ids(p) is None


def test_publication_spanning_bootstrap(tmp_path, monkeypatch):
    from tbsgen.config import load_config
    from tbsgen.pipeline import Pipeline
    p = Pipeline(load_config(overrides={"run": {"root": str(tmp_path), "pool_index": True}}))
    monkeypatch.setattr(pools, "INDEX_MIN_ITEMS", 0)
    write = Path.write_text
    def bootstrap(path, *args, **kwargs):
        if path.name.startswith("run.json.tmp"):
            assert pools.running(p) == []
            assert pools.active_item_ids(p) == []
        return write(path, *args, **kwargs)
    monkeypatch.setattr(Path, "write_text", bootstrap)
    publish(tmp_path)
    assert pools.active_item_ids(p) == ["i"]


def test_invalid_index_recovers_after_validated_rebuild(tmp_path, monkeypatch):
    from tbsgen.config import load_config
    from tbsgen.pipeline import Pipeline
    p = Pipeline(load_config(overrides={"run": {"root": str(tmp_path), "pool_index": True}}))
    monkeypatch.setattr(pools, "INDEX_MIN_ITEMS", 0)
    marker = tmp_path / pools.INDEX_DIR / "i"
    marker.mkdir(parents=True)
    publish(tmp_path)
    assert pools.running(p)[0]["item"] == "i"
    assert pools.active_item_ids(p) is None
    marker.rmdir()
    assert pools.running(p)[0]["item"] == "i"
    assert pools.active_item_ids(p) == ["i"]

def test_disabled_writer_fences_bootstrap_without_lock(tmp_path, monkeypatch):
    from tbsgen.config import load_config
    from tbsgen.pipeline import Pipeline
    from tbsgen.stages_b import _save_run
    p = Pipeline(load_config(overrides={"run": {"root": str(tmp_path)}}))
    _save_run(p.store.item("i"), dict(job_name="job", n=1, state="reserved"))
    assert not (tmp_path / ".pool-index.lock").exists()
    enabled = Pipeline(load_config(overrides={"run": {"root": str(tmp_path), "pool_index": True}}))
    monkeypatch.setattr(pools, "INDEX_MIN_ITEMS", 0)
    pools.running(enabled)
    assert not (tmp_path / pools.INDEX_DIR / pools.INDEX_READY).exists()
