import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

from tbsgen import pools
from tbsgen.state import write_json


def publish(root):
    write_json(root / "items/i/S5G/run.json", {"state": "reserved"})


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
    p = SimpleNamespace(store=SimpleNamespace(root=tmp_path))
    pools._prune_inactive(p, ["i"], set())
    assert fired and marker.is_file()


def test_marker_failure_forces_scan(tmp_path):
    index = tmp_path / ".pool-active"
    index.mkdir()
    (index / ".ready").touch()
    (index / "i").mkdir()
    publish(tmp_path)
    assert pools.active_item_ids(SimpleNamespace(store=SimpleNamespace(root=tmp_path))) is None
