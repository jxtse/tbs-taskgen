import json
from pathlib import Path

import pytest

from tbsgen import diversity, pools, runner, sandbox
from tbsgen.config import load_config
from tbsgen.pipeline import Pipeline
from tbsgen.state import write_json


def test_cache_rejects_link(tmp_path, monkeypatch):
    (tmp_path / "solution_cli.py").touch()
    (tmp_path / "tests/hidden/h").mkdir(parents=True)
    target = tmp_path / "outside"
    target.write_text('["h"]')
    target.chmod(0o600)

    def run(cfg, item, mounts, *args):
        cache = mounts[2][0]
        (cache / "h").mkdir()
        (cache / "_done.json").symlink_to(target)
        return {"rc": 0}

    monkeypatch.setattr(runner.taskimage, "run", run)
    cache = runner.cache_hidden_reference(load_config(), *(tmp_path,) * 4, 1)
    assert target.stat().st_mode & 0o777 == 0o600
    assert cache is None


@pytest.mark.parametrize("rc", [124, 137, 255, -9])
def test_uncertain_exit_cleanup(monkeypatch, rc):
    calls = []

    def sh(cmd, timeout):
        calls.append(cmd[-1])
        return {"rc": rc}

    monkeypatch.setattr(sandbox, "sh", sh)
    cfg = load_config(None, {"sandbox": {"backend": "ssh", "host": "local", "local_mounts": True}})
    assert sandbox.run(cfg, [], "true", 1, "test")["rc"] == rc
    assert "docker rm -f" in calls[-1]


def test_status_skips_corrupt_marker(tmp_path, monkeypatch):
    p = Pipeline(load_config(None, {"run": {"root": str(tmp_path)}}))
    iid, = p.ingest([{"doi": "10.1/status"}])
    p.store.item(iid).p("state.json").write_text("{")
    monkeypatch.setattr(pools, "active_item_ids", lambda _: [iid])
    assert p.status()["n"] == 0


def test_released_spec_refresh(tmp_path):
    (tmp_path / "release").mkdir()
    (tmp_path / "release/manifest.jsonl").write_text('{"item_id":"x","label":"hard"}\n')
    spec = tmp_path / "items/x/_spec/spec.json"
    write_json(spec, {"competencies": ["graphs"]})
    before = diversity._cached_live_clusters(tmp_path, False)
    write_json(spec, {"competencies": ["genetics"]})
    assert diversity._cached_live_clusters(tmp_path, False) != before


@pytest.mark.parametrize("entry", ["hardlink", "private_subdirectory"])
def test_cache_tree_fully_inspected(tmp_path, monkeypatch, entry):
    import os

    (tmp_path / "tests/hidden/h").mkdir(parents=True)
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "solution_cli.py").touch()
    target = tmp_path / "external"
    target.touch(mode=0o600)
    cache = tmp_path / "hidden-ref-cache-1"
    hidden = cache / "h"

    def run(*args):
        hidden.mkdir()
        (cache / "_done.json").write_text('["h"]')
        if entry == "hardlink":
            os.link(target, hidden / "file")
        else:
            (hidden / "link").symlink_to(target)
            hidden.chmod(0)
        return {"rc": 0}

    monkeypatch.setattr(runner.taskimage, "run", run)
    monkeypatch.setattr(runner, "test", lambda *a: pytest.fail("uninspected cache reached verifier"))
    try:
        assert runner.cache_hidden_reference(load_config(), tmp_path, tmp_path, ref, tmp_path, 1) is None
        assert target.stat().st_mode & 0o777 == 0o600
    finally:
        hidden.chmod(0o700)


def test_done_marker_open_is_nofollow(tmp_path, monkeypatch):
    import os

    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "solution_cli.py").touch()
    (tmp_path / "tests/hidden/h").mkdir(parents=True)
    marker = tmp_path / "hidden-ref-cache-1/_done.json"
    original = Path.lstat

    checks = 0

    def replace_after_check(path):
        nonlocal checks
        info = original(path)
        if path == marker:
            checks += 1
        if path == marker and checks == 2:
            path.unlink()
            path.symlink_to(tmp_path / "sensitive")
        return info

    (tmp_path / "sensitive").write_text('["h"]')

    def run(*args):
        marker.write_text('["h"]')
        (marker.parent / "h").mkdir()
        return {"rc": 0}

    read = Path.read_text

    def check_read(path, *args, **kw):
        if path == marker and path.is_symlink():
            pytest.fail("opened a linked completion record")
        return read(path, *args, **kw)

    monkeypatch.setattr(runner.taskimage, "run", run)
    monkeypatch.setattr(Path, "lstat", replace_after_check)
    monkeypatch.setattr(Path, "read_text", check_read)
    assert runner.cache_hidden_reference(load_config(), tmp_path, tmp_path, ref, tmp_path, 1) is None
