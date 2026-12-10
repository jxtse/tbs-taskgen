import threading

import pytest

from tbsgen import gates, runner, stages_a
from tbsgen.config import load_config
from tbsgen.state import Store, write_json
from types import SimpleNamespace
from test_review_feedback import wired_gates


@pytest.mark.parametrize("timed", [True, False])
def test_cache_admission(tmp_path, monkeypatch, wired_gates, timed):
    cfg, spec, _, _ = wired_gates
    cfg["gates"]["hidden_ref_cache"] = timed
    spec["resource_metric_gating"] = timed
    monkeypatch.setattr(runner, "cache_hidden_reference", lambda *a: pytest.fail("unexpected cache creation"))
    gates.run_gates(cfg, tmp_path, spec, {}, 1)


def test_timed_gate_serial(tmp_path, monkeypatch, wired_gates):
    cfg, spec, _, _ = wired_gates
    spec["resource_metric_gating"] = True
    cfg["gates"]["parallel_workers"] = 4
    verify = runner.test

    def test(*args):
        assert threading.current_thread() is threading.main_thread()
        return verify(*args)

    monkeypatch.setattr(runner, "test", test)
    gates.run_gates(cfg, tmp_path, spec, {}, 1)


def test_speed_bench_serial(tmp_path, monkeypatch):
    cfg = load_config()
    cfg["gates"]["parallel_workers"] = 4
    item = Store(tmp_path).item("example")
    monkeypatch.setattr(runner, "generate", lambda *a: dict(rc=0, sec=1, err="", public_mb=0))
    monkeypatch.setattr(runner, "measure", lambda *a: dict(values={}))

    class Measured(Exception):
        pass

    def bench(*args):
        assert threading.current_thread() is threading.main_thread()
        raise Measured

    monkeypatch.setattr(runner, "speed_bench", bench)
    with pytest.raises(Measured):
        stages_a.s6a_run(SimpleNamespace(cfg=cfg), item)


def test_cache_needs_verifier_match(tmp_path, monkeypatch):
    (tmp_path / "solution_cli.py").touch()
    (tmp_path / "tests/hidden/h").mkdir(parents=True)
    work = tmp_path / "work"
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "solution_cli.py").touch()

    def run(cfg, item, mounts, *args):
        cache = mounts[2][0]
        (cache / "h").mkdir()
        (cache / "_done.json").write_text('["h"]')
        return {"rc": 0}

    monkeypatch.setattr(runner.taskimage, "run", run)
    monkeypatch.setattr(runner, "test", lambda *a: {"rc": 0, "passed": True, "metrics": []})
    assert runner.cache_hidden_reference(load_config(), tmp_path, tmp_path, ref, work, 1) is None


def test_verifier_compares_reference_bytes(tmp_path):
    import subprocess
    import sys

    cache = tmp_path / "cache"
    (cache / "h").mkdir(parents=True)
    (cache / "h/value").write_text("different bytes")
    cli = tmp_path / "solution_cli.py"
    cli.write_text(runner._CHECK_HIDDEN_CACHE.replace("/probe_hidden_cache", str(cache)))
    (tmp_path / "_probe_reference.py").write_text(
        'import sys\nfrom pathlib import Path\n(Path(sys.argv[2]) / "value").write_text("actual output")\n'
        'print("CACHE_MATCH h", file=sys.stderr)\n')
    cmd = [sys.executable, str(cli), "h", str(tmp_path / "out")]
    mismatch = subprocess.run(cmd, capture_output=True, text=True)
    assert mismatch.returncode != 0
    (cache / "h/value").write_text("actual output")
    match = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert match.stderr.splitlines()[-1] == "CACHE_MATCH h"


def test_serial_probe_control_order(tmp_path, monkeypatch):
    calls = []

    def trial(cfg, task, gen, ref, work, tag, arm, prog, kind, name, *, identity=False):
        calls.append((name, identity))
        return {"files": ["a.csv"], "failed_non_resource": ["quality"], "reward": "1" if identity else "0"}

    monkeypatch.setattr(runner, "_probe_run", trial)
    monkeypatch.setattr(runner, "probe_scopes", lambda *args: [("hidden:A", "A"), ("hidden:B", "B")])
    runner.output_probe(load_config(), tmp_path, tmp_path, tmp_path, tmp_path, "hidden_garbage", True)
    assert calls == [("A", False), ("A", True), ("B", False)]
