import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tbsgen import probe_outputs, robust_probes


@pytest.mark.parametrize("control", [True, False])
@pytest.mark.parametrize("module", [probe_outputs, robust_probes])
def test_unmounted_cache_ignored(tmp_path, monkeypatch, control, module):
    if control and module is robust_probes:
        pytest.skip("identity controls use probe_outputs")
    (tmp_path / "cache/h").mkdir(parents=True)
    original = module.Path

    def path(value):
        return tmp_path / "cache" if value == "/probe_hidden_cache" else original(value)

    monkeypatch.setattr(module, "Path", path)
    monkeypatch.setattr(module.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid()))
    monkeypatch.setattr(sys, "argv", ["solution_cli.py", "/tests/hidden/h", str(tmp_path / "out")])
    calls = []
    monkeypatch.setattr(module.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    if module is probe_outputs:
        module.hidden_main("hidden_garbage", "h", identity=control)
    else:
        module.hidden_main('{"kind": "const", "file": "a.csv"}')
    assert len(calls) == 1
