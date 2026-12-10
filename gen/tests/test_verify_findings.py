import os

import pytest

from tbsgen import runner, templates_metrics, lessons, package


@pytest.mark.parametrize("kind", ["directory_link", "fifo"])
def test_generated_tree_rejects_nonregular(tmp_path, kind):
    public = tmp_path / "environment/data"
    public.mkdir(parents=True)
    if kind == "fifo":
        os.mkfifo(public / "entry")
    else:
        private = tmp_path / "tests/truth"
        private.mkdir(parents=True)
        (public / "entry").symlink_to(private)
    with pytest.raises(ValueError):
        runner.tree_hash(public)


def test_package_includes_authored_helpers(tmp_path):
    from tbsgen.config import load_config

    cfg = load_config()
    task, gen = tmp_path / "task", tmp_path / "gen"
    for rel in ("environment/data", "tests/truth", "tests/hidden"):
        (gen / rel).mkdir(parents=True)
    for rel in ("solution/solve.py", "instruction.md", "tests/test_outputs.py", "tests/conftest.py",
                "tests/scoring.py", "tests/criteria/score.py"):
        path = task / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rel}\n")
    staged = tmp_path / "s7-tests"
    runner._verifier_tests(cfg, task, gen, staged, "test_outputs.py")
    pkg = package.package(cfg, tmp_path, gen, {}, {})
    for source in (task / "tests").rglob("*.py"):
        rel = source.relative_to(task / "tests")
        assert (pkg / "tests" / rel).read_bytes() == (staged / rel).read_bytes() == source.read_bytes()


def test_joined_output_and_literal_session(tmp_path):
    (tmp_path / "grader.py").write_text(
        'out = Path("/app") / "output"\nout.rglob("*")\n'
        'subprocess.run(["python", entry], start_new_session=False)\n')
    assert {x["lesson"] for x in lessons.verifier_lint(tmp_path)} == {"S1", "S3"}


def test_packaged_verifier_requires_uid_change(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 1234)
    with pytest.raises(PermissionError):
        templates_metrics._sandbox_prepare(tmp_path, tmp_path)


def test_nested_public_manifest_order(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a/x.csv").touch()
    (tmp_path / "a.csv").touch()
    assert runner.public_manifest(tmp_path) == ["a.csv", "a/x.csv"]


def test_remeasured_threshold_requests_verifier(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tbsgen import stages_a
    from tbsgen.state import write_json
    old = {"score": {"threshold": 1, "direction": "<="}}
    new = {"score": {"threshold": 2, "direction": "<="}}
    write_json(tmp_path / "thresholds.json", {"thresholds": old})
    write_json(tmp_path / "S6A_measure.json", {})
    write_json(tmp_path / "_spec/spec.json", {})
    monkeypatch.setattr(stages_a, "set_thresholds", lambda *args: dict(thresholds=new, status="ok", separating=True))
    monkeypatch.setattr(stages_a, "s6b_decision", lambda *args: dict(rule=None, action="S6C"))
    it = SimpleNamespace(p=tmp_path.joinpath, state={}, advance=lambda *a, **kw: None, save=lambda: None)
    stages_a.s6b(SimpleNamespace(cfg={}), it)
    assert it.state.get("regen_6c")


def test_nested_authored_verifier_lint(tmp_path):
    helper = tmp_path / "criteria/helper.py"
    helper.parent.mkdir()
    helper.write_text('subprocess.run(["python", entry])')
    assert [(f["lesson"], f["file"]) for f in lessons.verifier_lint(tmp_path)] == [("S3", "criteria/helper.py")]
