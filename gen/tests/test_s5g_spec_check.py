"""S5G spec preflight: image.packages pins are normalised to import names, and the agent gets a checker that runs
the pipeline's own validate_spec (tbs-prod 2026-11-26..12-01: 128 spec_invalid drops after a full authoring job)."""
import json
import subprocess
import sys

import pytest

from tbsgen import codeagent
from tbsgen.config import load_config
from tbsgen.prompts_code import CODE_PROMPT_VERSION, LEGACY_CODE_PROMPT_VERSION, S5G_AUTHOR
from tbsgen.spec import normalize_image_packages, prepare_authored_spec, spec_checker_script, validate_spec
from tbsgen.state import read_json
from test_codeagent import _agent_item
from test_taskimage import BASE, DF
from test_unit import SPEC


@pytest.mark.parametrize("given,expected", [
    (["numpy==2.1.3", "scipy==1.14.1", "pandas==2.2.3"], ["numpy", "scipy", "pandas"]),
    (["jax==0.10.2", "jaxlib==0.10.2"], ["jax", "jaxlib"]),
    (["h5py>=3.11", "astropy ~= 6.1", "xarray[io]==2024.1; python_version>'3.9'"], ["h5py", "astropy", "xarray"]),
    (["numpy", "numpy==2.1.3"], ["numpy"]),
    (["sklearn", "skimage.io"], ["sklearn", "skimage.io"]),
    (["scikit-learn==1.5.2", "opencv-python-headless==4.10.0.84", "python-dateutil==2.9"], ["sklearn", "cv2", "dateutil"]),
    (["numpy==2.2.6", "some-unknown-dist==1.0"], ["numpy"]),   # no known import name: left out of the smoke test
    ([3, None], [3, None]),
])
def test_normalize_image_packages(given, expected):
    spec = {"image": {"base": BASE, "packages": list(given), "notes": "n"}}
    normalize_image_packages(spec)
    assert spec["image"]["packages"] == expected


def test_normalize_leaves_other_shapes_alone():
    for spec in ({}, {"image": "x"}, {"image": {"packages": "numpy==1"}}, [], None):
        assert normalize_image_packages(spec) == []


def _image_spec(**image):
    return dict(json.loads(json.dumps(SPEC)), generator_assumptions=[], data_formats=["h5"],
                image=dict(dict(base=BASE, packages=["h5py"], notes="HDF5 reader"), **image))


@pytest.mark.parametrize("images", [True, False])
@pytest.mark.parametrize("case", ["ok", "pins", "no_hidden_truth", "bad_base", "bad_json"])
def test_checker_script_agrees_with_the_pipeline(tmp_path, images, case):
    """The agent-side checker is the pipeline's validate_spec: same verdict, same errors."""
    cfg = load_config()
    version = CODE_PROMPT_VERSION if images else LEGACY_CODE_PROMPT_VERSION
    spec = _image_spec()
    if case == "pins":
        spec["image"]["packages"] = ["h5py==3.11.0", "numpy==2.1.3"]
    elif case == "no_hidden_truth":
        spec["depgraph"]["nodes"] = [dict(n, provision="derive") if n.get("provision") == "hidden_truth" else n
                                     for n in spec["depgraph"]["nodes"]]
    elif case == "bad_base":
        spec["image"]["base"] = "python:latest"
    script = tmp_path / "check_spec.py"
    script.write_text(spec_checker_script(cfg["spec"]["allowed_forms"], version, images))
    out = tmp_path / "out"
    (out / "_spec").mkdir(parents=True)
    (out / "task" / "environment").mkdir(parents=True)
    (out / "task" / "environment" / "Dockerfile").write_text(DF)
    path = out / "_spec" / "spec.json"
    path.write_text("{not json" if case == "bad_json" else json.dumps(spec))
    r = _run_checker(script, path)
    if case == "bad_json":
        assert r.returncode == 1 and "not readable JSON" in r.stdout
        return
    expected = json.loads(json.dumps(spec))
    prepare_authored_spec(expected, version, images, authored=True)
    errs = validate_spec(expected, cfg)
    assert (r.returncode == 0) == (not errs), r.stdout + r.stderr
    for e in errs:
        assert f"- {e}" in r.stdout
    if case == "pins":
        assert not errs and "will be read as 'numpy'" in r.stdout
    if case == "ok":
        assert r.stdout.strip().endswith("OK: spec.json passes the pipeline's spec check")
    if case in ("no_hidden_truth",):
        assert errs


def _run_checker(script, path):
    # tbsgen is made unimportable: the container has a bare python3 and no tbsgen
    boot = ("import runpy, sys; sys.modules['tbsgen'] = None; sys.argv = sys.argv[1:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')")
    return subprocess.run([sys.executable, "-I", "-c", boot, str(script), str(path)], capture_output=True, text=True,
                          timeout=60)


def test_checker_has_no_module_level_package_imports():
    src = spec_checker_script(["PROG"], CODE_PROMPT_VERSION, True)
    assert not [l for l in src.splitlines() if l.startswith(("from .", "import tbsgen", "from tbsgen"))]
    compile(src, "check_spec.py", "exec")


def _files(spec, dockerfile=True):
    files = dict.fromkeys(codeagent.agent_output_files("S5G"), "fixture")
    files.update({"_spec/spec.json": json.dumps(spec), "_spec/author_code.json": '{"package_names":["FastSmoother"]}',
                  "report.md": "fixture"})
    if dockerfile:
        files["task/environment/Dockerfile"] = DF
    return files


def test_s5g_keeps_a_spec_whose_only_fault_was_pinned_packages(tmp_path, monkeypatch):
    spec = dict(_image_spec(packages=["h5py==3.11.0", "numpy==2.1.3"]), method_names=["FastSmoother"])
    P, it, _ = _agent_item(tmp_path, monkeypatch, _files(spec), stage="S5G")
    P.cfg["taskimage"]["enabled"] = True
    P.run(max_steps=2, until="S5G")
    st = it.load().state
    assert st["stage"] != "S5G" and st["status"] != "dropped", (st, read_json(it.p("_spec", "spec_errors.json")))
    assert read_json(it.p("_spec", "spec_errors.json")) == []
    assert read_json(it.p("_spec", "spec.json"))["image"]["packages"] == ["h5py", "numpy"]
    assert any(e["kind"] == "s5g_spec_normalized" for e in P.store.events())


def test_s5g_still_drops_a_structurally_invalid_spec(tmp_path, monkeypatch):
    spec = dict(_image_spec(packages=["h5py==3.11.0"]), method_names=["FastSmoother"])
    spec["depgraph"] = dict(spec["depgraph"], nodes=[n for n in spec["depgraph"]["nodes"] if n.get("kind") != "deliverable"])
    P, it, _ = _agent_item(tmp_path, monkeypatch, _files(spec), stage="S5G")
    P.cfg["taskimage"]["enabled"] = True
    P.run(max_steps=2, until="S5G")
    st = it.load().state
    assert st["status"] == "dropped" and st["reason"] == "spec_invalid"
    assert "no deliverable node" in read_json(it.p("_spec", "spec_errors.json"))


def test_s5g_job_ships_the_checker_and_the_prompt_requires_it(tmp_path, monkeypatch):
    P, it, _ = _agent_item(tmp_path, monkeypatch, {}, stage="S5G")
    P.cfg["taskimage"]["enabled"] = True
    P.step(it)
    rec = read_json(it.p("S5G/run.json"))
    assert rec["prompt_version"] == CODE_PROMPT_VERSION
    staged = it.p("S5G", "task") if not rec.get("task") else __import__("pathlib").Path(rec["task"])
    checker = staged / "environment/work/contract/check_spec.py"
    assert checker.is_file()
    assert "python3 /work/contract/check_spec.py /app/out/_spec/spec.json" in (staged / "instruction.md").read_text()
    assert "check_spec.py" in S5G_AUTHOR


def test_reset_reaccepts_a_dropped_job_without_a_new_launch(tmp_path, monkeypatch):
    """Recovery of earlier spec_invalid drops: `tbsgen reset --stage S5G` re-judges the finished job's saved output
    with the current rules; no second authoring job is launched."""
    import tbsgen.stages_a as A
    spec = dict(_image_spec(packages=["h5py==3.11.0", "numpy==2.1.3"]), method_names=["FastSmoother"])
    P, it, launcher = _agent_item(tmp_path, monkeypatch, _files(spec), stage="S5G")
    P.cfg["taskimage"]["enabled"] = True
    real = A.prepare_authored_spec

    def old_rules(s, *a):                         # before this change: pins were not normalised
        packages = list(s["image"]["packages"])
        real(s, *a)
        s["image"]["packages"] = packages
        return []
    monkeypatch.setattr(A, "prepare_authored_spec", old_rules)
    P.run(max_steps=2, until="S5G")
    st = it.load().state
    assert st["status"] == "dropped" and st["reason"] == "spec_invalid"       # the old behaviour
    assert len(launcher.calls) == 1
    monkeypatch.setattr(A, "prepare_authored_spec", real)
    with it.operator_lock():
        it.state.update(stage="S5G", status="active")
        it.state.pop("reason", None)
        it.save()
    P.run(max_steps=2, until="S5G")
    st = it.load().state
    assert st["status"] != "dropped" and st["stage"] != "S5G", st
    assert len(launcher.calls) == 1                                           # same job, no new spend
    assert read_json(it.p("_spec", "spec.json"))["image"]["packages"] == ["h5py", "numpy"]
