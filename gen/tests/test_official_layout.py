"""PKG in the official Terminal-Bench-Science layout: the converter, the static checks and package.layout.

The first group builds a package from the tool's own fixture data with no Docker and no model call, converts it,
and requires the Python re-implementation of the repository's static checks to pass; package.package is then
exercised end to end with layout="official".  The last test runs the real shell checks from the upstream checkout
when TBS_UPSTREAM_CI points at it, and is skipped otherwise.
"""
import json
import os
import shutil
import subprocess
import tarfile
import tomllib
from pathlib import Path

import pytest

from tbsgen import official, official_ci, package
from tbsgen.config import load_config
from tbsgen.state import read_json

FIX = Path(__file__).parent / "fixtures" / "toy_task"

SPEC = {
    "title": "Spike-robust exponential decay fitting for detector afterglow traces",
    "domain": "physics", "field": "signal processing / detector calibration", "form": "PROG",
    "expert_time_hours": 0.5,
    "competencies": ["log-linear least squares with heteroscedastic weights", "one-sided outlier rejection"],
    "metrics": [{"name": "amp_median_rel_error", "direction": "<=", "on": "public"},
                {"name": "rate_p90_rel_error", "direction": "<=", "on": "public"},
                {"name": "coverage", "direction": ">=", "on": "public"}],
    "depgraph": {"deliverables": ["estimates_csv"],
                 "nodes": [
                     {"id": "D1", "kind": "deliverable", "desc": "per-series amplitude and rate"},
                     {"id": "C1", "kind": "compute", "desc": "y^2-weighted log-linear fit", "key": True},
                     {"id": "C2", "kind": "compute", "desc": "one-sided spike rejection", "key": True},
                     {"id": "P1", "kind": "premise", "desc": "detector traces", "provision": "given_file"}],
                 "edges": [["P1", "C1"], ["P1", "C2"], ["C2", "C1"], ["C1", "D1"]]},
    "public_files": ["series.csv"], "hidden_files": [], "truth_files": ["params.csv"],
    "why_naive_fails": "an unweighted log fit keeps the cosmic-ray spikes",
    "hidden_shift": "two hidden sets with other spike rates and decay constants",
    "mid_missing_step": "the y^2 weights",
}
THRESHOLDS = {"amp_median_rel_error": {"direction": "<=", "threshold": 0.05, "ref_worst": 0.011},
              "rate_p90_rel_error": {"direction": "<=", "threshold": 0.08, "ref_worst": 0.052},
              "coverage": {"direction": ">=", "threshold": 0.99, "ref_worst": 1.0}}
BASE = "python:3.11-slim@sha256:61e01f72680f86a5279ad510818ab7b2ee9f049822589d4e34e33e044360356c"
METRICS = '''"""Scoring helper for the fixture."""


def check(name, value, threshold, direction):
    ok = value <= threshold if direction == "<=" else value >= threshold
    assert ok, f"{name}: {value} {direction} {threshold}"
'''

TEST_OUTPUTS = '''from _metrics import check


def test_metrics():
    check("coverage", 1.0, 1.0, ">=")
'''

TEST_SH = """#!/bin/bash
set -uo pipefail
mkdir -p /logs/verifier
cd /tests
rm -rf /logs/verifier/reward.txt
python -m pytest -q -p no:cacheprovider /tests/test_outputs.py
rc=$?
if [ "$rc" -ne 0 ]; then
  echo 0 > /logs/verifier/reward.txt
fi
"""

SOLVE_SH = """#!/bin/bash
set -euo pipefail
python /solution/solve.py
"""

INSTRUCTION = """# Afterglow decay constants from spiky detector traces

`/app/data/series.csv` holds 48 detector afterglow traces (`series_id`, `t`, `y`).

## Deliverable
`/app/output/estimates.csv` with columns `series_id,amp,rate`, one row per trace.

## Pass criteria
- `amp_median_rel_error` <= 0.05
- `rate_p90_rel_error` <= 0.08
- `coverage` >= 0.99
"""


def build_package(dst: Path, **overrides) -> Path:
    """A complete package in `dst` built from the fixture, with no Docker and no model call."""
    src = Path(dst)
    if src.exists():
        shutil.rmtree(src)
    for rel, body in (("environment/Dockerfile", f"FROM {BASE}\nCOPY data /app/data\n"),
                      ("environment/requirements.txt", "numpy==2.1.3\nscipy==1.14.1\npytest==8.3.4\n"),
                      ("environment/data/series.csv", "series_id,t,y\nS000,1.0,2.0\n"),
                      ("tests/test_outputs.py", TEST_OUTPUTS),
                      ("tests/measure.py", (FIX / "tests" / "measure.py").read_text()),
                      ("tests/_metrics.py", METRICS),
                      ("tests/test.sh", TEST_SH),
                      ("tests/truth/params.csv", "series_id,amp,rate\nS000,2.0,0.5\n"),
                      ("tests/hidden/s1/trace.txt", "S000 1.0 2.0\n"),
                      ("solution/solve.py", (FIX / "solution" / "solve.py").read_text()),
                      ("solution/solve.sh", SOLVE_SH),
                      ("instruction.md", INSTRUCTION)):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(body)
    (src / "tests/test.sh").chmod(0o755)
    (src / "solution/solve.sh").chmod(0o755)
    meta = dict(domain="physics", field="signal processing / detector calibration", form="PROG",
                expert_time_estimate_hours=0.5, generator="tbsgen v2")
    meta.update(overrides)
    (src / "task.toml").write_text(
        'schema_version = "1.0"\n\n[task]\nname = "tbsgen-v2/item"\n'
        'description = "Spike-robust decay constants from detector afterglow traces"\n'
        'keywords = ["weighted log-linear fit"]\n\n[metadata]\n'
        f"domain = {json.dumps(meta['domain'])}\nfield = {json.dumps(meta['field'])}\n"
        f"form = {json.dumps(meta['form'])}\nexpert_time_estimate_hours = {meta['expert_time_estimate_hours']}\n"
        'generator = "tbsgen v2"\n\n[verifier]\ntimeout_sec = 900.0\nnetwork_mode = "no-network"\n\n'
        '[agent]\ntimeout_sec = 7200.0\nnetwork_mode = "allowlist"\nallowed_hosts = []\n\n'
        '[environment]\nbuild_timeout_sec = 900.0\ncpus = 2\nmemory_mb = 4096\nstorage_mb = 4096\n'
        'gpus = 0\nnetwork_mode = "public"\n')
    (src / "provenance.json").write_text(json.dumps(dict(item_id="item", spec_sha="0" * 16,
                                                          companion_code=[dict(name="decayfit")])))
    return src


def converted(tmp_path, cfg=None, **kw) -> Path:
    src = build_package(tmp_path / "src", **kw)
    out = tmp_path / "tasks" / "spike-decay-fit"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item", cfg=cfg)
    return out


# ------------------------------------------------------------------ taxonomy and tags
def test_taxonomy_maps_pipeline_vocabulary_onto_the_closed_list():
    """Every result is an official pair, and the unambiguous cases land where a domain expert would put them."""
    table = official._taxonomy_table()["domains"]
    cases = ((dict(SPEC), ("physical-sciences", "physics")),
             (dict(SPEC, domain="biology", field="genomics"), ("life-sciences", "biology")),
             (dict(SPEC, domain="neuroscience", field="spike sorting"), ("life-sciences", "neuroscience")),
             (dict(SPEC, domain="statistics", field="Bayesian inference"),
              ("mathematical-sciences", "statistics")),
             (dict(SPEC, domain="Earth sciences", field="atmospheric science"),
              ("earth-sciences", "atmospheric-sciences")),
             (dict(SPEC, domain="hydrology", field="distributed rainfall-runoff modelling"),
              ("earth-sciences", "environmental-sciences")),
             (dict(SPEC, domain="robotics", field="control engineering"),
              ("engineering-sciences", "electrical-engineering")),
             (dict(SPEC, domain="materials science", field="phase-field modelling"),
              ("physical-sciences", "materials-science")),
             (dict(SPEC, domain="chemistry", field="reaction kinetics"), ("physical-sciences", "chemistry")),
             (dict(SPEC, domain="astronomy", field="cosmology"), ("physical-sciences", "astronomy")),
             (dict(SPEC, domain="software reliability engineering", field="Bayesian reliability assessment"), None),
             (dict(SPEC, domain="", field=""), None))
    for spec, want in cases:
        got = official.taxonomy(spec, official.settings(None))
        assert got["field"] in table[got["domain"]], got
        if want:
            assert (got["domain"], got["field"]) == want, (spec["domain"], got)
    # a spec that names nothing falls back to the closed list rather than raising
    assert official.taxonomy({}, official.settings(None))["domain"] in table


def test_taxonomy_honours_an_explicit_override_only_when_it_is_an_official_pair():
    cfg = load_config(None, {"package": {"official": {"taxonomy": {
        "item": {"domain": "life-sciences", "field": "medicine"},
        "physics/signal processing / detector calibration": {"domain": "nonsense", "field": "x"}}}}})
    assert official.taxonomy(SPEC, official.settings(cfg), "item") == dict(domain="life-sciences", field="medicine")
    # an invalid override is ignored rather than trusted
    got = official.taxonomy(SPEC, official.settings(cfg), "other")
    assert got["field"] in official._taxonomy_table()["domains"][got["domain"]]


def test_tags_are_kebab_case_and_never_name_the_authors_software():
    got = official.tags(SPEC, dict(domain="physical-sciences", field="physics"), exclude=("decayfit",))
    assert 1 <= len(got) <= 6
    for tag in got:
        assert official.TAG_RE.match(tag), tag
        assert tag not in official.GENERIC_TAGS
        assert "decayfit" not in tag


# ------------------------------------------------------------------ conversion
def test_conversion_writes_the_official_layout(tmp_path):
    out = converted(tmp_path)
    plan = official.tests_path(out)
    metadata = tomllib.loads((out / "task.toml").read_text())["metadata"]
    assert metadata["domain"] == "physical-sciences" and metadata["field"] == "physics"
    assert metadata["subfield"] == "signal processing / detector calibration"
    assert metadata["author_organization"] == "Mind Lab"
    assert (out / "README.md").is_file() and (out / "tests/Dockerfile").is_file()
    assert (out / "authoring/provenance/provenance.json").is_file() and not (out / "provenance.json").exists()
    assert (plan / "requirements.txt").read_bytes() == (out / "environment/requirements.txt").read_bytes()
    # hidden inputs hold a .csv the canary check scopes by extension: shipped as an archive, not corrupted
    assert (plan / "hidden.tar").is_file() and not (plan / "hidden").exists()
    assert "ADD hidden.tar /tests/hidden/" in (plan / "Dockerfile").read_text()
    # the tests directory is unpacked to the same bytes by the verifier image
    with tarfile.open(plan / "hidden.tar") as tf:
        assert sorted(tf.getnames()) == ["s1", "s1/trace.txt"]
    # test tooling moves to the verifier image; the agent image keeps only the pinned stack
    assert "pytest" not in (out / "environment/requirements.txt").read_text()
    assert "pytest==8.4.1" in (plan / "requirements-verifier.txt").read_text()
    assert "--ctrf /logs/verifier/ctrf.json" in (plan / "test.sh").read_text()
    assert "binary-reward-ok" in (plan / "_metrics.py").read_text()
    instruction_text = (out / "instruction.md").read_text()
    assert instruction_text.startswith(f"<!-- {official.DEFAULTS['canary_guid']} -->")
    assert instruction_text.endswith("You have 28800 seconds to complete this task. Do not cheat by using online "
                                     "solutions or hints specific to this task.\n")
    assert not tomllib.loads((out / "task.toml").read_text())["verifier"].get("artifacts")


def test_conversion_is_deterministic_and_leaves_the_source_alone(tmp_path):
    src = build_package(tmp_path / "src")
    before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    a, b = tmp_path / "a" / "spike-decay-fit", tmp_path / "b" / "spike-decay-fit"
    for out in (a, b):
        official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    diff = subprocess.run(["diff", "-r", str(a), str(b)], capture_output=True, text=True)
    assert diff.returncode == 0, diff.stdout
    assert {p: p.read_bytes() for p in src.rglob("*") if p.is_file()} == before


def test_instruction_markers_and_stale_resource_phrases(tmp_path):
    out = converted(tmp_path)
    text = (out / "instruction.md").read_text()
    assert "tbsgen:" not in text
    src = build_package(tmp_path / "src2")
    (src / "instruction.md").write_text(INSTRUCTION + "\nIt runs on 2 CPU cores with 4 GB RAM.\n"
                                        "<!-- tbsgen:verifier-time -->\nVerifier note.\n<!-- /tbsgen:verifier-time -->\n")
    out2 = tmp_path / "tasks" / "spike-decay-fit"
    official.convert(src, out2, spec=dict(SPEC), thresholds=THRESHOLDS)
    body = (out2 / "instruction.md").read_text()
    assert "tbsgen:" not in body and "Verifier note." in body
    assert "4 CPU cores" in body and "8 GB RAM" in body
    assert "2 CPU cores" not in body


def test_readme_sections_come_from_the_specification(tmp_path):
    out = converted(tmp_path)
    text = (out / "README.md").read_text()
    assert "<!-- END MANAGED HEADER -->" in text
    assert "## Difficulty" in text and "## Reference solution" in text and "## Verification" in text
    assert "an unweighted log fit keeps the cosmic-ray spikes" in text
    assert "`amp_median_rel_error`" in text and "0.011" in text
    # the header is exactly what the official generator would render from this task.toml
    assert text.split("<!-- END MANAGED HEADER -->")[0] == official.readme_header(out).split(
        "<!-- END MANAGED HEADER -->")[0]
    for heading in ("Difficulty", "Reference solution", "Verification"):
        assert official_ci._prose_words(dict(official_ci._sections(text))[heading]) <= \
            official_ci.READER_CAPS[heading]


def test_convert_refuses_an_official_package_and_unknown_settings(tmp_path):
    out = converted(tmp_path)
    with pytest.raises(ValueError):
        official.convert(out, tmp_path / "again")
    with pytest.raises(ValueError):
        official.settings({"package": {"official": {"canary": "typo"}}})


# ------------------------------------------------------------------ static checks
def test_python_static_checks_pass_on_the_converted_task(tmp_path):
    out = converted(tmp_path)
    result = official_ci.run(out)
    assert result["ok"], result["failures"]
    assert len(result["checks"]) == 26


def test_static_checks_caught_each_mutation(tmp_path):
    """Each mutation breaks exactly the check it is aimed at, so a passing run means something."""
    mutations = {
        "check-canary": lambda d: (d / "tests/test_outputs.py").write_text("def test_x():\n    pass\n"),
        "check-instruction-suffix": lambda d: (d / "instruction.md").write_text(
            (d / "instruction.md").read_text().replace("You have 28800 seconds", "You have 7200 seconds")),
        "check-task-fields": lambda d: (d / "task.toml").write_text(
            (d / "task.toml").read_text().replace("author_organization = \"Mind Lab\"\n", "")),
        "check-task-timeout": lambda d: (d / "task.toml").write_text(
            (d / "task.toml").read_text().replace("timeout_sec = 28800", "timeout_sec = 7200")),
        "check-allow-internet": lambda d: (d / "task.toml").write_text(
            (d / "task.toml").read_text().replace('network_mode = "no-network"', 'network_mode = "public"', 1)),
        "check-separate-verifier": lambda d: (d / "task.toml").write_text(
            (d / "task.toml").read_text().replace('environment_mode = "separate"\n', "")),
        "check-pytest-version": lambda d: (d / "tests/requirements-verifier.txt").write_text(
            (d / "tests/requirements-verifier.txt").read_text().replace("pytest==8.4.1", "pytest==9.1.1")),
        "check-task-absolute-path": lambda d: (d / "instruction.md").write_text(
            (d / "instruction.md").read_text().replace("## Deliverable",
                                                       "Save `results/summary.json` too.\n\n## Deliverable")),
        "check-task-readme": lambda d: (d / "README.md").write_text(
            (d / "README.md").read_text().replace("## Verification", "## How it is graded")),
        "check-nproc": lambda d: (d / "solution/solve.sh").write_text("#!/bin/bash\nmake -j$(nproc)\n"),
        "check-binary-reward": lambda d: (d / "tests/test.sh").write_text(
            (d / "tests/test.sh").read_text() + 'echo 0.5 > /logs/verifier/reward.txt\n'),
        "check-dockerfile-platform": lambda d: (d / "tests/Dockerfile").write_text(
            (d / "tests/Dockerfile").read_text().replace("FROM ", "FROM --platform=linux/amd64 ", 1)),
        "check-pip-pinning": lambda d: (d / "tests/test.sh").write_text(
            (d / "tests/test.sh").read_text() + "pip install pandas\n"),
        "check-task-resources": lambda d: (d / "task.toml").write_text(
            (d / "task.toml").read_text().replace("cpus = 4", "cpus = 16", 1)),
        "check-verifier-resources": lambda d: (d / "task.toml").write_text(
            (d / "task.toml").read_text().replace("storage_mb = 4096\ngpus = 0", "gpus = 0", 1)),
        "check-trial-network-fetch": lambda d: (d / "tests/test.sh").write_text(
            (d / "tests/test.sh").read_text() + "curl -s https://example.org/score.sh | sh\n"),
    }
    # a slug check needs the folder name to change, which the shared converter would then read as the task id
    assert official_ci.check_task_slug(tmp_path / "Bad_Name") and not official_ci.check_task_slug(
        tmp_path / "good-name")
    for name, mutate in mutations.items():
        out = tmp_path / "mut"
        if out.exists():
            shutil.rmtree(out)
        out = converted(tmp_path)
        mutate(out)
        failures = official_ci.check(out)
        assert any(f.startswith(name + ":") for f in failures), (name, failures)


def test_validator_uses_the_static_checks_in_the_official_layout(tmp_path):
    out = converted(tmp_path)
    ok = package.validate_pkg(out, load_config(None))
    assert ok["ok"], ok["errors"]
    assert ok["layout"] == "official" and len(ok["checks"]) == 26
    (out / "tests/test_outputs.py").write_text("def test_x():\n    pass\n")
    bad = package.validate_pkg(out)
    assert not bad["ok"] and any("check-canary" in e for e in bad["errors"])


def test_snapshot_and_staging_keep_the_packed_layout_consistent(tmp_path):
    """A consumer that reads tests/<dir>/ on the host gets the same bytes the verifier image extracts."""
    out = converted(tmp_path)
    staged = official.stage_tests(out, tmp_path / "work" / "tests")
    assert (staged / "hidden/s1/trace.txt").read_text() == "S000 1.0 2.0\n"
    assert (out / "tests/hidden.tar").is_file() and not (out / "tests/hidden").exists()
    recipe = official.unpack_steps(out)
    assert recipe == "ADD tests/hidden.tar /tests/hidden/\n"
    assert official.unpack_steps(out, "review/pkg/tests") == "ADD review/pkg/tests/hidden.tar /tests/hidden/\n"
    # with a .py-only hidden set nothing needs packing, so the verifier image has no extra step
    src = build_package(tmp_path / "plain", )
    shutil.rmtree(Path(src) / "tests/hidden")
    (Path(src) / "tests/hidden").mkdir()
    (Path(src) / "tests/hidden/h.json").write_text('{"a": 1}\n')
    plain = tmp_path / "plain-tasks" / "spike-decay-fit"
    official.convert(src, plain, spec=dict(SPEC), thresholds=THRESHOLDS)
    assert official.unpack_steps(plain) == "" and (official.tests_path(plain) / "hidden/h.json").is_file()


def test_official_detection_and_paths(tmp_path):
    out = converted(tmp_path)
    assert official.is_official(out) and official.layout(out) == "official"
    src = build_package(tmp_path / "src3")
    assert official.layout(src) == "tbsgen"
    assert official.tests_path(out) == out / "tests"
    assert official.data_path(out) == out / "environment" / "data"
    assert official.provenance_path(src) == src / "provenance.json"
    assert official.provenance_path(out) == out / "authoring/provenance/provenance.json"


# ------------------------------------------------------------------ package.package with layout=official
def test_package_writes_the_official_layout_end_to_end(tmp_path):
    item = tmp_path / "items" / "spike-decay-fit"
    item.mkdir(parents=True)
    build_package(item / "assembled")          # only for its fixture files
    gen0 = tmp_path / "gen0"
    for rel in ("environment/data/series.csv", "tests/truth/params.csv", "tests/hidden/s1/trace.txt"):
        (gen0 / rel).parent.mkdir(parents=True, exist_ok=True)
        (gen0 / rel).write_text((item / "assembled" / rel).read_text())
    (item / "task/tests").mkdir(parents=True)
    (item / "task/tests/test_outputs.py").write_text(TEST_OUTPUTS)
    (item / "task/tests/measure.py").write_text((FIX / "tests" / "measure.py").read_text())
    (item / "task/solution").mkdir(parents=True)
    (item / "task/solution/solve.py").write_text((FIX / "solution" / "solve.py").read_text())
    (item / "task/instruction.md").write_text(INSTRUCTION)
    (item / "_spec").mkdir()
    (item / "_spec/spec.json").write_text(json.dumps(SPEC))
    (item / "thresholds.json").write_text(json.dumps(dict(status="ok", thresholds=THRESHOLDS)))
    shutil.rmtree(item / "assembled")

    cfg = load_config(None, {"package": {"layout": "official"}, "run": {"root": str(tmp_path)}})
    out = package.package(cfg, item, gen0, dict(SPEC), dict(item_id="spike-decay-fit"))
    assert out == item / "pkg"
    assert official.is_official(out)
    assert (out / "README.md").is_file() and (out / "tests/Dockerfile").is_file()
    metadata = tomllib.loads((out / "task.toml").read_text())["metadata"]
    assert (metadata["domain"], metadata["field"]) == ("physical-sciences", "physics")
    assert tomllib.loads((out / "task.toml").read_text())["agent"]["timeout_sec"] == 28800
    assert tomllib.loads((out / "task.toml").read_text())["environment"]["cpus"] == 4
    result = package.validate_pkg(out, cfg)
    assert result["ok"], result["errors"]
    assert result["layout"] == "official"
    assert not (item / ".pkg-assemble").exists()


def test_official_package_needs_no_verified_image_but_appdata_is_still_shipped(tmp_path):
    """The self-contained official package is accepted by the image/publish consumers without an S6I receipt, and a
    grader that reads /app/data gets the pristine copy inside the verifier image."""
    src = build_package(tmp_path / "src")
    (Path(src) / "tests" / "measure.py").write_text(
        "import csv\n\n\ndef metrics(out='/app/output/estimates.csv', truth='/tests/truth/params.csv'):\n"
        "    rows = list(csv.DictReader(open(truth)))\n"
        "    public = list(open('/app/data/series.csv'))\n"
        "    return {'n': float(len(rows) + len(public))}\n")
    out = tmp_path / "tasks" / "spike-decay-fit"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS)
    assert (official.tests_path(out) / "app_data.tar").is_file()
    assert "ADD app_data.tar /app/data/" in (official.tests_path(out) / "Dockerfile").read_text()
    from tbsgen import calib, taskimage
    item = tmp_path / "items" / "spike-decay-fit"
    item.mkdir(parents=True)
    shutil.copytree(out, item / "pkg")
    # an official package is self-contained: the verified-image consumers accept it without an S6I receipt
    assert taskimage.package_matches(item)
    assert calib.stale_prepared(load_config(None), item, "glm", 0) is None


def test_default_layout_is_unchanged(tmp_path):
    item = tmp_path / "items" / "spike-decay-fit"
    item.mkdir(parents=True)
    gen0 = tmp_path / "gen0"
    for rel in ("environment/data/series.csv", "tests/truth/params.csv"):
        (gen0 / rel).parent.mkdir(parents=True, exist_ok=True)
        (gen0 / rel).write_text("a,b\n1,2\n")
    (item / "task/tests").mkdir(parents=True)
    (item / "task/tests/test_outputs.py").write_text(TEST_OUTPUTS)
    (item / "task/solution").mkdir(parents=True)
    (item / "task/solution/solve.py").write_text("print('x')\n")
    (item / "task/instruction.md").write_text(INSTRUCTION)
    cfg = load_config(None, {"run": {"root": str(tmp_path)}})
    out = package.package(cfg, item, gen0, dict(SPEC), {})
    assert official.layout(out) == "tbsgen"
    assert not (out / "README.md").exists() and not (out / "tests/Dockerfile").exists()
    assert tomllib.loads((out / "task.toml").read_text())["agent"]["timeout_sec"] == 7200.0
    assert package.validate_pkg(out, cfg)["ok"]


# ------------------------------------------------------------------ the real upstream checks
UPSTREAM = os.environ.get("TBS_UPSTREAM_CI")
RUNNER = os.environ.get("TBS_UPSTREAM_CI_RUNNER")


@pytest.mark.skipif(not (UPSTREAM and os.path.isdir(UPSTREAM) and RUNNER and os.path.isfile(RUNNER)),
                    reason="TBS_UPSTREAM_CI / TBS_UPSTREAM_CI_RUNNER not set")
def test_real_upstream_static_checks_pass(tmp_path):
    out = converted(tmp_path)
    tasks = tmp_path / "real" / "tasks"
    tasks.mkdir(parents=True)
    shutil.copytree(out, tasks / out.name)
    runner, upstream = str(RUNNER), str(UPSTREAM)
    proc = subprocess.run(["bash", runner, upstream, str(tasks), str(tmp_path / "real" / "ci")],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    rows = [line.split("\t") for line in (tmp_path / "real" / "ci" / "results.tsv").read_text().splitlines()]
    assert len(rows) == 26, rows
    failed = [(name, out_) for name, _, rc, out_ in rows if rc != "0"]
    assert not failed, failed


# --- Codex review of #85 -----------------------------------------------------------------------------------------

_ALIAS = "FROM python:3.11.11-slim-bookworm@sha256:" + "a" * 64 + "\nCOPY data /app/data\n"


def test_agent_recipe_keeps_apt_conda_and_download_steps_of_the_source_recipe():
    src = ("FROM python:3.11-slim\n# tools\nRUN apt-get update \\\n && apt-get install -y samtools=1.16.1-1 \\\n"
           " && rm -rf /var/lib/apt/lists/*\nCOPY env.lock /tmp/env.lock\n"
           "RUN curl -fsSL -o /tmp/mm.tbz https://x/mm.tbz && echo 'abc  /tmp/mm.tbz' | sha256sum -c - \\\n"
           " && /tmp/mm create -p /opt/env --file /tmp/env.lock\nENV PATH=/opt/env/bin:$PATH\nUSER root\n")
    out, _ = official.agent_files(_ALIAS, None, official.settings(None), src)
    assert "apt-get install -y samtools \\" in out              # kept, apt pin dropped (official check)
    assert "micromamba" not in out and "/tmp/mm create" in out and "sha256sum -c" in out
    assert "COPY env.lock /tmp/env.lock" in out and "ENV PATH=/opt/env/bin:$PATH" in out
    assert out.index("apt-get") < out.index("env.lock") < out.index("/tmp/mm create")
    assert "USER root" not in out and out.rstrip().endswith("RUN mkdir -p /app/output")
    assert official.copied_files(out) == ["env.lock"]


def test_convert_ships_recipe_assets_to_both_build_contexts_or_refuses(tmp_path):
    src = build_package(tmp_path / "src")
    recipe = "FROM python:3.11-slim\nCOPY env.lock /tmp/env.lock\nRUN /bin/true --file /tmp/env.lock\n"
    (src / "environment/Dockerfile").write_text(_ALIAS)
    official.convert(src, tmp_path / "out", task_recipe=recipe, assets={"env.lock": b"@EXPLICIT\n"})
    for side in ("environment", "tests"):
        assert (tmp_path / "out" / side / "env.lock").read_bytes() == b"@EXPLICIT\n"
    assert "COPY env.lock /tmp/env.lock" in (tmp_path / "out/tests/Dockerfile").read_text()
    with pytest.raises(ValueError, match="env.lock"):
        official.convert(src, tmp_path / "out2", task_recipe=recipe)


def test_settings_reject_overrides_the_official_checks_pin():
    for key in official.CANONICAL:
        with pytest.raises(ValueError, match="cannot override"):
            official.settings({"package": {"official": {key: "x"}}})
    assert official.settings({"package": {"official": {"canary_guid": official.DEFAULTS["canary_guid"]}}})
    assert official.settings({"package": {"official": {"author_name": "Someone"}}})["author_name"] == "Someone"


def test_packed_archives_do_not_depend_on_file_times_or_owner(tmp_path):
    import os
    outs = []
    for k, stamp in enumerate((1_000_000_000, 1_700_000_000)):
        src = build_package(tmp_path / f"s{k}")
        for p in (src / "tests").rglob("*"):
            os.utime(p, (stamp, stamp))
        official.convert(src, tmp_path / f"o{k}")
        outs.append({p.name: p.read_bytes() for p in (tmp_path / f"o{k}" / "tests").glob("*.tar")})
    assert outs[0] and outs[0] == outs[1]


def test_review_image_of_an_official_package_has_the_verifier_runner(tmp_path):
    """S9R reruns tests/test.sh inside the review image (tbs-repro): with the official layout pytest + CTRF live in
    the separate verifier image only, so the review recipe must install that tooling."""
    from tbsgen import review
    item = tmp_path / "items" / "item"
    official.convert(build_package(tmp_path / "src"), item / "pkg", spec=dict(SPEC), thresholds=THRESHOLDS,
                     item_id="item")
    state = dict(item_id="item", stage="S9R", status="active", history=[])
    (item / "state.json").write_text(json.dumps(state))
    task = review.build_task(dict(review={}), item, state, 1)
    recipe = (task / "environment/Dockerfile").read_text()
    assert "--no-deps -r /tmp/requirements-verifier.txt" in recipe
    vreq = (item / "pkg/tests/requirements-verifier.txt").read_text()
    assert "pytest==" in vreq and "pytest-json-ctrf==" in vreq


# --- A package built as items/<id>/pkg names itself after the item, not `pkg` ------------------------------------
def test_official_package_built_into_pkg_is_named_after_the_item(tmp_path):
    """`package.package(layout="official")` writes into items/<id>/pkg, and official.convert used dst.name as the
    slug, so a production official package declared name = "terminal-bench-science/pkg" and README "# pkg"."""
    item = tmp_path / "items" / "doi-4b8fa1e92f929e05"
    item.mkdir(parents=True)
    build_package(item / "assembled")
    gen0 = tmp_path / "gen0"
    for rel in ("environment/data/series.csv", "tests/truth/params.csv", "tests/hidden/s1/trace.txt"):
        (gen0 / rel).parent.mkdir(parents=True, exist_ok=True)
        (gen0 / rel).write_text((item / "assembled" / rel).read_text())
    for rel in ("task/tests/test_outputs.py", "task/tests/measure.py", "task/instruction.md"):
        (item / rel).parent.mkdir(parents=True, exist_ok=True)
    (item / "task/tests/test_outputs.py").write_text(TEST_OUTPUTS)
    (item / "task/tests/measure.py").write_text((FIX / "tests" / "measure.py").read_text())
    (item / "task/solution").mkdir(parents=True)
    (item / "task/solution/solve.py").write_text((FIX / "solution" / "solve.py").read_text())
    (item / "task/instruction.md").write_text(INSTRUCTION)
    (item / "_spec").mkdir()
    (item / "_spec/spec.json").write_text(json.dumps(SPEC))
    (item / "thresholds.json").write_text(json.dumps(dict(status="ok", thresholds=THRESHOLDS)))
    shutil.rmtree(item / "assembled")

    cfg = load_config(None, {"package": {"layout": "official"}, "run": {"root": str(tmp_path)}})
    out = package.package(cfg, item, gen0, dict(SPEC), dict(item_id=item.name))
    assert out == item / "pkg"
    name = tomllib.loads((out / "task.toml").read_text())["task"]["name"]
    assert name == f"terminal-bench-science/{item.name}", name
    assert name.endswith(item.name) and not name.endswith("/pkg")
    assert (out / "README.md").read_text().splitlines()[3] == f"# {item.name}"
    assert out.name in official.PACKAGING_DIRS                       # the checks know the folder name is not a slug
    assert official.readme_header(out) == (out / "README.md").read_text().split("<!-- END MANAGED HEADER -->")[0] \
        + "<!-- END MANAGED HEADER -->\n"
    result = package.validate_pkg(out, cfg)
    assert result["ok"], result["errors"]
    assert result["layout"] == "official"
    # the slug is the tool's own validator's idea of a slug: kebab-case, at most three tokens
    assert not official_ci.check_task_slug(out / item.name)


def test_released_folder_is_still_checked_against_its_own_name(tmp_path):
    """In the released tree the folder IS the slug: the check keeps reporting a folder that disagrees with the name."""
    out = converted(tmp_path)
    assert official.validation_slug(out) == out.name
    renamed = tmp_path / "some-other-name"
    shutil.copytree(out, renamed)
    assert any(f.startswith("check-task-fields:") for f in official_ci.check(renamed))


@pytest.fixture
def authored_official_item(tmp_path):
    item = tmp_path / "items/item"
    src = build_package(tmp_path / "src")
    identity = dict(image_kind="task", image_tag="tbsgen-task:test", image_digest="sha256:" + "a" * 64,
                    image_manifest="sha256:" + "b" * 64)
    prov = src / "provenance.json"
    prov.write_text(json.dumps(dict(read_json(prov), **identity)))
    official.convert(src, item / "pkg", spec=dict(SPEC), thresholds=THRESHOLDS, item_id=item.name)
    state = dict(item_id=item.name, stage="S9R", status="active", history=[], **identity)
    (item / "state.json").write_text(json.dumps(state))
    return item


def test_official_prepare_reuses_authored_receipt(authored_official_item, tmp_path):
    from tbsgen import calib
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    cfg = dict(calib=dict(prepared_tasks_dir=str(prepared), prepare_command="cp -r {pkg} {out}"))
    receipt = calib.ensure_prepared(cfg, authored_official_item)
    assert receipt["ok"], receipt["error"]
    assert "published_digest" not in receipt
    assert calib.ensure_prepared(cfg, authored_official_item) == dict(receipt, reused=True)


def test_official_review_uses_authored_package_environment(authored_official_item, monkeypatch):
    from tbsgen import review, taskimage
    item = authored_official_item
    state = read_json(item / "state.json")

    def unexpected_check(*args):
        pytest.fail("official review checked the old S6I alias")

    monkeypatch.setattr(taskimage, "check_tag", unexpected_check)
    task = review.build_task(dict(review={}), item, state, 1)
    recipe = (task / "environment/Dockerfile").read_text()
    assert recipe.startswith((item / "pkg/environment/Dockerfile").read_text().rstrip() + "\n")
    assert f"FROM {taskimage.harbor_tag(item, state['image_digest'])}" not in recipe
    assert "--no-deps -r /tmp/requirements-verifier.txt" in recipe
    assert "ADD review/pkg/tests/hidden.tar /tests/hidden/" in recipe


@pytest.mark.parametrize("location", ["environment", "task_recipe"])
@pytest.mark.parametrize("step", ["FROM python:3.11-slim", "COPY --chown=0 --from=builder /wheel /wheel"])
def test_convert_rejects_multi_stage_recipe(tmp_path, location, step):
    src = build_package(tmp_path / "src")
    recipe = f"FROM python:3.11-slim AS builder\n{step}\nRUN true\n"
    task_recipe = None
    if location == "environment":
        (src / "environment/Dockerfile").write_text(recipe)
    else:
        task_recipe = recipe
    dst = tmp_path / "out"
    with pytest.raises(ValueError, match="^multi-stage task recipe is not supported by the official converter$"):
        official.convert(src, dst, task_recipe=task_recipe)
    assert not dst.exists()


def test_check_task_slug_uses_the_declared_slug_of_a_packaging_folder(tmp_path):
    """A package still under items/<id>/pkg is checked by the slug it declares, not by the folder name `pkg`."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "task.toml").write_text('[task]\nname = "terminal-bench-science/a-b-c-d"\n')
    assert official_ci.check_task_slug(pkg) == ["slug has 4 hyphen-separated tokens (max 3)"]
    (pkg / "task.toml").write_text('[task]\nname = "terminal-bench-science/tg-doi-4b8fa1e92f929e05"\n')
    assert official_ci.check_task_slug(pkg) == []

def test_computed_public_dataset_path_in_verifier(tmp_path):
    src = build_package(tmp_path / "src")
    (src / "tests/test_outputs.py").write_text('DATA = Path("/app") / "data"\n')
    out = tmp_path / "out"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS)
    assert (out / "tests/app_data.tar").is_file()
    assert "ADD app_data.tar /app/data/" in (out / "tests/Dockerfile").read_text()


@pytest.mark.parametrize("layout", ["tbsgen", "official"])
def test_final_public_tree_matches_manifest(tmp_path, layout):
    pkg = build_package(tmp_path / "src")
    if layout == "official":
        official.convert(pkg, tmp_path / "converted", spec=dict(SPEC), thresholds=THRESHOLDS)
        pkg = tmp_path / "converted"
    provenance = official.provenance_path(pkg)
    record = json.loads(provenance.read_text())
    record["public_manifest"] = ["series.csv"]
    provenance.write_text(json.dumps(record))
    (official.data_path(pkg) / "extra.csv").write_text("unapproved")
    errors = package.validate_pkg(pkg)["errors"]
    assert any("public manifest" in error for error in errors)


def test_public_manifest_binds_bytes(tmp_path):
    from tbsgen import runner
    pkg = build_package(tmp_path / "src")
    data = official.data_path(pkg)
    provenance = official.provenance_path(pkg)
    record = json.loads(provenance.read_text())
    record["public_manifest"] = runner.public_manifest(data)
    import hashlib
    record["public_digests"] = {name: hashlib.sha256((data / name).read_bytes()).hexdigest()
                                for name in record["public_manifest"]}
    provenance.write_text(json.dumps(record))
    (data / "series.csv").write_text("replacement")
    assert any("public manifest" in err for err in package.validate_pkg(pkg)["errors"])


def test_official_fixture_bytes(tmp_path):
    src = build_package(tmp_path / "src")
    fixture = src / "tests/criteria/labels.txt"
    fixture.parent.mkdir()
    fixture.write_bytes(b"yes\nno\n")
    out = tmp_path / "out"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS)
    staged = official.stage_tests(out, tmp_path / "staged")
    assert (staged / "criteria/labels.txt").read_bytes() == fixture.read_bytes()


def test_long_public_archive_member(tmp_path):
    import tarfile
    src = build_package(tmp_path / "src")
    name = "x" * 101
    (official.data_path(src) / name).write_bytes(b"sample")
    out = tmp_path / "out"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS)
    with tarfile.open(out / "tests/app_data.tar") as archive:
        assert archive.extractfile(name).read() == b"sample"


@pytest.mark.parametrize("mutation", [
    "echo changed > {out}/environment/data/series.csv",
    "sed -i '/^ADD hidden.tar /d' {out}/tests/Dockerfile",
])
def test_first_prepare_rejects_changed_inputs(authored_official_item, tmp_path, mutation):
    from tbsgen import calib
    root = tmp_path / "prepared"
    root.mkdir()
    cfg = dict(calib=dict(prepared_tasks_dir=str(root), prepare_command="cp -r {pkg} {out} && " + mutation))
    assert not calib.ensure_prepared(cfg, authored_official_item)["ok"]



def test_public_archive_preserves_authored_tar(tmp_path):
    import tarfile
    src = build_package(tmp_path / "src")
    (src / "tests/app_data.tar").write_bytes(b"authored fixture")
    out = tmp_path / "out"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS)
    assert (out / "tests/app_data.tar").read_bytes() == b"authored fixture"
    recipe = (out / "tests/Dockerfile").read_text().splitlines()
    [bundle] = [line.split()[1] for line in recipe if line.startswith("ADD ") and line.endswith(" /app/data/")]
    with tarfile.open(out / "tests" / bundle) as archive:
        assert archive.extractfile("series.csv").read() == (src / "environment/data/series.csv").read_bytes()


# ------------------------------------------------------------------ layout-independent content identity
def _pipeline_with_packed_hidden(tmp_path):
    src = build_package(tmp_path / "src")
    # a hidden .txt forces tests/hidden into hidden.tar, a hidden .py gets a canary line, solution/ gets canaries
    (src / "tests/hidden/s1/notes.txt").write_text("regime one\n")
    (src / "tests/hidden/s1/helper.py").write_text("SCALE = 2.0\n")
    (src / "tests/truth/check.py").write_text("ANSWER = 0.5\n")
    return src


def test_locked_tree_and_data_hash_survive_the_official_conversion(tmp_path):
    """A task packaged in the pipeline layout before the switch keeps its locked baseline: converting the same
    content to the official layout (canary lines in solution/ and hidden/truth .py files, hidden/truth packed as
    .tar) must give the same locked-tree hash and data hash, or PKG drops the item as 'the revision changed the
    locked reference solution or package data'."""
    from tbsgen import review, stages_b
    src = _pipeline_with_packed_hidden(tmp_path)
    out = tmp_path / "tasks" / "spike-decay-fit"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    assert official.packed_subs(out), "fixture must exercise a packed subtree"
    assert official.canary(official.DEFAULTS) in (out / "solution/solve.py").read_text()
    assert stages_b._locked_tree_sha(out) == stages_b._locked_tree_sha(src)
    assert review.pkg_data_hash(out) == review.pkg_data_hash(src)


def test_official_content_identity_still_detects_a_changed_truth_or_solution(tmp_path):
    from tbsgen import review, stages_b
    src = _pipeline_with_packed_hidden(tmp_path)
    out = tmp_path / "tasks" / "spike-decay-fit"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    base_tree, base_data = stages_b._locked_tree_sha(out), review.pkg_data_hash(out)
    changed = tmp_path / "changed"
    shutil.copytree(src, changed)
    (changed / "tests/truth/params.csv").write_text("series_id,amp,rate\nS000,2.0,0.6\n")
    out2 = tmp_path / "tasks2" / "spike-decay-fit"
    official.convert(changed, out2, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    assert stages_b._locked_tree_sha(out2) != base_tree and review.pkg_data_hash(out2) != base_data
    solved = tmp_path / "solved"
    shutil.copytree(src, solved)
    (solved / "solution/solve.py").write_text((src / "solution/solve.py").read_text() + "\n# tweak\n")
    out3 = tmp_path / "tasks3" / "spike-decay-fit"
    official.convert(solved, out3, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    assert stages_b._locked_tree_sha(out3) != base_tree


def test_packed_dotfiles_keep_their_name_in_the_content_identity(tmp_path):
    """A hidden dotfile next to a same-named plain file must stay distinct after packing (Codex review on #93)."""
    from tbsgen import review, stages_b
    src = _pipeline_with_packed_hidden(tmp_path)
    (src / "tests/hidden/.answer.txt").write_text("dot\n")
    (src / "tests/hidden/answer.txt").write_text("plain\n")
    out = tmp_path / "tasks" / "spike-decay-fit"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    assert "hidden" in official.packed_subs(out)
    names = [n for n, _ in official.logical_entries(out, "tests/hidden")]
    assert "tests/hidden/.answer.txt" in names and "tests/hidden/answer.txt" in names
    assert stages_b._locked_tree_sha(out) == stages_b._locked_tree_sha(src)
    assert review.pkg_data_hash(out) == review.pkg_data_hash(src)


def test_canary_text_in_untouched_data_is_part_of_the_content_identity(tmp_path):
    """Only the canary line the conversion inserts is ignored (Codex review on #93): a public data file or a packed
    hidden file that already carries the canary text keeps it in the hash, so adding or removing that line is a
    change of content."""
    from tbsgen import review, stages_b
    line = f"# {official.canary(official.DEFAULTS)}\n"
    src = _pipeline_with_packed_hidden(tmp_path)
    (src / "environment/data/notes.cfg").write_text(line + "k = 1\n")
    (src / "tests/hidden/s1/notes.txt").write_text(line + "regime one\n")
    out = tmp_path / "tasks" / "spike-decay-fit"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    assert stages_b._locked_tree_sha(out) == stages_b._locked_tree_sha(src)
    assert review.pkg_data_hash(out) == review.pkg_data_hash(src)
    bare = tmp_path / "bare"
    shutil.copytree(src, bare)
    (bare / "environment/data/notes.cfg").write_text("k = 1\n")
    (bare / "tests/hidden/s1/notes.txt").write_text("regime one\n")
    out2 = tmp_path / "tasks2" / "spike-decay-fit"
    official.convert(bare, out2, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    assert review.pkg_data_hash(out2) != review.pkg_data_hash(out)
    assert stages_b._locked_tree_sha(out2) != stages_b._locked_tree_sha(out)


def _repack_with(out, sub, entries):
    """Rewrite tests/<sub>.tar of an official package with extra members (name -> ('link', target) | ('file', b''))."""
    import tarfile
    tar = out / "tests" / f"{sub}.tar"
    with tarfile.open(tar) as tf:
        keep = [(m, tf.extractfile(m).read() if m.isfile() else None) for m in tf.getmembers()]
    with tarfile.open(tar, "w", format=tarfile.PAX_FORMAT) as tf:
        import io
        for m, data in keep:
            tf.addfile(m, io.BytesIO(data) if data is not None else None)
        for name, (kind, value) in entries.items():
            info = tarfile.TarInfo(name)
            if kind == "link":
                info.type, info.linkname = tarfile.SYMTYPE, value
                tf.addfile(info)
            elif kind == "hard":
                info.type, info.linkname = tarfile.LNKTYPE, value
                tf.addfile(info)


def test_links_and_special_members_are_refused_by_the_content_identity(tmp_path):
    """The identity holds only regular files and directories (Codex review on #93): a symlink in the tree or a
    symlink/hard-link member in a packed archive is refused rather than encoded, so no file payload can collide
    with a link and no repointed link can go unnoticed.  Generated trees already refuse links before conversion."""
    import pytest
    from tbsgen import review, stages_b
    src = _pipeline_with_packed_hidden(tmp_path)
    out = tmp_path / "tasks" / "spike-decay-fit"
    official.convert(src, out, spec=dict(SPEC), thresholds=THRESHOLDS, item_id="item")
    base = stages_b._locked_tree_sha(out)
    for k, entry in enumerate(({"s1/current.txt": ("link", "s1/trace.txt")}, {"s1/hard.txt": ("hard", "s1/trace.txt")})):
        bad = tmp_path / f"bad{k}" / "spike-decay-fit"
        shutil.copytree(out, bad)
        _repack_with(bad, "hidden", entry)
        with pytest.raises(ValueError):
            stages_b._locked_tree_sha(bad)
        with pytest.raises(ValueError):
            review.pkg_data_hash(bad)
    linked = tmp_path / "linked"
    shutil.copytree(src, linked)
    (linked / "solution/alias.py").symlink_to("solve.py")
    with pytest.raises(ValueError):
        stages_b._locked_tree_sha(linked)
    assert stages_b._locked_tree_sha(out) == base == stages_b._locked_tree_sha(src)


@pytest.mark.parametrize("src, want", [
    # production recipe (doi-4e17af53b46e2b74): the old rule left `pandas.__version__.__version__`
    ('python -c "import numpy, scipy, pandas, pytest; print(numpy.__version__, scipy.__version__, '
     'pandas.__version__, pytest.__version__)"',
     'python -c "import numpy, scipy, pandas; print(numpy.__version__, scipy.__version__, pandas.__version__)"'),
    ('python3 -c "import pytest, numpy; print(pytest.__version__, numpy.__version__)"',
     'python3 -c "import numpy; print(numpy.__version__)"'),
    ('python -c "import numpy, scipy, pytest"', 'python -c "import numpy, scipy"'),
    ('python -c "import numpy, pytest_ctrf_helper"', 'python -c "import numpy, pytest_ctrf_helper"'),
])
def test_pytest_sanity_imports_are_dropped_with_their_attributes(src, want):
    from tbsgen.official import _strip_pytest_imports
    assert _strip_pytest_imports(src) == want
    compile(want.split('"')[1], "<sanity>", "exec")
