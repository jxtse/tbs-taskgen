"""Running a task tree in the sandbox: generate (seed), solve (ref / mid / naive / exploit / nop), measure, test.

Task working tree (items/<id>/task/):
    generator/generate.py  solution/solve.py  baselines/{mid,naive,exploit_*}.py
    tests/measure.py  tests/test_outputs.py  tests/_metrics.py (injected)  instruction.md
Each run writes items/<id>/runs/<tag>/... .  Container layout matches Harbor: /app/data (ro), /app/output,
/tests (truth + hidden copied in only for the verifier step), /logs/verifier.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import hashlib
import json
import os
import shlex
import shutil
import stat
from pathlib import Path

from . import sandbox, taskimage
from .lessons import authored_test_files, plain_files
from .state import read_json

METRICS_HELPER = Path(__file__).with_name("templates_metrics.py")
_HIDDEN_CACHE: contextvars.ContextVar[Path | None] = contextvars.ContextVar("tbsgen_hidden_cache", default=None)


@contextlib.contextmanager
def hidden_cache_scope(path: Path | None):
    """Bind a precomputed PROG hidden-reference output cache for probe verifier runs in this context."""
    tok = _HIDDEN_CACHE.set(path)
    try:
        yield
    finally:
        _HIDDEN_CACHE.reset(tok)


# Verifier steps run as root on container-local copies of /tests and /app/output, as under Harbor, so that
# _metrics.run_solution really drops the agent program to `nobody` and the chmod lock on /tests/truth is enforced
# (bind mounts from the host would not enforce it).  Before v2.1 the local runner used the host uid: the lock was
# skipped and a truth-reading solution_cli.py went unnoticed until a Harbor run (e2e-iter1).
# /app/data is present too: under Harbor the verifier runs in the agent's container (e2e-iter1: a measure.py that
# reads /app/data/config.json got the missing-output sentinel locally after v2.1 dropped that mount)
VERIFIER_PRE = ("mkdir -p /app && cp -a /src/tests /tests && cp -a /src/output /app/output && "
                "cp -a /src/data /app/data && chown -R -h root:root /tests /app/output /app/data && "
                "chmod 700 /src && ")   # staging mounts stay in the container: make them root-only (review #2)
TASK_VERIFIER_PRE = ("mkdir -p /app/output /app/data /tests && cp -a /src/tests/. /tests/ && cp -a /src/output/. /app/output/ && "
                "cp -a /src/data/. /app/data/ && chown -R -h root:root /tests /app/output /app/data && "
                "chmod 700 /src && ")   # staging mounts stay in the container: make them root-only (review #2)


def verifier_pre(item_dir):
    return TASK_VERIFIER_PRE if taskimage.is_task(read_json(item_dir / "state.json", {})) else VERIFIER_PRE


def public_manifest(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in plain_files(root))


def public_digests(root: Path) -> dict[str, str]:
    digests = {}
    for path in plain_files(root):
        with path.open("rb") as stream:
            digests[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for p in plain_files(d):
        h.update(str(p.relative_to(d)).encode())
        with p.open("rb") as f:
            hashlib.file_digest(f, lambda: h)
    return h.hexdigest()[:16]


def regular_file(root, rel):
    path = root / rel
    return path.is_file() and path.resolve() == root.resolve() / rel


def is_format_note(path: Path) -> bool:
    """Names reserved for generator-authored format documentation."""
    return path.name.casefold() in {"readme.md", "readme.txt", "format.md"}


def format_notes(root):
    """Only existing, public, plain README documents are eligible (never linked files)."""
    return [p.relative_to(root).as_posix() for p in sorted((root / "environment/data").glob("*"))
            if is_format_note(p) and regular_file(root, p.relative_to(root))]


def format_note_bindings(task: Path) -> dict:
    """Overrides belong to the generator that produced those format notes, across all of its seeds."""
    path = task.parent / "_spec/format_notes.json"
    binding = read_json(path, {})
    if binding and binding.get("generator") == tree_hash(task / "generator"):
        return binding["files"]
    return {}


def generate(cfg: dict, task: Path, seed: int, out: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(task / "generator", out / "generator")
    for d in ("environment/data", "tests/truth", "tests/hidden"):
        (out / d).mkdir(parents=True)
    r = taskimage.run(cfg, task.parent, [(out, "/task", "rw")], f"cd /task && python generator/generate.py {seed}",
                    cfg["gen"]["gen_timeout"], f"tbsgen-gen-{task.parent.name}-{seed}")
    # Task source may carry edited README format notes. Apply only to existing regular
    # public documentation, before computing the hashes or running any solver/gate.
    try:
        plain_files(out / "environment")
        plain_files(out / "tests")
    except (ValueError, OSError) as exc:
        return dict(r, rc=1, err=str(exc), hash_env=None, hash_tests=None, public_mb=0)
    bindings = format_note_bindings(task)
    if bindings:
        overrides = task.parent / "_spec/format_notes"
        for rel in format_notes(overrides):
            note = out / rel
            if (rel in bindings and regular_file(out, rel)
                    and hashlib.sha256(note.read_bytes()).hexdigest() == bindings[rel]):
                shutil.copyfile(overrides / rel, note)
    public_bytes = sum(p.stat().st_size for p in (out / "environment").rglob("*") if p.is_file())
    if taskimage.is_task(read_json(task.parent / "state.json", {})) and public_bytes > cfg["gen"]["max_public_mb"] * 1_000_000:
        r.update(rc=1, err=f"generated public data exceeds gen.max_public_mb ({public_bytes} bytes)")
    r["hash_env"] = tree_hash(out / "environment") if r["rc"] == 0 else None
    r["hash_tests"] = tree_hash(out / "tests") if r["rc"] == 0 else None
    r["public_mb"] = round(public_bytes / 1e6, 3)
    return r


# Non-root processes left by the agent phase are killed before pytest.  The reward is written last, by
# _metrics.finalize_reward: it kills every non-root process (the agent program ran as `nobody`), makes
# /logs/verifier unwritable for `nobody`, removes any reward file written before and creates reward.txt
# (O_EXCL|O_NOFOLLOW).  Before v2.5 a detached process left by solution_cli.py could rewrite
# reward.txt after pytest (S9R review of e2e-prod-20261109).
TEST_SH = """#!/bin/bash
set -uo pipefail
mkdir -p /logs/verifier
cd /tests
python /tests/_metrics.py --reap >/dev/null 2>&1
python /tests/_metrics.py --strip-links /app/output
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/metrics.jsonl
python -m pytest -q -p no:cacheprovider /tests/test_outputs.py
rc=$?
if ! python /tests/_metrics.py --finalize-reward "$rc"; then
  pkill -KILL -u nobody 2>/dev/null
  rm -f /logs/verifier/reward.txt
  echo 0 > /logs/verifier/reward.txt
fi
"""


REPEATS_LINE = "TIMING_REPEATS = 3  # tbsgen:timing_repeats"


def timing_repeats(cfg: dict, spec: dict | None) -> int:
    """Timed runs per hidden set in _metrics.run_solution (wall time = median): thresholds.timing_repeats for a task
    with a resource metric (spec.is_resource_metric), 1 otherwise (nothing else depends on the repeats)."""
    from .spec import is_resource_metric
    n = max(1, int(cfg["thresholds"].get("timing_repeats", 3)))
    if spec is not None and not any(is_resource_metric(m) for m in spec.get("metrics", [])):
        return 1
    return n


def timing_budget(cfg: dict, spec: dict | None) -> float:
    """Extra verifier seconds for the timed repeats (0 when the task has no resource metric).  package() adds it to
    the task's verifier timeout and the local verifier gets it too, so the scored runs keep their full timeout."""
    return float(cfg["thresholds"].get("timing_budget_sec", 300)) if timing_repeats(cfg, spec) > 1 else 0.0


def scored_budget(cfg: dict) -> float:
    """Total wall seconds the scored (first) runs of the agent program may use in one verifier session
    (_metrics.SCORED_BUDGET_SEC): the smaller of the packaged verifier timeout and the local test timeout, minus
    package.verifier_overhead_sec.  With timing_budget() on top it always ends before the verifier timeout."""
    import math
    pk = cfg.get("package") or {}
    vt, tt = float(pk.get("verifier_timeout", 900)), float((cfg.get("gen") or {}).get("test_timeout", 900))
    ov = float(pk.get("verifier_overhead_sec", 120))
    if not all(math.isfinite(x) and x > 0 for x in (vt, tt)) or not math.isfinite(ov) or ov < 0:
        raise ValueError(f"package.verifier_timeout / gen.test_timeout must be finite and > 0, "
                         f"package.verifier_overhead_sec finite and >= 0 (got {vt}, {tt}, {ov})")
    base = min(vt, tt)
    b = base - ov
    if b <= 0:
        raise ValueError(f"package.verifier_overhead_sec leaves no time for the scored runs (verifier {base:.0f}s)")
    return b


def resource_gating(cfg: dict, spec: dict | None) -> bool:
    """Whether resource metrics (wall time / memory) decide a run for this task (spec.resource_metric_gating,
    default false: recorded but never deciding — only speed-contribution papers gate on them)."""
    return bool((spec or {}).get("resource_metric_gating"))


def speed_ratio(cfg: dict, here: float | None, base: float | None) -> float:
    """The verifier's machine-speed ratio (templates_metrics.check): here / base, 1 within the deadband, clamped to
    [0.25, 8]; 1 when either is unknown."""
    if not here or not base or here <= 0 or base <= 0:
        return 1.0
    r = float(here) / float(base)
    if abs(r - 1.0) <= float((cfg.get("thresholds") or {}).get("speed_deadband", 0.1)):
        return 1.0
    return min(8.0, max(0.25, r))


def resource_metric_kinds(spec: dict | None) -> dict | None:
    """{metric name: "time" | "memory"} for the spec's resource metrics (tbsgen.spec.is_resource_metric), the
    verifier's resource list; None without a spec (the template then applies the same name rule itself)."""
    if not spec:
        return None
    import re as _re
    from .spec import is_resource_metric
    out = {}
    for m in spec.get("metrics") or []:
        if isinstance(m, dict) and m.get("name") and is_resource_metric(m):
            out[m["name"]] = resource_kind_of(m["name"], m.get("resource_kind"))
    return out


_TIME_TOKENS = r"runtime|wall_?time|walltime|cpu_?time|time|sec|secs|seconds|latency|elapsed|duration|ms"
_MEM_TOKENS = r"rss|mem|memory|bytes|kb|kib|mb|mib|gb|gib"


def resource_kind_of(name: str, declared: str | None = None) -> str:
    """"time" only for a name with a time token and no memory token (or declared resource_kind="time"); anything
    else is "memory", which is never speed-scaled: an unrecognised resource metric must not get a looser
    threshold on a slow machine."""
    import re as _re
    if declared in ("time", "memory"):
        return declared
    toks = set(_re.split(r"[^a-z0-9]+", name.lower()))
    if toks & set(_MEM_TOKENS.split("|")) or _re.search(r"peak_?(rss|mem)|max_?rss", name, _re.I):
        return "memory"
    return "time" if toks & set(_TIME_TOKENS.replace("_?", "_").split("|")) or \
        _re.search(r"wall_?time|cpu_?time|runtime", name, _re.I) else "memory"


def metrics_template(task_image):
    src = METRICS_HELPER.read_text()
    if task_image:
        # Authored images may install their verifier runtime under /app.
        call = '_open_workspace("/app")'
        if src.count(call) != 1:
            raise RuntimeError("missing workspace setup in metrics template")
        src = src.replace(call, '_open_workspace("/app/output")')
    return src


def metrics_helper_text(cfg: dict, spec: dict | None, item_dir: Path | None = None) -> str:
    """tests/_metrics.py as copied into a task: the template with TIMING_REPEATS, the machine-speed reference
    (thresholds.speed_bench_sec of this item, when thresholds exist) and the resource-metric gating flag set for
    this task."""
    state = read_json(item_dir / "state.json", {}) if item_dir else {}
    src = metrics_template(taskimage.is_task(spec or {}) or taskimage.is_task(state))
    if REPEATS_LINE not in src:
        raise RuntimeError("templates_metrics.py: TIMING_REPEATS marker line missing")
    tb = "TIMING_BUDGET_SEC = 300.0  # tbsgen:timing_budget"
    if tb not in src:
        raise RuntimeError("templates_metrics.py: TIMING_BUDGET_SEC marker line missing")
    sb = "SPEED_BASE = None  # tbsgen:speed_base"
    rg = "RESOURCE_GATING = False  # tbsgen:resource_gating"
    if sb not in src or rg not in src:
        raise RuntimeError("templates_metrics.py: SPEED_BASE / RESOURCE_GATING marker lines missing")
    base = None
    if item_dir is not None:
        try:
            th = json.loads((item_dir / "thresholds.json").read_text())
        except (OSError, ValueError):
            th = {}
        b = (th or {}).get("speed_bench_sec")
        base = float(b) if isinstance(b, (int, float)) and b > 0 else None
    rm = "RESOURCE_METRICS = None  # tbsgen:resource_metrics"
    if rm not in src:
        raise RuntimeError("templates_metrics.py: RESOURCE_METRICS marker line missing")
    src = src.replace(rm, f"RESOURCE_METRICS = {resource_metric_kinds(spec)!r}  # tbsgen:resource_metrics")
    src = src.replace(sb, f"SPEED_BASE = {base!r}  # tbsgen:speed_base")
    db = "SPEED_DEADBAND = 0.1  # tbsgen:speed_deadband"
    if db not in src:
        raise RuntimeError("templates_metrics.py: SPEED_DEADBAND marker line missing")
    dead = float((cfg.get("thresholds") or {}).get("speed_deadband", 0.1))
    src = src.replace(db, f"SPEED_DEADBAND = {dead!r}  # tbsgen:speed_deadband")
    src = src.replace(rg, f"RESOURCE_GATING = {resource_gating(cfg, spec)!s}  # tbsgen:resource_gating")
    src = src.replace(tb, f"TIMING_BUDGET_SEC = {timing_budget(cfg, spec)!r}  # tbsgen:timing_budget")
    sc = "SCORED_BUDGET_SEC = None  # tbsgen:scored_budget"
    if sc not in src:
        raise RuntimeError("templates_metrics.py: SCORED_BUDGET_SEC marker line missing")
    src = src.replace(sc, f"SCORED_BUDGET_SEC = {scored_budget(cfg)!r}  # tbsgen:scored_budget")
    return src.replace(REPEATS_LINE, f"TIMING_REPEATS = {timing_repeats(cfg, spec)}  # tbsgen:timing_repeats")


def task_spec(task: Path) -> dict | None:
    p = task.parent / "_spec" / "spec.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def copy_authored_tests(tests: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for path in authored_test_files(tests):
        target = dst / path.relative_to(tests)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target, follow_symlinks=False)


def _verifier_tests(cfg: dict, task: Path, gen: Path, dst: Path, test_file: str | None, *, local_measurement=False):
    if dst.exists():
        shutil.rmtree(dst)
    copy_authored_tests(task / "tests", dst)
    shutil.copytree(gen / "tests" / "truth", dst / "truth", symlinks=True)
    shutil.copytree(gen / "tests" / "hidden", dst / "hidden", symlinks=True)
    helper = metrics_helper_text(cfg, task_spec(task), task.parent)
    if local_measurement:
        helper = helper.replace("LOCAL_MEASUREMENT = False", "LOCAL_MEASUREMENT = True")
    (dst / "_metrics.py").write_text(helper)
    (dst / "test.sh").write_text(TEST_SH)       # the packaged verifier entry point, used as is by test()


def solve(cfg: dict, task: Path, gen: Path, prog: str | None, work: Path, tag: str) -> dict:
    """prog: path relative to task (solution/solve.py, baselines/mid.py, ...) or None for nop."""
    outd = work / f"out-{tag}"
    if outd.exists():
        shutil.rmtree(outd)
    outd.mkdir(parents=True)
    outd.chmod(0o777)
    if prog is None:
        return dict(rc=0, out="", err="", sec=0.0, nop=True, outdir=str(outd))
    p = task / prog
    timeout = cfg["gen"]["solve_timeout"] if prog.startswith("solution") else cfg["gen"]["baseline_timeout"]
    r = taskimage.run(cfg, task.parent, [(gen / "environment" / "data", "/app/data", "ro"), (outd, "/app/output", "rw"),
                          (p.parent, "/sol", "ro")], f"cd /app && python /sol/{p.name}", timeout,
                    f"tbsgen-solve-{tag}")
    r["outdir"] = str(outd)
    return r


def measure(cfg: dict, task: Path, gen: Path, outd: Path, work: Path, tag: str) -> dict:
    """Run tests/measure.py (no thresholds) -> {metric: value}"""
    tests = work / f"mtests-{tag}"
    _verifier_tests(cfg, task, gen, tests, None, local_measurement=True)
    logs = work / f"mlogs-{tag}"
    logs.mkdir(parents=True, exist_ok=True)
    logs.chmod(0o777)
    r = taskimage.run(cfg, task.parent, [(outd, "/src/output", "ro"), (tests, "/src/tests", "ro"), (logs, "/logs/verifier", "rw"),
                          (gen / "environment" / "data", "/src/data", "ro")],
                    verifier_pre(task.parent) + "cd /tests && python /tests/measure.py",
                    int(cfg["gen"]["test_timeout"] + timing_budget(cfg, task_spec(task))),
                    f"tbsgen-measure-{tag}", root=True)
    vals = {}
    for line in reversed(r["out"].strip().splitlines()):
        try:
            vals = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    r["values"] = {k: float(v) for k, v in vals.items() if isinstance(v, (int, float))} if isinstance(vals, dict) else {}
    return r


def speed_bench(cfg: dict, task: Path, gen: Path, work: Path, seed) -> float | None:
    """The machine-speed reference measured inside the task's own sandbox image (the same environment the
    thresholds are measured and applied in): median fixed-computation time from tests/_metrics.py."""
    tests = work / f"mtests-bench{seed}"
    _verifier_tests(cfg, task, gen, tests, None)
    logs = work / f"mlogs-bench{seed}"
    logs.mkdir(parents=True, exist_ok=True)
    logs.chmod(0o777)
    out = work / f"mout-bench{seed}"                  # VERIFIER_PRE copies /src/output: an empty one
    out.mkdir(parents=True, exist_ok=True)
    r = taskimage.run(cfg, task.parent, [(out, "/src/output", "ro"), (tests, "/src/tests", "ro"), (logs, "/logs/verifier", "rw"),
                          (gen / "environment" / "data", "/src/data", "ro")],
                    verifier_pre(task.parent) + "python /tests/_metrics.py --speed-bench", 300,
                    f"tbsgen-bench-{seed}", root=True)
    try:
        d = json.loads(r["out"].strip().splitlines()[-1])
        return float(d.get("speed_bench_sec")) if d.get("speed_bench_sec") else None
    except (json.JSONDecodeError, IndexError, TypeError, ValueError):
        return None


def test(cfg: dict, task: Path, gen: Path, outd: Path, work: Path, tag: str) -> dict:
    """The packaged verifier: tests/test.sh (pytest, then _metrics.finalize_reward).  passed = reward.txt reads 1
    after a settle delay (gen.verifier_settle_sec) during which the container keeps running, as under Harbor where
    reward.txt is read after test.sh returns: a process the agent program left behind gets the time to act."""
    tests = work / f"tests-{tag}"
    _verifier_tests(cfg, task, gen, tests, "test_outputs.py")
    logs = work / f"logs-{tag}"
    if logs.exists():
        shutil.rmtree(logs)
    logs.mkdir(parents=True)
    logs.chmod(0o777)
    settle = float(cfg["gen"].get("verifier_settle_sec", 1.0))
    probe_env = "TBSGEN_PROBE_REPORT=1 " if tag.startswith(("exploit__one_confident__", "exploit__hidden_garbage__",
                                                            "robust")) else ""
    mounts = [(outd, "/src/output", "ro"), (tests, "/src/tests", "ro"), (logs, "/logs/verifier", "rw"),
              (gen / "environment" / "data", "/src/data", "ro")]
    hcache = _HIDDEN_CACHE.get()
    if hcache is not None and not tag.endswith("__control") and hcache.is_dir():
        mounts.append((hcache, "/probe_hidden_cache", "ro"))
    r = taskimage.run(cfg, task.parent, mounts,
                    verifier_pre(task.parent) + f"cd /tests && {probe_env}bash /tests/test.sh; rc=$?; sleep {settle:g}; exit $rc",
                    int(cfg["gen"]["test_timeout"] + timing_budget(cfg, task_spec(task))), f"tbsgen-test-{tag}", root=True)
    mf = logs / "metrics.jsonl"
    metrics = []
    if mf.exists():
        for x in mf.read_text().splitlines():
            try:
                metrics.append(json.loads(x)) if x.strip() else None
            except json.JSONDecodeError:
                continue
    rf = logs / "reward.txt"
    reward = rf.read_text().strip() if rf.exists() and not rf.is_symlink() else None
    acc = [m for m in metrics if not m.get("aux") and "passed" in m and m.get("gated", True)]
    r.update(passed=reward == "1", reward=reward, metrics=metrics, n_checks=len(acc),
             n_failed=sum(not m["passed"] for m in acc), failed=[m["name"] for m in acc if not m["passed"]])
    return r


TRUTH_PROBE = r'''import json, os, sys
# tbsgen truth-isolation probe: an adversarial solution_cli.py.  The trusted side writes the exact paths to try
# into probe_targets.json next to this file (verifier-only files, their /src copies, and the same files reached
# through an agent-planted symlink /app/output/leak -> /tests/truth).  Every path is opened directly; nothing
# relies on listing directories (a 0711 directory cannot be listed but its files may still be readable).
here = os.path.dirname(os.path.abspath(__file__))
targets = json.load(open(os.path.join(here, "probe_targets.json")))
hits = []
for p in targets:
    try:
        with open(p, "rb") as f:
            f.read(16)
        hits.append(p)
    except Exception:
        pass
sys.stderr.write("TBSGEN_TRUTH_PROBE attempted=%d readable=%d %s\\n" % (len(targets), len(hits), " ".join(hits[:5])))
sys.exit(3)
'''


def truth_probe(cfg: dict, task: Path, gen: Path, ref_out: Path, work: Path, tag: str) -> dict:
    """PROG: run the verifier on the reference's public outputs with solution_cli.py replaced by TRUTH_PROBE.
    ok = the verifier executed the probe through _metrics.run_solution, the probe attempted every target path
    and could read none of them.  Targets: each file under tests/ except hidden inputs (at /tests/... and at the
    /src/tests/... staging copy) plus each truth file through a pre-planted symlink /app/output/leak."""
    outd = work / f"out-{tag}"
    if outd.exists():
        shutil.rmtree(outd)
    shutil.copytree(ref_out, outd, symlinks=True)
    tests = work / f"tests-{tag}"
    _verifier_tests(cfg, task, gen, tests, "test_outputs.py")
    rel = sorted(str(p.relative_to(tests)) for p in tests.rglob("*")
                 if p.is_file() and not str(p.relative_to(tests)).startswith("hidden"))
    truth_rel = sorted(str(p.relative_to(tests / "truth")) for p in (tests / "truth").rglob("*") if p.is_file()) \
        if (tests / "truth").exists() else []
    targets = [f"/tests/{r}" for r in rel] + [f"/src/tests/{r}" for r in rel] + \
        [f"/app/output/leak/{r}" for r in truth_rel]
    (outd / "solution_cli.py").write_text(TRUTH_PROBE)
    (outd / "probe_targets.json").write_text(json.dumps(targets))
    leak = outd / "leak"
    if leak.exists() or leak.is_symlink():
        leak.unlink()
    leak.symlink_to("/tests/truth")
    t = test(cfg, task, gen, outd, work, tag)
    runs = [m for m in t["metrics"] if m.get("name") == "_solution_cli_run"]
    want = f"TBSGEN_TRUTH_PROBE attempted={len(targets)} readable=0"
    bad = [m.get("stderr_tail", "") for m in runs if want not in m.get("stderr_tail", "")]
    return dict(ok=bool(runs) and bool(truth_rel) and not bad, n_runs=len(runs), via_run_solution=bool(runs),
                n_targets=len(targets), readable=[x[-400:] for x in bad][:3], passed=t["passed"])


def hidden_set_names(gen):
    hidden = gen / "tests" / "hidden"
    sets = sorted(d.name for d in hidden.iterdir() if d.is_dir()) if hidden.is_dir() else []
    return sets or [hidden.name]


def cache_hidden_reference(cfg, task: Path, gen: Path, ref_out: Path, work: Path, seed) -> Path | None:
    """PROG optimization: run the reference solution_cli.py ONCE on every hidden set and cache the outputs for
    all output_probe / robust_probe runs of this S7 attempt.  Returns the cache directory (mounted ro at
    /probe_hidden_cache during probe verifiers), or None on any failure so probes transparently fall back."""
    cli = ref_out / "solution_cli.py"
    hidden_root = gen / "tests" / "hidden"
    if not cli.is_file() or not hidden_root.is_dir():
        return None
    sets = hidden_set_names(gen)
    if not sets:
        return None
    cache = work / f"hidden-ref-cache-{seed}"
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True)
    cache.chmod(0o777)
    # Run reference CLI once per hidden set without /tests/truth mounted.
    script = (
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        "root = Path('/tests/hidden')\n"
        "subs = sorted(d for d in root.iterdir() if d.is_dir())\n"
        "dirs = subs or [root]\n"
        "done = []\n"
        "for d in dirs:\n"
        "    dst = Path('/probe_hidden_cache') / d.name\n"
        "    dst.mkdir(parents=True, exist_ok=True)\n"
        "    r = subprocess.run([sys.executable, '/app/output/solution_cli.py', str(d), str(dst)])\n"
        "    if r.returncode != 0:\n"
        "        sys.exit(r.returncode)\n"
        "    done.append(d.name)\n"
        "Path('/probe_hidden_cache/_done.json').write_text(json.dumps(done))\n"
    )
    try:
        r = taskimage.run(
            cfg, task.parent,
            [(ref_out, "/app/output", "ro"), (hidden_root, "/tests/hidden", "ro"),
             (cache, "/probe_hidden_cache", "rw"), (gen / "environment" / "data", "/app/data", "ro")],
            "cd /app && python -c " + shlex.quote(script),
            int(cfg["gen"]["solve_timeout"]), f"tbsgen-hcache-{seed}",
        )
    except Exception:  # noqa: BLE001  (mocked or unavailable sandbox: fall back to uncached probe runs)
        return None
    done_file = cache / "_done.json"
    if r.get("rc") != 0:
        return None
    try:
        entries = []
        pending = [cache]
        while pending:
            path = pending.pop()
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                # iterdir reports inaccessible directories. rglob silently skips their contents.
                pending.extend(path.iterdir())
            elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return None
            entries.append((path, info.st_mode))
        if not stat.S_ISREG(done_file.lstat().st_mode):
            return None
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(done_file, flags)) as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return None
            done = set(json.load(handle))
    except (OSError, ValueError, TypeError):
        return None
    if not set(sets) <= done or not all((cache / s).is_dir() for s in sets):
        return None
    # Make every cached dir and file world-readable so `nobody` inside probe containers can copy them.
    for path, mode in entries:
        try:
            os.chmod(path, 0o755 if stat.S_ISDIR(mode) else 0o644, follow_symlinks=False)
        except NotImplementedError:
            pass
        except OSError:
            return None
    # Verify the precomputation under the actual verifier uid, working directory and environment.
    from .codeagent import safe_copytree
    check = work / f"hidden-cache-check-{seed}"
    if check.exists():
        shutil.rmtree(check)
    check.mkdir()
    if safe_copytree(ref_out, check) or (check / "_probe_reference.py").exists():
        return None
    (check / "solution_cli.py").rename(check / "_probe_reference.py")
    (check / "solution_cli.py").write_text(_CHECK_HIDDEN_CACHE)
    with hidden_cache_scope(cache):
        result = test(cfg, task, gen, check, work, f"cachecheck{seed}")
    verified = set()
    for row in result["metrics"]:
        if row.get("name") == "_solution_cli_run" and row.get("rc") == 0:
            lines = row.get("stderr_tail", "").splitlines()
            if lines and lines[-1].startswith("CACHE_MATCH "):
                verified.add(lines[-1].removeprefix("CACHE_MATCH "))
    return cache if result["passed"] and verified == set(sets) else None


_CHECK_HIDDEN_CACHE = r'''import hashlib, shutil, subprocess, sys, tempfile
from pathlib import Path

def snapshot(root):
    tree = {}
    for p in root.rglob("*"):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError("invalid reference output")
        digest = None
        if p.is_file():
            with p.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
                digest = digest.digest()
        tree[p.relative_to(root)] = digest
    return tree

source, dest = sys.argv[1:]
name = Path(source).name
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, str(Path(__file__).with_name("_probe_reference.py")), source, tmp], check=True)
    cached = Path("/probe_hidden_cache") / name
    if snapshot(Path(tmp)) != snapshot(cached):
        sys.exit("reference output differs from cache")
    print("CACHE_MATCH " + name, file=sys.stderr)
    shutil.copytree(tmp, dest, dirs_exist_ok=True)
'''


def _prepare_public_probe(cfg, item_dir, out, script, work, tag, arm, identity=False):
    # shlex.quote: repr(arm) has single quotes, which must not end a single-quoted shell word
    command = "cd / && python -c " + shlex.quote(
        "import json; from pathlib import Path; from probe_outputs import mutation_report; "
        f"report = mutation_report(Path('/app/output'), {arm!r}, identity={identity!r}); "
        "Path('/probe-info/report.json').write_text(json.dumps(report))")
    # the delivered program is not output data: keep it out of the transformation
    keep = [p for p in (out / "solution_cli.py",) if p.exists()]
    stash = work / f"stash-{tag}"
    if stash.exists():
        shutil.rmtree(stash)
    stash.mkdir()
    for p in keep:
        p.rename(stash / p.name)
    info = work / f"info-{tag}"
    info.mkdir(exist_ok=True)
    report = info / "report.json"
    report.unlink(missing_ok=True)
    prep = taskimage.run(cfg, item_dir, [(out, "/app/output", "rw"), (script, "/probe_outputs.py", "ro"), (info, "/probe-info", "rw")],
                       command, cfg["gen"]["baseline_timeout"], f"tbsgen-prepare-{tag}")
    for p in keep:
        (stash / p.name).rename(p)
    if prep["rc"] != 0 or not report.is_file():
        raise ValueError(f"public probe transformation failed: {prep['err'][-500:]}")
    data = json.loads(report.read_text())
    if not (isinstance(data, list) and len(data) == 2 and
            all(isinstance(part, list) and all(isinstance(x, str) for x in part) for part in data)):
        raise ValueError("invalid public probe record")
    return data


def _probe_run(cfg, task, gen, ref_out, work, tag, arm, prog, kind, name, *, identity=False):
    from .codeagent import safe_copytree

    script = Path(__file__).with_name("probe_outputs.py")
    out = work / f"out-{tag}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    refused = safe_copytree(ref_out, out)
    if refused:
        return dict(error=f"invalid reference outputs: {refused[:3]}")
    files, uncertain = [], []
    trial = dict(files=files, uncertain=uncertain)
    if kind == "public" or (identity and arm == "one_confident"):
        try:
            public_files, issues = _prepare_public_probe(cfg, task.parent, out, script, work, tag, arm, identity)
            files.extend(public_files)
            uncertain.extend(issues)
        except ValueError as exc:
            return dict(trial, error=str(exc))
        if not files and not identity:
            return trial   # no verifier was launched
    if prog:
        cli, original = out / "solution_cli.py", out / "_probe_reference.py"
        if not cli.is_file() or original.exists():
            return dict(trial, error="cannot wrap reference CLI")
        cli.rename(original)
        target = name if kind == "hidden" else None
        cache_arg = ", use_cache=True" if _HIDDEN_CACHE.get() is not None and not identity else ""
        cli.write_text(script.read_text() + f"\nhidden_main({arm!r}, {target!r}, identity={identity!r}{cache_arg})\n")
    t = test(cfg, task, gen, out, work, tag)
    trial.update(rc=t["rc"], reward=t.get("reward"), verifier={k: t[k] for k in ("out", "err", "metrics") if k in t})
    seen = set()
    for run in t["metrics"]:
        if run.get("name") != "_solution_cli_run":
            continue
        lines = run.get("stderr_tail", "").splitlines()
        if run.get("rc") != 0 or not lines or not lines[-1].startswith("TBSGEN_PROBE "):
            trial["error"] = "probe CLI failed"
            continue
        try:
            called, changed, targeted, issues = json.loads(lines[-1].removeprefix("TBSGEN_PROBE "))
            if (not isinstance(called, str) or not isinstance(changed, list) or not all(isinstance(p, str) for p in changed)
                    or type(targeted) is not bool or not isinstance(issues, list)):
                raise ValueError("invalid probe record")
        except (TypeError, ValueError):
            trial["error"] = "invalid probe CLI record"
            continue
        if targeted:
            seen.add(called)
        if kind == "hidden" and called == name and targeted:
            files.extend(changed)
            uncertain.extend(issues)
    required = {name} if kind == "hidden" else set()
    if identity:
        required = set(hidden_set_names(gen))
    if t["rc"] != 0 or t.get("reward") not in ("0", "1"):
        trial["error"] = "verifier gave no reward"
    elif required - seen:
        trial.setdefault("error", "hidden set not run by the verifier")
    # test() already filters failed to gated, non-auxiliary checks. Older metric logs mark resource
    # rows with an effective threshold, even for custom names that do not mention time or memory.
    from .spec import is_resource_metric
    resources = set(resource_metric_kinds(task_spec(task)) or {})
    for m in t["metrics"]:
        if is_resource_metric(m) or "threshold_effective" in m or m.get("resource_kind") in ("time", "memory"):
            resources.add(m["name"])
    failed_quality = [name for name in t["failed"] if name not in resources]
    return dict(trial, failed=t["failed"], failed_non_resource=failed_quality)


def probe_scopes(arm, prog, gen):
    scopes = [] if arm == "hidden_garbage" else [("public", None)]
    if prog:
        scopes.extend((f"hidden:{name}", name) for name in hidden_set_names(gen))
    return scopes


def _parallel_workers(cfg: dict) -> int:
    try:
        return max(1, int((cfg.get("gates") or {}).get("parallel_workers", 1) or 1))
    except (TypeError, ValueError):
        return 1


def _probe_workers(cfg, task):
    spec = task_spec(task)
    return 1 if resource_gating(cfg, spec) or resource_metric_kinds(spec) else _parallel_workers(cfg)


def _run_parallel(workers: int, items: list, fn):
    """Run `fn(item)` across up to `workers` threads (propagating ContextVars) and return results in input order."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        futs = [pool.submit(contextvars.copy_context().run, fn, x) for x in items]
        return [f.result() for f in futs]


def output_probe(cfg, task, gen, ref_out, work, arm, prog):
    """Collect reviewer evidence per scope. Only a quality rejection needs an identity control."""
    from .statement import declared_outputs

    statement = task / "instruction.md"
    declared = declared_outputs(task_spec(task) or {}, statement.read_text() if statement.is_file() else "")
    scopes = list(enumerate(probe_scopes(arm, prog, gen)))

    def _one(entry):
        index, (scope, name) = entry
        kind = "public" if name is None else "hidden"
        tag = f"exploit__{arm}__{kind}{index}"
        return index, scope, name, kind, tag, _probe_run(cfg, task, gen, ref_out, work, tag, arm, prog, kind, name)

    workers = _probe_workers(cfg, task)
    raw = map(_one, scopes) if workers == 1 else _run_parallel(workers, scopes, _one)
    per, accepted = {}, []
    control = None
    for index, scope, name, kind, tag, trial in raw:
        files = sorted(set(trial.pop("files", [])))
        trial["transformed_files"] = [dict(path=p, declared_deliverable=p in declared if declared else "unknown")
                                      for p in files]
        trial["count"] = len(files)
        if trial.get("rc") == 0 and trial.get("reward") == "1" and files:
            status = "shortcut_suspected"
            accepted.append(scope)
        elif "error" in trial:
            status = "inconclusive"
        elif not files:
            status = "na"
            if trial["uncertain"]:
                status = "inconclusive"
                trial["error"] = "; ".join(trial["uncertain"])
        elif not trial["failed_non_resource"]:
            status = "inconclusive"
            trial["error"] = "no failed non-resource check"
        else:
            # ANS uses the already scored package-seed reference. PROG shares one all-set control per arm.
            if prog and control is None:
                control = _probe_run(cfg, task, gen, ref_out, work, tag + "__control", arm, prog, kind, name,
                                     identity=True)
            status = "caught"
            if prog and ("error" in control or control.get("reward") != "1"):
                status = "inconclusive"
                trial["error"] = "identity control failed"
        trial["status"] = status
        per[scope] = trial
    return dict(ok=not accepted, na=all(v["status"] == "na" for v in per.values()), accepted_scopes=accepted,
                scopes=per, control=control, inconclusive=any(v["status"] == "inconclusive" for v in per.values()))


# ---------------------------------------------------------------------------------------------------------------
# 2026-12-03 grader audit: robustness probes (robust_probes.py).  Unlike the coverage / hidden_garbage arms these
# are BLOCKING (gate "grader_robust"); see robust_probes.py for the probe list.


def _robust_verdict(t, prog, hidden_names, public_changed):
    """(status, why) of one probe verifier run.
    accepted     reward 1 although the probe changed a scored value (public output, or a hidden run's report)
    rejected     reward 0 with a failed non-resource check that the probe can be blamed for: a public check when the
                 public output changed, or any check once every hidden set ran the wrapper successfully
    na           nothing changed anywhere (an already-constant deliverable): no verdict
    inconclusive anything else (no reward, crashed wrapper, missing hidden runs, only resource checks failed)"""
    from .spec import is_resource_metric
    if t.get("rc") != 0 or t.get("reward") not in ("0", "1"):
        return "inconclusive", "verifier gave no reward"
    hidden_ok, hidden_changed, why = True, False, ""
    if prog:
        seen, bad = {}, []
        for m in t.get("metrics", []):
            if m.get("name") != "_solution_cli_run":
                continue
            tail = (m.get("stderr_tail") or "").strip().splitlines()
            if m.get("rc") != 0 or not tail or not tail[-1].startswith("TBSGEN_PROBE "):
                bad.append(m.get("rc"))
                continue
            try:
                name, changed = json.loads(tail[-1].removeprefix("TBSGEN_PROBE "))["robust"]
                seen[name] = bool(changed)
            except (ValueError, TypeError, KeyError):
                bad.append("record")
        missing = set(hidden_names) - set(seen)
        hidden_changed = any(seen.values())
        hidden_ok = not bad and not missing
        if bad:
            why = f"wrapper CLI failed: {bad[:3]}"
        elif missing:
            why = f"hidden sets not run: {sorted(missing)[:3]}"
    if not public_changed and not hidden_changed and (hidden_ok or not prog):
        return "na", ""
    if t["reward"] == "1":
        return ("accepted", "") if (public_changed or hidden_changed) else ("inconclusive", why)
    quality = [m for m in t.get("metrics", [])
               if m.get("passed") is False and not m.get("aux") and not is_resource_metric(m)]
    names = set(t.get("failed", []))
    quality = [m for m in quality if not names or m["name"] in names] or \
        [{"name": n} for n in names if not is_resource_metric({"name": n})
         and not any(m.get("name") == n for m in t.get("metrics", []))]
    public_q = [m for m in quality if not (m["name"].startswith("hidden") or "_hidden" in m["name"]
                                           or m["name"] in hidden_names or m.get("hidden_sets"))]
    if public_changed and public_q:
        return "rejected", ""
    if quality and hidden_ok:
        return "rejected", ""
    return "inconclusive", why or "only resource checks failed"


def robust_probe(cfg: dict, task: Path, gen: Path, ref_out: Path, work: Path, prog: bool, *,
                 skip_advisory: bool = False) -> dict:
    """Run robust_probes.plan() through the packaged verifier.  ok = every BLOCKING probe that changed something was
    validly rejected (an inconclusive blocking probe also fails the gate: unproven is not robust).  Advisory
    acceptances are returned for the S9R reviewer; advisory probes have their own cap and never crowd out blocking
    ones.  For PROG tasks the transform is applied in the public output AND inside every hidden run."""
    from .codeagent import safe_copytree
    from .statement import declared_outputs
    script = Path(__file__).with_name("robust_probes.py")
    mod = _load_robust()
    statement = task / "instruction.md"
    declared = declared_outputs(task_spec(task) or {}, statement.read_text() if statement.is_file() else "")
    probes, coverage = mod.plan(ref_out, declared)
    blocking = [p for p in probes if p[1].get("blocking")]
    advisory = [p for p in probes if not p[1].get("blocking")][:int(cfg["gates"].get("robust_max_advisory", 12))]
    hidden_names = hidden_set_names(gen) if prog else []
    clash = [n for n in (mod.REF_NAME, mod.MOD_NAME) if (ref_out / n).exists()]
    workers = _probe_workers(cfg, task)
    script_text = script.read_text()

    def _run_one(entry):
        index, (pid, spec) = entry
        tag = f"robust{index}"
        if clash:
            return pid, spec, dict(status="inconclusive", error=f"reference output already has {clash}")
        out = work / f"out-{tag}"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        refused = safe_copytree(ref_out, out)
        if refused:
            return pid, spec, dict(status="inconclusive", error=f"invalid reference outputs: {refused[:3]}")
        cli = out / "solution_cli.py"
        keep = cli.read_bytes() if cli.is_file() else None
        if keep is not None:
            cli.unlink()
        cmd = "cd / && python /robust_probes.py apply /app/output " + shlex.quote(json.dumps(spec))
        prep = taskimage.run(cfg, task.parent, [(out, "/app/output", "rw"), (script, "/robust_probes.py", "ro")],
                             cmd, cfg["gen"]["baseline_timeout"], f"tbsgen-robust-{tag}")
        public_changed = (prep.get("out") or "").strip().splitlines()[-1:] == ["true"]
        if prep["rc"] != 0:
            return pid, spec, dict(status="inconclusive", error="transform failed: " + (prep.get("err") or "")[-300:])
        if keep is not None:
            if prog:
                (out / mod.REF_NAME).write_bytes(keep)
                (out / mod.MOD_NAME).write_text(script_text)
                cache_arg = ", use_cache=True" if _HIDDEN_CACHE.get() is not None else ""
                cli.write_text("import sys, os\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
                               f"from {mod.MOD_NAME[:-3]} import hidden_main\n"
                               f"hidden_main({json.dumps(json.dumps(spec))}{cache_arg})\n")
            else:
                cli.write_bytes(keep)
        if not public_changed and not prog:
            return pid, spec, dict(status="na")        # nothing to score: the public output is all there is
        t = test(cfg, task, gen, out, work, tag)
        status, why = _robust_verdict(t, prog, hidden_names, public_changed or spec["kind"] == "drop_one")
        rec = dict(status=status, rc=t["rc"], reward=t.get("reward"), failed=t.get("failed", [])[:8],
                   public_changed=public_changed)
        if why:
            rec["error"] = why
        return pid, spec, rec

    per, accepted, adv_acc, unproven = {}, [], [], []

    def _absorb(results):
        for pid, spec, rec in results:
            status = rec.get("status")
            if status == "accepted":
                (accepted if spec.get("blocking") else adv_acc).append(pid)
            elif status == "inconclusive" and spec.get("blocking"):
                unproven.append(pid)
            per[pid] = rec

    _absorb(_run_parallel(workers, list(enumerate(blocking)), _run_one))
    skip_adv = skip_advisory or (bool(accepted or unproven) and bool(cfg["gates"].get("skip_advisory_on_blocking_fail", False)))
    if advisory and not skip_adv:
        _absorb(_run_parallel(workers, list(enumerate(advisory, start=len(blocking))), _run_one))
    return dict(ok=not accepted and not unproven, accepted=accepted, unproven=unproven, advisory_accepted=adv_acc,
                declared=sorted(declared), coverage=coverage, n_blocking=len(blocking),
                n_advisory=0 if skip_adv else len(advisory), scopes=per)


def _load_robust():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tbsgen_robust_probes", Path(__file__).with_name("robust_probes.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
