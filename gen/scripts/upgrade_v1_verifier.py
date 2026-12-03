#!/usr/bin/env python3
"""Upgrade a v1 (tbs-datapipe / old81 / new244) task's verifier to the v2 isolation model, in a COPY.

v1 tests/_metrics.py (md5 a6d88b0f / ac515ec7) runs the agent program as `nobody` but
  * chmods /app recursively THROUGH symlinks (an agent-planted /app/t -> /tests/truth becomes world-readable), and
    locks /tests with chmod that also follows links;
  * never kills what the program leaves behind, and test.sh writes reward.txt with plain `echo` into a /logs dir that
    the sandbox uid can write -> a detached child rewrites reward 0 -> 1.
The v2 helper (tbsgen templates_metrics.py: _open_workspace / _lock_tree without following links, verified lock,
_lock_logs, process reaping, O_EXCL reward file) fixes both.  Its public API is a superset of v1's (check,
run_solution, hidden_sets, hidden_value, hidden_aggregate) and check() keeps v1's semantics (NaN/inf fail).

This script: copy TASK to DEST, replace tests/_metrics.py with the v2 template configured like a non-timed task
(TIMING_REPEATS=1, RESOURCE_GATING=False: v1 runtime checks were literal asserts -> kept literal by
RESOURCE_GATING ... see below), replace tests/test.sh with the v2 test.sh.  It never edits the library in place.

Resource checks: v1 asserted hidden_runtime_* literally.  With RESOURCE_GATING=False the v2 helper only RECORDS
resource metrics, which would silently drop those checks; we set RESOURCE_GATING=True and SPEED_BASE=None so they
stay literal asserts (ratio 1.0), exactly as in v1.
"""
import shutil, sys
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[1] / "src/tbsgen/templates_metrics.py"
TEST_SH = """#!/bin/bash
set -uo pipefail
mkdir -p /logs/verifier
cd /tests
python /tests/_metrics.py --reap >/dev/null 2>&1
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/metrics.jsonl
python -m pytest -q -p no:cacheprovider /tests/test_outputs.py
rc=$?
if ! python /tests/_metrics.py --finalize-reward "$rc"; then
  pkill -KILL -u nobody 2>/dev/null
  rm -f /logs/verifier/reward.txt
  echo 0 > /logs/verifier/reward.txt
fi
"""
V1_MD5 = {"a6d88b0fbe79da126dcaa850876f4b9b", "ac515ec7e2ac40c312a75dd4719b9d81"}
V1_TEST_SH_MD5 = {"ee76449e39d8e0d540b70c45c2f89ede"}


def helper_text():
    src = TEMPLATE.read_text()
    subs = {
        "TIMING_REPEATS = 3  # tbsgen:timing_repeats": "TIMING_REPEATS = 1  # tbsgen:timing_repeats",
        "RESOURCE_GATING = False  # tbsgen:resource_gating": "RESOURCE_GATING = True  # tbsgen:resource_gating",
        "TIMING_BUDGET_SEC = 300.0  # tbsgen:timing_budget": "TIMING_BUDGET_SEC = 0.0  # tbsgen:timing_budget",
    }
    for a, b in subs.items():
        if a not in src:
            raise SystemExit(f"template marker missing: {a}")
        src = src.replace(a, b)
    return src


def _plain_file(p: Path) -> bool:
    return p.is_file() and not p.is_symlink()


def upgrade(task: Path, dest: Path, force=False):
    """Copy task to dest (must not exist, must not overlap task) and swap in the v2 verifier helper + test.sh."""
    import hashlib
    import os
    task, dest = Path(task), Path(dest)
    rt, rd = task.resolve(), dest.resolve()
    if rd == rt or rt in rd.parents or rd in rt.parents:
        raise SystemExit(f"refusing overlapping paths: {task} -> {dest}")
    if dest.exists() or dest.is_symlink():
        raise SystemExit(f"{dest} exists")
    for rel in ("tests", "tests/_metrics.py", "tests/test.sh"):
        if (task / rel).is_symlink():
            raise SystemExit(f"{task.name}: {rel} is a symlink")
    m = hashlib.md5((task / "tests/_metrics.py").read_bytes()).hexdigest()
    t = hashlib.md5((task / "tests/test.sh").read_bytes()).hexdigest()
    if not force and (m not in V1_MD5 or t not in V1_TEST_SH_MD5):
        raise SystemExit(f"{task.name}: not a known v1 verifier (_metrics {m}, test.sh {t})")
    shutil.copytree(task, dest, symlinks=True)
    for rel, text, mode in (("tests/_metrics.py", helper_text(), 0o644), ("tests/test.sh", TEST_SH, 0o755)):
        p = dest / rel
        if not _plain_file(p) or p.parent.is_symlink():
            raise SystemExit(f"{dest.name}: {rel} is not a plain file in the copy")
        tmp = p.with_name(p.name + ".tbsgen-new")
        tmp.write_text(text)
        tmp.chmod(mode)
        os.replace(tmp, p)                  # replaces the directory entry; never writes through a link
    return dest


if __name__ == "__main__":
    upgrade(Path(sys.argv[1]), Path(sys.argv[2]))
