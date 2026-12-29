"""Code-grounded stages that run on the build host: S3c (fetch the authors' code), S4c (runnability gate) and
S5G (task authoring by a Claude Code agent).

Where things run
  * Third-party code is never executed on the orchestrating machine.  S3c clones on the build host
    (`code.host`, over ssh) into `<code.remote_root>/<run_tag>/<item>/repo` (internal run directory; never in a
    public repository).  S4c / S5G are Harbor jobs on the build host (same launcher route as the S9 teacher:
    `code.agent_launcher` in `code.agent_harbor_root`, environment `code.agent_environment`, the model endpoint
    as the agent's only allowed host besides the install-time network).
  * The task's own image (pkg/) never contains the authors' repository or package: S5G writes task files only
    (generator / solution / tests / baselines / instruction); `_spec/author_code.json` records what the reference
    and the generator use from the authors' code, and S7's ready-made check is extended with the repository,
    package and main function names (prerelease.readymade_check(author_names=...)).

S3c   `S3c_code.json`: repo, commit SHA, size, languages, licence (recorded only), LFS skipped, size cap
      (`code.max_repo_mb`, default 500).  Zenodo / CRAN / PyPI archives: downloaded and unpacked the same way,
      the archive's sha256 is the pin.  Drops: `code_fetch_failed`, `code_too_large`.
S4c   A Claude Code agent installs the environment in a Docker image on the build host (network allowed while
      installing, within `code.runnability_timeout_s`), runs the authors' example / test / main entry once and
      writes /app/out/runnability.json + run.log + HOWTO.md ("how to run the authors' code").  Drops:
      `code_not_runnable`, `code_needs_gpu`, `code_needs_commercial_license` (MATLAB tried under Octave first;
      Mathematica, commercial solvers -> drop), `code_runnability_agent_failed`.
S5G   A Claude Code agent with the paper, the repository, HOWTO.md and the harness contract (S5_SPEC / S6A_GEN /
      METRICS_API) writes exactly the files S5 + S6A write (_spec/spec.json and task/{generator,solution,tests,
      baselines,instruction.md}) and may run them in its container until reference and baselines separate.
      Then the unchanged S6A_run -> S6B -> S6C -> S7 -> S8 -> PKG -> S9 -> S9R -> S10 take over.
      `code.authoring = "single_call"` keeps the old S5 + S6A path (fallback).

Budget: an agent job reserves `code.agent_est_usd` in the ledger (stage S4c / S5G, the teacher model) and is
settled with Claude Code's reported cost (or token usage x models.prices).  Per paper the job is capped in time
(`code.authoring_timeout_s`, default 7200) and, through Claude Code `--max-budget-usd`, in estimated spend
(`code.authoring_max_usd`, default 20).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from urllib.parse import quote

from . import failclass
from .state import read_json, write_json

# ----------------------------------------------------------------------------------------------- remote shell


def _c(cfg: dict) -> dict:
    return cfg.get("code") or {}


def ssh_run(cfg: dict, cmd: str, timeout: float = 600, stdin: bytes | None = None) -> dict:
    """Run a shell command on the build host.  -> {rc, out, err}.  host=None/"local" is for tests only (it never
    executes third-party code: the commands are fixed git / curl / tar / du calls)."""
    host = _c(cfg).get("host")
    args = ["bash", "-lc", cmd] if host in (None, "", "local") else \
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30", host, cmd]
    try:
        p = subprocess.run(args, input=stdin, capture_output=True, timeout=timeout)
        return dict(rc=p.returncode, out=p.stdout.decode("utf8", "replace")[-20000:],
                    err=p.stderr.decode("utf8", "replace")[-4000:])
    except subprocess.TimeoutExpired:
        return dict(rc=-9, out="", err=f"timeout after {timeout}s")
    except OSError as e:
        return dict(rc=-1, out="", err=f"{type(e).__name__}: {e}")


def run_id(cfg: dict) -> str:
    """A persistent unique id of this run directory (run_id.txt in the run root, created once)."""
    root = Path(str((cfg.get("run") or {}).get("root") or "."))
    f = root / "code_run_id.txt"
    if not f.exists():
        root.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(f"{root.name[:40]}-{uuid.uuid4().hex[:8]}\n")
        try:
            os.link(tmp, f)                 # atomic create-if-absent
        except FileExistsError:
            pass
        tmp.unlink()
    return f.read_text().strip()


def remote_item_dir(cfg: dict, item_id: str) -> str:
    root = _c(cfg).get("remote_root")
    if not root or not str(root).startswith("/"):
        raise ValueError("code.remote_root must be an absolute build-host directory for the authors' code")
    if not re.fullmatch(r"[A-Za-z0-9._:-]+", item_id):
        raise ValueError(f"unsafe item id {item_id!r}")
    tag = _c(cfg).get("run_tag") or run_id(cfg)
    return f"{root.rstrip('/')}/{tag}/{item_id}"


# ----------------------------------------------------------------------------------------------- S3c
FETCH_SH = r"""
set -uo pipefail
ROOT={root}; D={dir}; URL={url}; KIND={kind}; MAXMB={maxmb}; REF={ref}; VIA={kind}
emit() {{ echo "TBSGEN_RESULT $1"; }}
case "$D" in "$ROOT"/*) ;; *) emit '{{"ok": false, "why": "bad_dir"}}'; exit 0 ;; esac
mkdir -p "$D" && cd "$D" || {{ emit '{{"ok": false, "why": "fetch_error", "err": "cannot create item dir"}}'; exit 0; }}
[ "$(pwd -P)" = "$(cd "$D" && pwd -P)" ] || exit 1
W=$(mktemp -d "$D/fetch.XXXXXX") || {{ emit '{{"ok": false, "why": "fetch_error", "err": "mktemp"}}'; exit 0; }}
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/dl"
if [ "$KIND" = git ]; then
  export GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
  # a 30 s reachability probe first: a host that hangs (e.g. github.com from the build host) must not eat the full
  # clone timeout before the codeload fallback below
  if ! timeout 30 git ls-remote -q "$URL" HEAD > /dev/null 2> "$W/dl/clone.err" || \
     ! timeout {tmo} git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=120 clone --quiet --depth 1 \
       --no-recurse-submodules ${{REF:+--branch "$REF"}} "$URL" "$W/repo.tmp" 2> "$W/dl/clone.err"; then
    rm -rf "$W/repo.tmp"
    # GitHub fallback (github.com unreachable from the build host while api / codeload work): resolve the default
    # branch head SHA through the API, download that exact commit's tarball from codeload (still pinned to the SHA)
    GH=$(echo "$URL" | sed -nE 's#^https://github\.com/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)\.git$#\1#p')
    SHA=""
    if [ -n "$GH" ]; then
      SHA=$(timeout 60 curl -sSf -H "Accept: application/vnd.github.sha" "https://api.github.com/repos/$GH/commits/${{REF:-HEAD}}" 2>/dev/null | grep -E '^[0-9a-f]{{40}}$' || true)
    fi
    if [ -z "$SHA" ] || ! timeout {tmo} curl -sSfL --max-filesize $((MAXMB*1024*1024)) -o "$W/dl/archive.tgz" \
         "https://codeload.github.com/$GH/tar.gz/$SHA" 2>> "$W/dl/clone.err"; then
      emit "{{\"ok\": false, \"why\": \"clone_failed\", \"err\": $(tail -c 400 "$W/dl/clone.err" | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))')}}"; exit 0
    fi
    mkdir -p "$W/repo.tmp" && tar xzf "$W/dl/archive.tgz" -C "$W/repo.tmp" --strip-components=1 --no-same-owner 2>/dev/null || {{
      emit '{{"ok": false, "why": "unpack_failed"}}'; exit 0; }}
    find "$W/repo.tmp" -type l -delete
    VIA=codeload
  else
    SHA=$(git -C "$W/repo.tmp" rev-parse HEAD)
  fi
  PIN="$SHA"
else
  if ! timeout {tmo} curl -sSfL --max-filesize $((MAXMB*1024*1024)) -o "$W/dl/archive" "$URL" 2> "$W/dl/curl.err"; then
    emit "{{\"ok\": false, \"why\": \"download_failed\", \"err\": $(tail -c 400 "$W/dl/curl.err" | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))')}}"; exit 0
  fi
  PIN=sha256:$(sha256sum "$W/dl/archive" 2>/dev/null | cut -d' ' -f1 || shasum -a 256 "$W/dl/archive" | cut -d' ' -f1); SHA=""
  mkdir -p "$W/repo.tmp"
  (cd "$W/repo.tmp" && (unzip -q ../dl/archive 2>/dev/null || tar xf ../dl/archive 2>/dev/null)) || {{
    emit '{{"ok": false, "why": "unpack_failed"}}'; exit 0; }}
  n=$(ls -A "$W/repo.tmp" | wc -l | tr -d ' ')
  if [ "$n" = 1 ] && [ -d "$W/repo.tmp/$(ls -A "$W/repo.tmp")" ]; then
    TOP="$W/repo.tmp/$(ls -A "$W/repo.tmp")"
    [ -L "$TOP" ] && {{ emit '{{"ok": false, "why": "unpack_failed", "err": "top-level link"}}'; exit 0; }}
    mv "$TOP" "$W/repo.tmp2" && rmdir "$W/repo.tmp" && mv "$W/repo.tmp2" "$W/repo.tmp"; fi
  # archives may carry links: drop every link (a link can point anywhere on the build host)
  find "$W/repo.tmp" -type l -delete
fi
cd "$W/repo.tmp/.." || exit 1
find "$W/repo.tmp" -type l -delete                 # links can point anywhere on the build host (both branches)
MB=$(python3 -c 'import os,sys;print(int(sum(os.path.getsize(os.path.join(d,f)) for d,ds,fs in os.walk("repo.tmp") if not (ds.remove(".git") if ".git" in ds else None) for f in fs if not os.path.islink(os.path.join(d,f)))/1048576+0.999))')
if [ "$MB" -gt "$MAXMB" ]; then rm -rf "$W/repo.tmp"; emit "{{\"ok\": false, \"why\": \"too_large\", \"mb\": $MB}}"; exit 0; fi
# immutable per pin: <item>/<pin>/repo is never replaced (another run / fetch of the same pin reuses it)
PD="$D/pins/$(echo "$PIN" | tr ':' '-' | cut -c1-72)"
mkdir -p "$D/pins"
if [ ! -d "$PD/repo" ]; then
  # atomic publish: a complete <pin>/ appears with one rename; a concurrent fetch of the same pin keeps the first
  mkdir -p "$W/pub" && mv "$W/repo.tmp" "$W/pub/repo" && echo "$PIN" > "$W/pub/PIN" && \
    mv -T "$W/pub" "$PD" 2>/dev/null || mv "$W/pub" "$PD" 2>/dev/null || true
fi
[ -d "$PD/repo" ] && [ "$(cat "$PD/PIN" 2>/dev/null)" = "$PIN" ] || {{ emit '{{"ok": false, "why": "fetch_error", "err": "pin publish failed"}}'; exit 0; }}
cd "$PD" || exit 1
LFS=$(grep -l "filter=lfs" repo/.gitattributes 2>/dev/null | wc -l | tr -d ' ')
python3 - "$PIN" "$SHA" "$MB" "$LFS" "$PD" "$VIA" <<'EOF'
import json, os, sys, collections
pin, sha, mb, lfs, pd, via = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
EXT = {{".py": "Python", ".ipynb": "Python", ".r": "R", ".jl": "Julia", ".m": "MATLAB", ".c": "C", ".h": "C",
       ".cpp": "C++", ".cc": "C++", ".hpp": "C++", ".f90": "Fortran", ".f": "Fortran", ".rs": "Rust", ".go": "Go",
       ".java": "Java", ".wl": "Mathematica", ".nb": "Mathematica", ".cu": "CUDA", ".pyx": "Cython", ".stan": "Stan"}}
langs = collections.Counter(); files = 0; deps = []; lic = None
DEP = {{"requirements.txt", "environment.yml", "environment.yaml", "setup.py", "pyproject.toml", "setup.cfg",
       "DESCRIPTION", "Project.toml", "Cargo.toml", "CMakeLists.txt", "Makefile", "Dockerfile", "renv.lock"}}
for dp, dn, fn in os.walk("repo"):
    dn[:] = [d for d in dn if d not in (".git", "node_modules")]
    for f in fn:
        files += 1
        p = os.path.join(dp, f)
        e = os.path.splitext(f)[1].lower()
        if os.path.islink(p):
            continue
        try:
            sz = os.path.getsize(p)
        except OSError:
            continue
        if e in EXT:
            langs[EXT[e]] += sz
        if f in DEP or f.startswith("requirements"):
            deps.append(os.path.relpath(p, "repo"))
        if dp == "repo" and f.upper().startswith(("LICENSE", "LICENCE", "COPYING")) and lic is None \
                and os.path.isfile(p) and not os.path.islink(p) and sz:      # never follow a link out of the tree
            lines = open(p, errors="ignore").read(300).strip().splitlines()
            lic = lines[0][:120] if lines else None
print("TBSGEN_RESULT " + json.dumps(dict(ok=True, pin=pin, sha=sha or None, size_mb=mb, lfs_skipped=bool(lfs),
      remote_dir=pd, via=via or "git",
      files=files, languages={{k: round(v / 1024) for k, v in langs.most_common(6)}}, dep_files=sorted(deps)[:20],
      license_file=lic)))
EOF
"""


def fetch_spec(primary: dict) -> dict:
    """What S3c fetches for the S3b primary record: a git URL (GitHub / GitLab / Bitbucket / Bioconductor) or an
    archive URL (Zenodo software record, CRAN / PyPI source distribution)."""
    h = primary.get("host")
    if h in ("github", "gitlab", "bitbucket"):
        return dict(kind="git", url=(primary.get("url") or "").rstrip("/") + ".git", ref=None)
    if h == "bioconductor" and primary.get("git"):
        return dict(kind="git", url=primary["git"], ref=None)
    if h == "zenodo":
        rec = str(primary.get("key", "")).split(":")[-1]
        files = [f for f in primary.get("files") or [] if re.search(r"\.(zip|tar\.gz|tgz|tar)$", f, re.I)]
        if not files:
            return dict(kind="none", why="zenodo record without an archive")
        # file keys can hold spaces / '#' / '?' (e.g. "...-9eef031 2.zip"): quote each path segment, keep the '/'
        return dict(kind="archive", url=f"https://zenodo.org/records/{rec}/files/{quote(files[0], safe='/')}?download=1",
                    ref=None, zenodo=rec)
    if h == "cran":
        return dict(kind="archive", url="", ref=None, cran=str(primary.get("key", "")).split(":")[-1])
    if h == "pypi":
        return dict(kind="pypi", name=str(primary.get("key", "")).split(":")[-1])
    return dict(kind="none", why=f"host {h} not fetchable")


def s3c_fetch(cfg: dict, item_id: str, primary: dict, runner=None) -> dict:
    run = runner or (lambda cmd, timeout: ssh_run(cfg, cmd, timeout=timeout))
    spec = fetch_spec(primary)
    if spec["kind"] == "pypi":                          # resolve the sdist URL on the build host side
        st, d = _pypi_sdist(spec["name"], cfg)
        spec = dict(kind="archive", url=d, ref=None) if st else dict(kind="none", why=d)
    if spec.get("cran"):
        tb = _cran_tarball(str(spec["cran"]), cfg)
        spec = dict(kind="archive", url=_cran_url(str(spec["cran"]), tb, cfg), ref=None) if tb else \
            dict(kind="none", why="CRAN version unknown")
    if spec.get("zenodo"):
        spec = _zenodo_pick(spec, int(_c(cfg).get("max_repo_mb", 500)), cfg)
    if spec["kind"] == "none":
        return dict(ok=False, why="unsupported", detail=spec.get("why"))
    d = remote_item_dir(cfg, item_id)
    mx = int(_c(cfg).get("max_repo_mb", 500))
    tmo = int(_c(cfg).get("fetch_timeout_s", 900))
    sh = FETCH_SH.format(root=shlex.quote(str(_c(cfg)["remote_root"]).rstrip("/")), dir=shlex.quote(d),
                         url=shlex.quote(str(spec["url"])), kind=spec["kind"], maxmb=mx,
                         ref=shlex.quote(spec.get("ref") or ""), tmo=tmo)
    # probe (30 s) + clone (tmo) + API (60 s) + codeload download (tmo) + unpack / size / publish
    r = run(sh, 2 * tmo + 300)
    res = None
    for line in reversed((r.get("out") or "").splitlines()):
        if line.startswith("TBSGEN_RESULT "):
            try:
                res = json.loads(line[len("TBSGEN_RESULT "):])
            except ValueError:
                pass
            break
    if res is None:
        return dict(ok=False, why="fetch_error", rc=r.get("rc"), err=(r.get("err") or "")[-400:], transient=True)
    res.setdefault("remote_dir", d)
    return dict(res, source=spec, host=_c(cfg).get("host"))


def _pypi_sdist(name: str, cfg: dict) -> tuple[bool, str]:
    from .codegate import http_json
    st, d = http_json(f"https://pypi.org/pypi/{name}/json", cfg)
    if st != 200 or not isinstance(d, dict):
        return False, f"pypi {st}"
    for u in d.get("urls") or []:
        if u.get("packagetype") == "sdist":
            return True, u["url"]
    return False, "no sdist"


def _cran_url(name: str, tarball: str, cfg: dict) -> str:
    """src/contrib/<tarball> while the version is current; a package removed from CRAN (or superseded) keeps its
    sources only under src/contrib/Archive/<name>/ -- crandb still reports that last version."""
    current = f"https://cran.r-project.org/src/contrib/{tarball}"
    from .codegate import http_head
    if http_head(current, cfg) == 200:
        return current
    return f"https://cran.r-project.org/src/contrib/Archive/{name}/{tarball}"


def _zenodo_pick(spec: dict, max_mb: int, cfg: dict) -> dict:
    """A Zenodo record often carries several archives (code + data dumps).  Take the smallest archive that fits
    code.max_repo_mb instead of the first one listed (2026-11-27: a 7 GB data tarball listed first hid the code);
    when sizes are unknown keep the first archive.  No fitting archive -> kind none (too_large, not retried)."""
    from .codegate import http_json
    st, d = http_json(f"https://zenodo.org/api/records/{spec['zenodo']}", cfg)
    if st != 200 or not isinstance(d, dict):
        return spec
    arch = [(f.get("key") or "", int(f.get("size") or 0)) for f in d.get("files") or []
            if re.search(r"\.(zip|tar\.gz|tgz|tar)$", f.get("key") or "", re.I)]
    if not arch:
        return spec
    fit = sorted((s, k) for k, s in arch if 0 < s <= max_mb * 1024 * 1024)
    if not fit:
        return dict(kind="none", why=f"zenodo archives all larger than {max_mb} MB: "
                                     + ", ".join(f"{k} ({s // 1048576} MB)" for k, s in arch[:4]))
    key = fit[0][1]
    # A superseded record id redirects (302) to its newest version; the API answer carries that version's id, and the
    # old id's /files/ URLs return 404 (2026-11-27: records 8382876 -> 10615686, 10552675 -> 10607854).
    rec = str(d.get("id") or spec["zenodo"])
    return dict(spec, url=f"https://zenodo.org/records/{rec}/files/{quote(key, safe='/')}?download=1")


def _cran_tarball(name: str, cfg: dict) -> str | None:
    from .codegate import http_json
    st, d = http_json(f"https://crandb.r-pkg.org/{name}", cfg)
    if st == 200 and isinstance(d, dict) and d.get("Version"):
        return f"{name}_{d['Version']}.tar.gz"
    return None


# ----------------------------------------------------------------------------------------------- agent jobs
AGENT_TASK_TOML = """schema_version = "1.0"
[task]
name = "tbsgen-{kind}/{item}"
description = "tbsgen {kind} agent job for {item}"
[metadata]
generator = "tbsgen code-grounded {kind}"
[verifier]
timeout_sec = 300.0
network_mode = "no-network"
[agent]
timeout_sec = {timeout:.1f}
# installs need package indexes / code hosts while the agent works (build host only; the packaged task the solver
# sees keeps its own offline policy).  The model endpoint is added per run (agents[].extra_allowed_hosts).
network_mode = "allowlist"
allowed_hosts = {hosts}
[environment]
build_timeout_sec = 1800.0
cpus = {cpus}
memory_mb = {mem}
storage_mb = 20480
gpus = 0
network_mode = "public"
"""

AGENT_DOCKERFILE = """FROM {image}
# toolchains are installed by the agent while it works (allowlisted package hosts), not at build time
WORKDIR /app
COPY work /work
{repo_check}{hook_setup}
RUN mkdir -p /app/out /logs/verifier && chmod -R a+rwX /work /app
"""

IMAGE_LINT_CHECK = r"""        linter = Path("/work/contract/lint_image.py")
        if not bad_dirs and (env / "Dockerfile").is_file() and linter.is_file():
            cmd = [sys.executable, str(linter), str(env)]
            if spec.is_file():
                cmd.append(str(spec))
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                msg = (r.stdout or r.stderr or "lint_image.py failed").strip()
                problems.append("task/environment/Dockerfile failed /work/contract/lint_image.py:\n" + msg[:1500])"""


STOP_HOOK_SCRIPT = r"""#!/usr/bin/env python3
# Claude Code Stop hook for S5G authoring jobs: run spec + deliverable preflight before exiting so a small
# schema or environment lint mistake is fixed in 1 hot-cache turn instead of dropping a $7+ authoring job.
import json
import os
import subprocess
import sys
from pathlib import Path

NEED = {need}
IMAGE_OUTPUTS = {image_outputs}
COUNTER = Path("/tmp/.tbsgen_stop_blocks")
MAX_BLOCKS = 2


def main():
    manual = "--check" in sys.argv[1:]
    raw = "" if manual else (sys.stdin.read() if not sys.stdin.isatty() else "")
    try:
        ev = json.loads(raw) if raw.strip() else {{}}
    except ValueError:
        ev = {{}}
    if not manual and ev.get("stop_hook_active"):
        return
    try:
        used = int(COUNTER.read_text().strip()) if COUNTER.exists() else 0
    except (OSError, ValueError):
        used = 0
    if not manual and used >= MAX_BLOCKS:
        return

    out = Path("/app/out")
    problems = []
    missing = [p for p in NEED if not (out / p).is_file()]
    if missing:
        problems.append("Missing required deliverables under /app/out: " + ", ".join(missing))

    spec = out / "_spec/spec.json"
    checker = Path("/work/contract/check_spec.py")
    if spec.is_file() and checker.is_file():
        r = subprocess.run([sys.executable, str(checker), str(spec)], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            msg = (r.stdout or r.stderr or "check_spec.py failed").strip()
            problems.append("spec.json failed /work/contract/check_spec.py:\n" + msg[:1500])

    env = out / "task/environment"
    if IMAGE_OUTPUTS and env.is_dir():
        bad_dirs = [p.name for p in env.iterdir() if p.is_dir()]
        if bad_dirs:
            problems.append("Remove subdirectories from /app/out/task/environment/ before finishing: " + ", ".join(sorted(bad_dirs)))
{lint_check}
    self_check = Path("/work/contract/self_check.py")
    task_dir = out / "task"
    if task_dir.is_dir() and self_check.is_file():
        r = subprocess.run([sys.executable, str(self_check), str(out)], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            msg = (r.stdout or r.stderr or "").strip()
            if msg:
                problems.append("task failed /work/contract/self_check.py:\n" + msg[:1500])

    if not problems:
        if manual:
            print("OK")
        return
    if manual:
        print("\n\n".join(problems))
        sys.exit(1)
    try:
        COUNTER.write_text(str(used + 1))
    except OSError:
        pass
    reason = ("Fix these preflight issues before finishing (attempt "
              f"{{used + 1}}/{{MAX_BLOCKS}}):\n\n" + "\n\n".join(problems))
    print(json.dumps({{"decision": "block", "reason": reason}}))


if __name__ == "__main__":
    main()
"""

CLAUDE_STOP_SETTINGS = json.dumps({
    "hooks": {
        "Stop": [{
            "hooks": [{
                "type": "command",
                "command": "python3 /work/contract/stop_check.py",
                "timeout": 45,
            }]
        }]
    }
}, indent=2) + "\n"

RUN_WRAPPER = """#!/bin/bash
# usage: /work/tbsgen-run.sh <command...>   runs the command, records a receipt in /app/out/runs/ (cmd, rc, seconds)
# and the log in /app/out/runs/<n>.log.  S4c accepts "runnable" only with a receipt of rc 0.
mkdir -p /app/out/runs
n=$(ls /app/out/runs/*.json 2>/dev/null | wc -l)
t0=$(date +%s)
"$@" > /app/out/runs/$n.log 2>&1
rc=$?
python3 - "$n" "$rc" "$(( $(date +%s) - t0 ))" "$*" <<'EOF'
import json, sys
n, rc, sec, cmd = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
json.dump(dict(cmd=cmd, rc=rc, seconds=sec, log=f"runs/{n}.log"), open(f"/app/out/runs/{n}.json", "w"))
EOF
tail -n 40 /app/out/runs/$n.log
exit $rc
"""

VERIFY_SH = """#!/bin/bash
# structure check of the agent's deliverable; reward 1 = the expected files exist
mkdir -p /logs/verifier
cp -r /app/out /logs/verifier/out 2>/dev/null || true
python3 /tests/check.py > /logs/verifier/check.txt 2>&1 && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt
"""

CHECK_PY = """import json, os, sys
need = {need}
miss = [p for p in need if not os.path.exists(os.path.join("/app/out", p))]
print("missing:", miss)
sys.exit(1 if miss else 0)
"""


# Recorded on the authoring host so a partial sync cannot look like the no-Dockerfile fallback.
IMAGE_OUTPUT_RECEIPT = """import json
from pathlib import Path
env = Path("/app/out/task/environment")
files = sorted(p.name for p in env.iterdir() if p.is_file()) if env.is_dir() else []
Path("/logs/verifier/image-files.json").write_text(json.dumps(files))
"""


def build_agent_task(cfg: dict, kind: str, item_id: str, work: Path, out: Path, instruction: str, need: list[str],
                     timeout_s: float, image: str | None = None, *, image_outputs: bool = False) -> Path:
    """A Harbor task whose environment has /work (inputs: paper, repo, contract) and whose agent writes /app/out."""
    if out.exists():
        shutil.rmtree(out)
    (out / "environment").mkdir(parents=True)
    shutil.copytree(work, out / "environment" / "work", symlinks=False)
    marker = read_json(work / ".tbsgen-remote-repo", None)
    # the image does not build unless the launcher injected the pinned authors' repo (no model spend otherwise)
    check = (f"RUN test -d /work/repo && test -n \"$(ls -A /work/repo)\" && "
             f"test \"$(cat /work/repo.PIN)\" = {json.dumps(str(marker.get('pin')))} || "
             f"(echo 'authors repo not injected or pin mismatch' >&2; exit 1)") if marker else ""
    hook_setup = ""
    if kind == "S5G" and image_outputs and _c(cfg).get("stop_hook", False) and (out / "environment" / "work" / "contract" / "check_spec.py").is_file():
        hook_script = out / "environment" / "work" / "contract" / "stop_check.py"
        lint = image_outputs and _c(cfg).get("image_lint_contract", False)
        hook_script.write_text(STOP_HOOK_SCRIPT.format(need=json.dumps(need), image_outputs=repr(bool(image_outputs)),
                                                      lint_check=IMAGE_LINT_CHECK + "\n" if lint else ""))
        hook_script.chmod(0o755)
        if not is_agy_agent(stage_agent_ref(cfg, kind)):
            (out / "environment" / "work" / "contract" / "claude-stop-settings.json").write_text(CLAUDE_STOP_SETTINGS)
            hook_setup = ("\nRUN mkdir -p /app/.claude /root/.claude && "
                          "cp /work/contract/claude-stop-settings.json /app/.claude/settings.json && "
                          "cp /work/contract/claude-stop-settings.json /root/.claude/settings.json")
    (out / "environment" / "Dockerfile").write_text(AGENT_DOCKERFILE.format(
        image=image or _c(cfg).get("agent_base_image", "python:3.11-slim"), repo_check=check, hook_setup=hook_setup))
    # S4c run receipts: the agent runs the authors' example through this wrapper (command, exit code, log)
    (out / "environment" / "work" / "tbsgen-run.sh").write_text(RUN_WRAPPER)
    (out / "environment" / "work" / "tbsgen-run.sh").chmod(0o755)
    (out / "tests").mkdir()
    (out / "tests" / "test.sh").write_text(VERIFY_SH)
    (out / "tests" / "test.sh").chmod(0o755)
    check = CHECK_PY.format(need=json.dumps(need))
    if image_outputs:
        check = IMAGE_OUTPUT_RECEIPT + check
    (out / "tests" / "check.py").write_text(check)
    (out / "solution").mkdir()
    (out / "solution" / "solve.sh").write_text("#!/bin/bash\ntrue\n")
    hint = str(_c(cfg).get("agent_hints") or "").strip()
    (out / "instruction.md").write_text(instruction + (f"\n\n## Notes for this build host\n{hint}\n" if hint else ""))
    hosts = [str(h) for h in _c(cfg).get("install_hosts") or []]
    (out / "task.toml").write_text(AGENT_TASK_TOML.format(kind=kind, item=item_id, timeout=float(timeout_s),
                                                          hosts=json.dumps(hosts),
                                                          cpus=int(_c(cfg).get("agent_cpus", 4)),
                                                          mem=int(_c(cfg).get("agent_memory_mb", 16384))))
    return out


def _stage_prefix(kind: str | None) -> str | None:
    return {"S4c": "runnability", "S5G": "authoring"}.get(kind or "")


def stage_agent_ref(cfg: dict, kind: str | None = None) -> str | None:
    """Resolved agent reference (import path or Harbor name) for S4c / S5G."""
    cc = _c(cfg)
    pre = _stage_prefix(kind)
    if pre and cc.get(pre + "_agent"):
        return str(cc[pre + "_agent"])
    if cc.get("agent"):
        return str(cc["agent"])
    from .calib import role
    return role(cfg["calib"], "teacher", "agent")


def is_agy_agent(agent_ref: str | None) -> bool:
    """True when the configured S4c / S5G agent uses Antigravity CLI (e.g. agy_oauth:AgyOAuth)."""
    if not agent_ref:
        return False
    low = str(agent_ref).lower()
    return "agy" in low or "antigravity" in low


def stage_launcher(cfg: dict, kind: str | None = None) -> str | None:
    """Launcher script for S4c / S5G (stage override -> neon_launcher for agy agents -> code.agent_launcher -> teacher)."""
    cc = _c(cfg)
    pre = _stage_prefix(kind)
    if pre and cc.get(pre + "_launcher"):
        return str(cc[pre + "_launcher"])
    if is_agy_agent(stage_agent_ref(cfg, kind)) and cfg["calib"].get("neon_launcher"):
        return str(cfg["calib"]["neon_launcher"])
    if cc.get("agent_launcher"):
        return str(cc["agent_launcher"])
    return cfg["calib"].get("teacher_launcher")


def stage_harbor_root(cfg: dict, kind: str | None = None) -> str | None:
    """Harbor launcher directory for S4c / S5G."""
    cc = _c(cfg)
    pre = _stage_prefix(kind)
    if pre and cc.get(pre + "_harbor_root"):
        return str(cc[pre + "_harbor_root"])
    if is_agy_agent(stage_agent_ref(cfg, kind)) and cfg["calib"].get("neon_harbor_root"):
        return str(cfg["calib"]["neon_harbor_root"])
    if cc.get("agent_harbor_root"):
        return str(cc["agent_harbor_root"])
    return cfg["calib"].get("teacher_harbor_root") or cfg["calib"].get("harbor_root")


def stage_model(cfg: dict, kind: str | None = None) -> str:
    """Model of an S4c / S5G agent job: code.runnability_model for S4c / code.authoring_model for S5G when set,
    else code.agent_model, else calib.neon_model (for agy agents) or calib.teacher_model."""
    c = _c(cfg)
    if (own := _own_route(c, kind)):
        return str(c[own + "_model"])
    if c.get("agent_model"):
        return str(c["agent_model"])
    if is_agy_agent(stage_agent_ref(cfg, kind)):
        return str(cfg["calib"].get("neon_model") or cfg["calib"]["teacher_model"])
    return cfg["calib"]["teacher_model"]


def _own_route(cc: dict, kind: str | None) -> str | None:
    """"runnability" (S4c) / "authoring" (S5G) when that stage has its own model route configured, else None."""
    pre = _stage_prefix(kind)
    return pre if pre and cc.get(pre + "_model") else None


def agent_job_config(cfg: dict, task: Path, job_name: str, jobs_dir: Path, max_usd: float | None,
                     kind: str | None = None) -> dict:
    """Harbor job config of one S4c / S5G agent job.  Supports both Claude Code agents (default) and Antigravity
    CLI agents (e.g. code.authoring_agent = 'agy_oauth:AgyOAuth' for Gemini 4 Neon S5G authoring)."""
    c = cfg["calib"]
    cc = _c(cfg)
    from .calib import AGENT_ENV, _ref, role
    pre = _stage_prefix(kind)
    own = _own_route(cc, kind)
    agent_ref = stage_agent_ref(cfg, kind)
    agy = is_agy_agent(agent_ref)
    if agy:
        kw = {}
        binary = (cc.get(pre + "_binary_path") if pre else None) or c.get("neon_binary_path")
        if binary:
            kw["binary_path"] = str(binary)
        eff = (cc.get(pre + "_effort") if pre else None)
        if eff:
            kw["reasoning_effort"] = str(eff)
        env = {str(k): str(v) for k, v in ((cc.get(pre + "_env") if pre else None) or {}).items()}
        agent = {**_ref(agent_ref, "name", c["harness"]), "model_name": stage_model(cfg, kind)}
        if kw:
            agent["kwargs"] = kw
        if env:
            agent["env"] = env
        hosts = [str(h) for h in (
            (cc.get(pre + "_allowed_hosts") if pre else None)
            or role(c, "neon", "agent_allowed_hosts")
            or cc.get("agent_allowed_hosts")
            or []
        )]
    else:
        effort = (cc.get(own + "_effort") if own else None) or cc.get("agent_effort", "high")
        kw = {"version": c["cc_version"], "reasoning_effort": effort}
        if max_usd and not (own and cc.get(own + "_cli_budget", True) is False):
            kw["max_budget_usd"] = f"{float(max_usd):.2f}"
        env = dict(AGENT_ENV)
        if own:
            env.update({str(k): str(v) for k, v in (cc.get(own + "_env") or {}).items()})
        agent = {**_ref(agent_ref, "name", c["harness"]),
                 "model_name": stage_model(cfg, kind), "kwargs": kw, "env": env}
        hosts = [str(h) for h in (
            (cc.get(pre + "_allowed_hosts") if pre else None)
            or cc.get("agent_allowed_hosts")
            or role(c, "teacher", "agent_allowed_hosts")
            or []
        )]
    if hosts:
        agent["extra_allowed_hosts"] = hosts
    env_ref = cc.get("agent_environment") or role(c, "neon" if agy else "teacher", "environment")
    return {"job_name": job_name, "jobs_dir": str(jobs_dir), "n_attempts": 1, "n_concurrent_trials": 1,
            "timeout_multiplier": 1.0, "agent_timeout_multiplier": 1.0,
            "retry": {"max_retries": 1, "include_exceptions": ["AgentSetupTimeoutError", "EnvironmentStartTimeoutError"]},
            "environment": {**_ref(env_ref, "type", "docker"), "delete": True},
            "verifier": {"disable": False}, "agents": [agent], "tasks": [{"path": str(task.resolve())}]}


def recover_legacy_agent_call(it, kind, rec, conf, ledger):
    # b88e514 recorded the job name in the intent and job config, but only item/stage/model/start in SQLite.
    if (ledger is None or rec.get("reservation_key") or rec.get("state") != "intent"
            or rec.get("kind") != kind or rec.get("ts") is None or rec.get("job_name") != conf["job_name"]
            or rec.get("job_dir") != str(Path(conf["jobs_dir"]) / conf["job_name"])):
        return
    key = f"legacy:{it.item_id}:{kind}:{conf['job_name']}:{rec['ts']}"
    model = conf["agents"][0]["model_name"]
    call = ledger.adopt_legacy_agent_call(key, it.item_id, kind, model, rec["ts"])
    if call is not None:
        rec.update(state="reserved", model=model, reservation_key=key, ledger_call=call)
        write_json(it.p(kind, "run.json"), rec, pool_index=it.pool_index)


def read_agent_run(cfg, it, kind):
    """Supply ledger identity and the launcher route for records written by older workers."""
    from . import calib
    rec = read_json(it.p(kind, "run.json"))
    if rec:
        rec.update(item=it.item_id, ledger_stage=kind)
        if "remote_route" not in rec:
            launcher = stage_launcher(cfg, kind)
            rec["remote_route"] = calib.is_remote_launcher(cfg.get("agent", {}), launcher)
    return rec


def launch_evidence(cfg, rec):
    """Revoke an outstanding permit or recognize its claim, falling back to legacy launch evidence."""
    from .calib import reconcile_launch

    def exists():
        if rec.get("job_dir") and Path(rec["job_dir"]).is_dir():
            return True
        log = rec.get("log")
        return bool(log and Path(log).name == f"{rec['job_name']}.launch.log" and
                    (Path(log).exists() or Path(log + ".exit").exists()))

    return reconcile_launch(cfg["calib"], rec, exists, time.time())


def _fail_launch(cfg, it, kind, rec, ledger):
    from . import calib
    if calib.remote_job(rec):
        reconcile_remote_agent(cfg, it, kind, rec, ledger)
        return rec
    recp = it.p(kind, "run.json")
    rec.pop("confirm_launch_after", None)
    rec.update(state="launch_failed", not_started=True, cost_usd=0.0, cost_kind="not_launched",
               error=rec.get("launch_error") or "launch did not start")
    if ledger is not None:
        rec["ledger_call"] = ledger.cancel_unstarted_job(
            recp.parent.parent.name, recp.parent.name, rec.get("reservation_key"), rec.get("ledger_call"),
            "not_launched", rec["error"])
    write_json(recp, rec, pool_index=it.pool_index)
    return rec


def _confirm_launch(cfg, it, kind, rec, ledger):
    started = launch_evidence(cfg, rec)
    if started is None:
        return rec
    if not started:
        return _fail_launch(cfg, it, kind, rec, ledger)
    del rec["confirm_launch_after"]
    write_json(it.p(kind, "run.json"), rec, pool_index=it.pool_index)
    return rec


S5G_FILES = ["_spec/spec.json", "_spec/author_code.json", "task/instruction.md", "task/generator/generate.py",
             "task/solution/solve.py", "task/tests/measure.py", "task/baselines/mid.py", "task/baselines/naive.py"]


def agent_output_files(kind, *, with_profile=False):
    from .difficulty import DESIGN_FILE
    if kind == "S4c":
        return ["runnability.json", "HOWTO.md"]
    return S5G_FILES + (["_spec/" + DESIGN_FILE] if with_profile else [])


TRANSIENT_AGENT_ERRORS = ("AgentTimeoutError", "NonZeroAgentExitCodeError")


def transient_agent_error(exc) -> bool:
    """API failures, timeouts and non-zero agent exits: worth a new job. Safety refusals are not."""
    return isinstance(exc, str) and (exc.endswith("ApiError") or exc in TRANSIENT_AGENT_ERRORS)


def stopped_early(trial) -> str | None:
    """The agent's session ended normally (no exception) on a turn that did nothing: the last assistant message hit
    max_tokens, or held only thinking (no tool call, no text).  tbs-prod 12-01..12-02: the upstream started returning
    `end_turn` with 0 output tokens after a thinking block (4.9 per 1k requests on 12-02 vs <= 1.2 before), and one
    turn spent its whole 64k output on thinking; Claude Code treats both as the end of the task, so a job stopped
    after 8-55 turns without writing anything.  Returns "max_tokens" / "empty_turn" (worth a new job) or None."""
    if trial is None:
        return None
    p = Path(trial) / "agent" / "claude-code.txt"
    if not p.is_file() or not _inside(Path(trial), p):
        return None
    last = result = None
    try:
        with p.open(errors="replace") as fh:
            for line in fh:
                if '"type":"assistant"' not in line and '"type":"result"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("type") == "assistant":
                    last = d
                elif d.get("type") == "result":
                    result = d
    except OSError:
        return None
    if not result or result.get("is_error") or not last:
        return None
    msg = last.get("message") or {}
    content = [c for c in msg.get("content") or [] if isinstance(c, dict)]
    if "max_tokens" in (msg.get("stop_reason"), result.get("stop_reason")):
        return "max_tokens"
    if not any(c.get("type") == "tool_use" or (c.get("type") == "text" and str(c.get("text") or "").strip())
               for c in content):
        return "empty_turn"
    if result.get("stop_reason") == "tool_use":
        return "tool_use_truncated"
    return None


def _agent_trial_complete(trial, result, kind, required, image_outputs=False, final=False):
    """A trial counts when its stage deliverables are all present. After the final sync (launcher exit status or the
    operator's --synced) a trial also counts when it cannot deliver more files: its agent recorded an exception, or
    the verifier ran on the build host and reported the deliverables missing (the agent finished without them)."""
    if final and (result.get("exception_info") or _verifier_reported_missing(trial)):
        return True
    return _trial_delivered(trial, kind, required, image_outputs)


def _verifier_reported_missing(trial):
    """The structure check ran on the build host (reward 0) and listed missing deliverables."""
    reward = safe_read(trial / "verifier/reward.txt", root=trial)
    check = safe_read(trial / "verifier/check.txt", root=trial)
    return (reward is not None and reward.strip() == "0" and check is not None
            and re.match(r"missing: \[.+\]", check.strip()) is not None)


def _trial_delivered(trial, kind, required, image_outputs=False):
    out = deliverable(dict(trial=trial))
    if not out or any(safe_read(out / name, root=trial) is None for name in required):
        return False
    if image_outputs:
        try:
            files = json.loads(safe_read(trial / "verifier/image-files.json", root=trial) or "null")
        except ValueError:
            return False
        if not isinstance(files, list) or any(not isinstance(name, str) or Path(name).name != name
                                              or name in ("", ".", "..") for name in files):
            return False
        if any(safe_read(out / "task/environment" / name, root=trial) is None for name in files):
            return False
        if "Dockerfile" in files and safe_read(out / "report.md", root=trial) is None:
            return False
    if kind == "S4c":
        try:
            verdict = json.loads(safe_read(out / "runnability.json", root=trial) or "null")
        except ValueError:
            return True  # present but invalid; the stage classifies it
        if isinstance(verdict, dict) and verdict.get("runnable") is True:
            # Presence gates harvest. The stage still judges the commands and exit codes.
            receipts = run_receipts(out)
            for receipt in receipts:
                log = receipt.get("log")
                if isinstance(log, str) and (out / log).is_relative_to(out):
                    if safe_log_tail(out / log, root=out) is None:
                        return False
            return bool(receipts)
    return True


def run_receipts(out):
    receipts = []
    for path in sorted((out / "runs").glob("*.json")):
        try:
            receipt = json.loads(safe_read(path, root=out) or "null")
        except ValueError:
            continue
        if isinstance(receipt, dict):
            receipts.append(receipt)
    return receipts


def _required_outputs(cfg, rec):
    # The staged input preserves the original profile requirement when resolving without --config.
    kind = rec["ledger_stage"]
    has_profile = (cfg.get("difficulty", {}).get("profile_path")
                   or (Path(rec["task"]) / "environment/work/weakness_profile.md").is_file())
    return kind, agent_output_files(kind, with_profile=has_profile)


def complete_remote_agent(cfg, rec, final=False):
    """final: the launcher's final sync has finished (its exit status exists) or the operator confirmed the sync."""
    from .calib import configured_trial_set
    jd = Path(rec["job_dir"])
    summary = read_json(jd / "result.json")
    if not isinstance(summary, dict) or not summary.get("finished_at"):
        return False
    kind, required = _required_outputs(cfg, rec)
    _, complete = configured_trial_set(jd, lambda trial, result: _agent_trial_complete(
        trial, result, kind, required, rec.get("image_outputs", False), final=final))
    return complete


def reconcile_remote_agent(cfg, it, kind, rec, ledger):
    from . import calib
    conf = read_json(Path(rec["config"]), {}) if rec.get("config") else {}
    rec.update(item=it.item_id, ledger_stage=kind)
    if conf:
        rec.update(model=conf["agents"][0]["model_name"], task=conf["tasks"][0]["path"])
    rec.setdefault("model", stage_model(cfg, kind))
    rec.setdefault("task", str(it.p(kind, "task").resolve()))
    rec.setdefault("reservation_key", json.dumps([it.item_id, kind, rec["job_name"]]))
    return calib.reconcile_remote(cfg, rec, ledger, lambda r: write_json(it.p(kind, "run.json"), r, pool_index=it.pool_index))


def launch_agent(cfg: dict, it, kind: str, conf: dict, ledger, est_usd: float, extra: dict | None = None,
                 on_launch_intent=None, started=None, reserve_only=False) -> dict:
    """intent -> reserved -> launched, persisted in <item>/<kind>/run.json (one job per stage attempt).  extra:
    fields stored with the intent (e.g. budget, harden_round) so a resumed job keeps them."""
    from . import calib
    launcher = stage_launcher(cfg, kind)
    remote_route = calib.is_remote_launcher(cfg.get("agent", {}), launcher)
    d = it.p(kind)
    d.mkdir(parents=True, exist_ok=True)
    recp = d / "run.json"
    rec = read_agent_run(cfg, it, kind) or {}
    if rec.get("job_name") != conf["job_name"]:
        rec = dict(item=it.item_id, ledger_stage=kind, job_name=conf["job_name"], state="intent", ts=time.time(), kind=kind, remote_route=remote_route,
                   job_dir=str(Path(conf["jobs_dir"]) / conf["job_name"]), config=str((d / "job.json").resolve()),
                   model=conf["agents"][0]["model_name"], task=conf["tasks"][0]["path"], **(extra or {}))
        (d / "job.json").write_text(json.dumps(conf, indent=1))
        if ledger is not None:
            rec["reservation_key"] = json.dumps([it.item_id, kind, conf["job_name"]])
        write_json(recp, rec, pool_index=it.pool_index)
    else:
        recover_legacy_agent_call(it, kind, rec, conf, ledger)
    model = conf["agents"][0]["model_name"]

    def reserve_job(send=False, adopt_started=False):
        if ledger is None:
            return None
        if not rec.get("reservation_key"):
            rec["reservation_key"] = json.dumps([it.item_id, kind, conf["job_name"]])
            write_json(recp, rec, pool_index=it.pool_index)
        return ledger.reserve_job(rec, lambda r: write_json(recp, r, pool_index=it.pool_index), model, kind, it.item_id, float(est_usd),
                                  send=send, adopt_started=adopt_started)

    if calib.remote_job(rec, ledger) and rec["state"] not in ("finished", "launch_failed"):
        reconcile_remote_agent(cfg, it, kind, rec, ledger)
        return rec
    if rec["state"] in ("intent", "reserved", "cancelled_unstarted"):
        if started is None:
            started = launch_evidence(cfg, rec)
        if started is None:
            return rec
        if started:
            if not rec.get("ledger_call"):
                rec["ledger_call"] = reserve_job(adopt_started=True)
                rec["state"] = "reserved"
                write_json(recp, rec, pool_index=it.pool_index)
            rec.pop("confirm_launch_after", None)
            rec["state"] = "launched"
            write_json(recp, rec, pool_index=it.pool_index)
            return rec
        if rec.get("launch_attempted"):
            return _fail_launch(cfg, it, kind, rec, ledger)
    if rec["state"] in ("intent", "cancelled_unstarted"):
        rec["ledger_call"] = reserve_job()
        rec["model"] = model
        rec["state"] = "reserved"
        write_json(recp, rec, pool_index=it.pool_index)
    if reserve_only:
        return rec
    if rec["state"] == "reserved":
        # one log / exit file per job: an earlier job's launcher (it may exit after its result.json appeared) can
        # never write the exit status this job is judged by
        log = d / f"{conf['job_name']}.launch.log"
        tmux_bin = cfg["calib"].get("tmux_bin", "tmux")
        root = stage_harbor_root(cfg, kind)
        if not (root and launcher):
            if calib.remote_job(rec):
                reconcile_remote_agent(cfg, it, kind, rec, ledger)
                return rec
            rec.update(state="launch_failed", error="code.agent_harbor_root / agent_launcher not set")
            if ledger is not None and rec.get("ledger_call"):
                ledger.settle(rec["ledger_call"], 0.0, status="error", kind="not_launched", note=rec["error"])
            write_json(recp, rec, pool_index=it.pool_index)
            return rec
        inner = (f"cd {shlex.quote(root)} && env -u PYTHONPATH -u VIRTUAL_ENV ./{launcher} run "
                 f"{shlex.quote(rec['config'])} > {shlex.quote(str(log))} 2>&1; echo $? > {shlex.quote(str(log))}.exit")
        inner = calib.permit_command(rec, d, inner)
        rec.update(launch_attempted=time.time(), log=str(log), tmux=conf["job_name"][-60:], remote_route=remote_route)
        write_json(recp, rec, pool_index=it.pool_index)
        if on_launch_intent:
            on_launch_intent(rec)
        call = reserve_job(send=True)
        if call != rec.get("ledger_call"):
            rec["ledger_call"] = call
        write_json(recp, rec, pool_index=it.pool_index)
        try:
            r = subprocess.run([tmux_bin, "new-session", "-d", "-s", rec["tmux"], "bash", "-lc",
                                inner], capture_output=True, text=True, timeout=60)
            error = f"tmux rc={r.returncode}: {r.stderr[-300:]}" if r.returncode else None
        except subprocess.TimeoutExpired:
            error = "tmux new-session timed out"
        except OSError as exc:
            error = str(exc)
        if error:
            rec["launch_error"] = error
            if calib.remote_job(rec):
                reconcile_remote_agent(cfg, it, kind, rec, ledger)
                return rec
            started = launch_evidence(cfg, rec)
            if started is False:
                return _fail_launch(cfg, it, kind, rec, ledger)
            if started is None:
                write_json(recp, rec, pool_index=it.pool_index)
                return rec
        rec["state"] = "launched"
        write_json(recp, rec, pool_index=it.pool_index)
    return rec


def poll_agent(cfg: dict, it, kind: str, ledger) -> dict | None:
    """None while running; else the finished record with trial dir, cost, outcome (settled once)."""
    recp = it.p(kind, "run.json")
    rec = read_agent_run(cfg, it, kind)
    from . import calib
    if rec and rec.get("state") in ("intent", "reserved", "launched", "remote_unknown") and calib.remote_job(rec, ledger):
        if reconcile_remote_agent(cfg, it, kind, rec, ledger) != "awaiting_ingest":
            return rec
        calib.check_job_identity(Path(rec["job_dir"]), rec)
    if not rec or rec.get("state") != "launched":
        return rec
    if "confirm_launch_after" in rec:
        _confirm_launch(cfg, it, kind, rec, ledger)
        if "confirm_launch_after" in rec or rec["state"] == "launch_failed":
            return rec
    jd = Path(rec["job_dir"])
    res = read_json(jd / "result.json", {}) or {}
    exitf = Path(str(rec.get("log", "")) + ".exit")
    if not Path(str(rec.get("log", ""))).name.startswith(str(rec.get("job_name"))) and exitf.exists():
        # a pre-fix record on the shared <stage>/launch.log: that .exit may be an earlier job's; trust it only once
        # this job's tmux session is gone (alive or unknown -> keep waiting)
        from .calib import session_alive
        if session_alive(cfg["calib"], rec) is not False:
            return None
    if not res.get("finished_at"):
        if rec.get("launch_permit") and not jd.exists() and not Path(rec["log"]).exists() and not exitf.exists():
            from .calib import revoke_lost_session
            if revoke_lost_session(cfg["calib"], rec):
                return _fail_launch(cfg, it, kind, rec, ledger)
        if exitf.exists() and calib.remote_job(rec):
            action = reconcile_remote_agent(cfg, it, kind, rec, ledger)
            if action == "not_started":
                it.state["infra_backoff_until"] = time.time() + float(cfg["code"].get("infra_backoff_s") or 600)
            return rec
        if exitf.exists() and not (jd / "config.json").exists():
            verdict = failclass.classify(jd, rec)
            rec.update(state="finished", outcome="launcher_failed",
                       failure_class=verdict.kind, error_signature=verdict.signature,
                       error_signature_short=verdict.short,
                       error=Path(rec["log"]).read_text(errors="replace")[-400:] if Path(rec["log"]).exists() else "")
            if ledger is not None and rec.get("ledger_call"):
                ledger.settle(rec["ledger_call"], 0.0, status="error", kind="not_launched", note=rec["error"][:300])
            write_json(recp, rec, pool_index=it.pool_index)
            return rec
        if exitf.exists() and time.time() - exitf.stat().st_mtime > 300:
            verdict = failclass.classify(jd, rec)
            rec.update(state="finished", outcome="no_result", failure_class=verdict.kind,
                       error_signature=verdict.signature, error_signature_short=verdict.short)
            if verdict.kind == failclass.NO_MODEL_CALL:
                # provably no model call: settle 0 (not the reservation) and let the stage retry with a backoff
                usd, kind = 0.0, "not_started"
                rec.update(cost_usd=0.0, cost_kind="not_started")
            else:
                usd, kind = None, "reservation"
            if ledger is not None and rec.get("ledger_call"):
                ledger.settle(rec["ledger_call"], usd, status="error", kind=kind,
                              note=f"job ended without result.json ({failclass.note(verdict)})")
            write_json(recp, rec, pool_index=it.pool_index)
            return rec
        return None
    return collect_agent(cfg, recp, rec, ledger)


def collect_agent(cfg, recp, rec, ledger):
    from .calib import archive_run_marker, job_cost, trial_cost
    jd = Path(rec["job_dir"])
    trials = sorted(t for t in jd.iterdir() if t.is_dir() and (t / "result.json").exists())
    trial = trials[0] if trials else None
    if len(trials) > 1 and rec.get("ledger_stage") in ("S4c", "S5G") and rec.get("task"):
        # Several trials: use one that delivered the stage outputs before any that only recorded an error.
        kind, required = _required_outputs(cfg, rec)
        delivered = [t for t in trials if _trial_delivered(t, kind, required, rec.get("image_outputs", False))]
        trial = delivered[0] if delivered else trial
    prices = cfg["models"].get("prices") or {}
    usd, kind, usage = job_cost([trial_cost(t, rec.get("model"), prices) for t in trials])
    tr = read_json(trial / "result.json", {}) if trial else {}
    exc = ((tr or {}).get("exception_info") or {}).get("exception_type")
    reward = (((tr or {}).get("verifier_result") or {}).get("rewards") or {}).get("reward")
    verdict = failclass.classify(jd, rec)
    if verdict.kind == failclass.NO_MODEL_CALL and reward != 1:
        # Harbor finished but no trial has agent files, token usage or a reported cost: no model call, no charge
        usd, kind, usage = 0.0, "not_started", None
    if transient_agent_error(exc):
        rec["outcome"] = "agent_error"
    elif trial is not None and reward != 1 and rec.get("ledger_stage") in ("S4c", "S5G"):
        from .calib import _api_status
        api_code, api_msg = _api_status(trial)
        if api_code in (401, 402, 403, 429) or (isinstance(api_code, int) and 500 <= api_code < 600):
            rec.update(outcome="agent_error", api_status=api_code, api_msg=api_msg)
        elif not exc:
            # a session that ended on an empty / truncated turn without the deliverables: an agent error too (retried
            # within the stage's infra budget), not a paper that cannot be authored
            stop = stopped_early(trial)
            if stop:
                rec.update(outcome="agent_error", stopped_early=stop)
    rec.update(state="finished", finished_ts=time.time(), trial=str(trial) if trial else None, cost_usd=usd,
               cost_kind=kind, usage=usage, exception=exc,
               failure_class=verdict.kind, error_signature=verdict.signature,
               error_signature_short=verdict.short,
               reward=reward,
               minutes=_minutes(tr))
    if ledger is not None and rec.get("ledger_call"):
        ledger.settle(rec["ledger_call"], usd, status="ok" if not exc else "error",
                      kind=kind, usage=usage, note=f"{recp.parent.name} agent {rec['job_name']}")
    archive_run_marker(rec)
    write_json(recp, rec, pool_index=cfg["run"].get("pool_index", False))
    return rec


def _minutes(tr: dict) -> float | None:
    from datetime import datetime
    a = (tr or {}).get("agent_execution") or {}
    try:
        return round((datetime.fromisoformat(a["finished_at"].replace("Z", "+00:00")) -
                      datetime.fromisoformat(a["started_at"].replace("Z", "+00:00"))).total_seconds() / 60, 1)
    except (KeyError, ValueError, AttributeError):
        return None


def deliverable(rec: dict) -> Path | None:
    """The agent's /app/out as copied by the verifier (logs/verifier/out); None if any component below the trial
    directory is a link."""
    if not rec or not rec.get("trial"):
        return None
    t = Path(rec["trial"])
    p = t / "verifier" / "out"
    return p if p.is_dir() and _inside(t, p) else None


# ----------------------------------------------------------------------------------------------- inputs
def stage_inputs(cfg: dict, it, work: Path, with_contract: bool) -> dict:
    """/work for an agent job: paper.txt, candidate.json, code.json, the authors' repository (synced from the
    build host directory by the launcher: we write a pointer here and the job copies it at build time) and the
    harness contract."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy(it.p("fulltext.txt"), work / "paper.txt")
    write_json(work / "candidate.json", {k: v for k, v in (read_json(it.p("S1_candidate.json"), {}) or {}).items()
                                         if k in ("title", "doi", "arxiv", "year", "venue", "abstract")})
    s3c = read_json(it.p("S3c_code.json"), {}) or {}
    write_json(work / "code.json", {k: s3c.get(k) for k in ("source", "pin", "sha", "size_mb", "languages",
                                                             "dep_files", "license_file", "lfs_skipped")})
    # the authors' repository is NOT copied here (it never leaves the build host).  Launcher contract: when the
    # synced task has environment/work/.tbsgen-remote-repo (JSON {repo_dir, pin}), the launcher copies repo_dir
    # into environment/work/repo ON the build host after checking <repo_dir>/../PIN == pin, and refuses otherwise
    # (reference implementation: scripts/build-host-launch.sh).
    write_json(work / ".tbsgen-remote-repo", dict(repo_dir=str(s3c.get("remote_dir", "")) + "/repo",
                                                  pin=s3c.get("pin")))
    # a re-authoring job (S6B sent the task back) sees why the previous attempt failed
    fb = {n: read_json(it.p(n), None) for n in ("S6A_measure.json", "S6B_decisions.json", "S6_failure.json")}
    if it.state.get("harden_active") and not it.state.get("harden_built"):
        fb = {n: v for n, v in fb.items() if n == "S6_failure.json"}   # the old version's are in previous_version/
    if any(v is not None for v in fb.values()) and with_contract:
        write_json(work / "previous_attempt.json", {k: v for k, v in fb.items() if v is not None})
    if (it.p("S4c") / "HOWTO.md").exists():
        shutil.copy(it.p("S4c") / "HOWTO.md", work / "HOWTO.md")
        if (it.p("S4c") / "runnability.json").exists():
            shutil.copy(it.p("S4c") / "runnability.json", work / "runnability.json")
    if with_contract:
        _stage_difficulty(cfg, it, work)
    if with_contract:
        from .prompts import METRICS_API, author_contract
        from .taskimage import author_images
        images = author_images(cfg, it.state)
        spec, gen = author_contract(images)
        (work / "contract").mkdir()
        (work / "contract" / "S5_SPEC.txt").write_text(spec)
        (work / "contract" / "S6A_GEN.txt").write_text(gen)
        (work / "contract" / "METRICS_API.txt").write_text(METRICS_API)
        from .runner import metrics_template
        (work / "contract" / "_metrics_template.py").write_text(metrics_template(images))
        lint = images and _c(cfg).get("image_lint_contract", False)
        # the same spec check S5G applies to the result, runnable by the agent before it finishes
        from .prompts_code import author_version
        from .spec import spec_checker_script
        (work / "contract" / "check_spec.py").write_text(spec_checker_script(
            cfg["spec"]["allowed_forms"], author_version(cfg, images), images))
        # the lessons' mechanical rules (verifier safety, statement limits, exploit count); S7 runs the same code
        from .lessons import self_check_script
        (work / "contract" / "self_check.py").write_text(self_check_script())
        if lint:
            receipt = read_json(it.p("S4c/accepted_setup.json"), {}) or {}
            trial = (read_json(it.p("S4c/run.json"), {}) or {}).get("trial")
            setup = it.p("S4c/setup.sh")
            if trial and receipt.get("trial") == trial and setup.is_file():
                body = setup.read_bytes()
                if hashlib.sha256(body).hexdigest() == receipt.get("sha256"):
                    (work / "setup.sh").write_bytes(body)
            from .taskimage import dockerfile_lint_script
            (work / "contract" / "lint_image.py").write_text(dockerfile_lint_script())
    return dict(work=str(work))


def review_issues(item_dir: Path, max_items: int = 40) -> list[dict]:
    """What earlier S9R reviews of this item found (both severities), oldest first: the hardening author must keep
    every fix.  Only the reviewer's own titles / problem kinds / suggested fixes, never trace or verifier output."""
    out = []
    for p in sorted((Path(item_dir) / "review").glob("r*/verdict.json"),
                    key=lambda q: int(q.parent.name[1:]) if q.parent.name[1:].isdigit() else 0):
        v = read_json(p, None)
        if not isinstance(v, dict):
            continue
        for i in (v.get("_normalized") or {}).get("issues") or v.get("issues") or []:
            if not isinstance(i, dict) or not i.get("title"):
                continue
            out.append(dict(review=p.parent.name, verdict=(v.get("_normalized") or {}).get("verdict") or
                            v.get("verdict"), severity=i.get("severity"), problem=i.get("problem"),
                            title=str(i.get("title"))[:400], fix=str(i.get("fix") or "")[:600]))
    return out[-max_items:]


def _stage_difficulty(cfg: dict, it, work: Path) -> None:
    """S5G inputs of the difficulty targeting (difficulty.py): the weakness profile (/work/weakness_profile.md),
    and in a hardening round the previous version (/work/previous_version/: its task files, spec, difficulty
    design, thresholds, measurements, authoring report) plus the student's passing-run summary
    (/work/student_feedback.json).  Nothing from the verifier beyond per-metric aggregates is staged."""
    from . import difficulty
    prof = difficulty.load_profile(cfg)
    if prof:
        (work / "weakness_profile.md").write_text(prof["text"])
    if not it.state.get("harden_active"):
        return
    k = int(it.state.get("harden_round", 0))
    rd = it.p("harden", f"round-{k}")
    prev = rd / "prev"
    if not (prev / "DONE").exists():
        return
    dst = work / "previous_version"
    dst.mkdir()
    if (prev / "task").is_dir():
        safe_copytree(prev / "task", dst / "task", root=prev)
    for rel in ("_spec/spec.json", "_spec/difficulty_design.json", "thresholds.json", "S6A_measure.json",
                "S5G/report.md"):
        if (prev / rel).is_file():
            (dst / Path(rel).name).write_bytes((prev / rel).read_bytes())
    issues = review_issues(it.dir)
    if issues:
        write_json(dst / "review_issues.json", issues)
    for f in ("feedback.json",):
        if (rd / f).is_file():
            shutil.copy(rd / f, work / "student_feedback.json")
    earlier = []
    for j in range(1, k):
        fb = read_json(it.p("harden", f"round-{j}", "feedback.json"), None)
        if fb:
            earlier.append(dict(round=j, **{x: fb.get(x) for x in ("minutes", "metric_margins")}))
    if earlier:
        write_json(work / "earlier_rounds.json", earlier)


def sha_tree(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(d)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:16]


def env_ok(cfg: dict, agent: bool = False) -> str | None:
    """Why S3c (agent=False) / the agent stages (agent=True) cannot run with this config (None = fine).  A
    code-grounded run must execute every generator / reference / baseline on the build host (the reference may
    port the authors' code): sandbox.backend must be "ssh"."""
    c = _c(cfg)
    if not c.get("host") or not c.get("remote_root"):
        return "code.host / code.remote_root not set"
    if (cfg.get("sandbox") or {}).get("backend") != "ssh":
        return "sandbox.backend must be \"ssh\" (build host) for code-grounded runs"
    if agent and not (
        c.get("agent_harbor_root")
        or c.get("authoring_harbor_root")
        or c.get("runnability_harbor_root")
        or cfg["calib"].get("teacher_harbor_root")
        or cfg["calib"].get("neon_harbor_root")
        or cfg["calib"].get("harbor_root")
    ):
        return "code.agent_harbor_root not set"
    return None




def _inside(root: Path, p: Path) -> bool:
    """No component of p below root (nor root itself) is a symlink, and p resolves inside root."""
    root = Path(root)
    if root.is_symlink():
        return False
    cur = root
    for part in Path(p).relative_to(root).parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    try:
        return Path(p).resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def safe_copytree(src: Path, dst: Path, root: Path | None = None) -> list[str]:
    """Copy an agent deliverable tree, refusing symlinks (at any level, from the trusted `root` down) and special
    files.  Returns the refused relative paths; nothing outside the tree is ever read."""
    refused = []
    src = Path(src)
    if not _inside(Path(root or src), src) or not src.is_dir():
        return ["."]
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            refused.append(str(rel))
            continue
        if p.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
        else:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst / rel, follow_symlinks=False)
    return refused


def safe_read(p: Path, limit: int = 2_000_000, root: Path | None = None) -> str | None:
    """Read a deliverable file only if no path component from the trusted root down is a link."""
    p = Path(p)
    if not _inside(Path(root or p.parent), p) or not p.is_file() or p.stat().st_size > limit:
        return None
    return p.read_text(errors="replace")


LOG_TAIL_BYTES = 2_000_000


def safe_log_tail(p: Path, root: Path | None = None, limit: int = LOG_TAIL_BYTES) -> str | None:
    """A run log (S4c receipt log) as evidence: same link rule as safe_read, but a log larger than `limit` is not
    "missing" -- its last `limit` bytes are returned (with a one-line truncation note).  A long build/train log is
    normal for a real author run (2026-11-27: an 8 MB and a 2.05 MB log made finished runnable jobs look
    undelivered / invalid)."""
    p = Path(p)
    if not _inside(Path(root or p.parent), p) or not p.is_file():
        return None
    size = p.stat().st_size
    if size <= limit:
        return p.read_text(errors="replace")
    with p.open("rb") as f:
        f.seek(size - limit)
        tail = f.read(limit).decode(errors="replace")
    return f"[log truncated: first {size - limit} of {size} bytes omitted]\n" + tail
