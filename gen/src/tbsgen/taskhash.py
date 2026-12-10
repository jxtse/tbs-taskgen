"""Review launcher preflight. Run on the build host with the exact rewritten Harbor config."""
import hashlib
import json
import sys
from pathlib import Path

REVIEW_HASH_ENV = "TBSGEN_REVIEW_TASK_SHA"


def pkg_sha(pkg: Path, *, exclude=()) -> str:
    """Content hash of a packaged task (paths + bytes)."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(pkg).rglob("*") if p.is_file()):
        if f.relative_to(pkg).as_posix() in exclude:
            continue
        h.update(str(f.relative_to(pkg)).encode() + b"\0")
        with f.open("rb") as source:
            hashlib.file_digest(source, lambda: h)
        h.update(b"\0")
    return h.hexdigest()[:16]


def context_sha256(root: Path, *, official_build=False) -> str:
    """Hash relative paths, types, permissions and bytes of an unlinked build context.

    prep-official.sh sets directories to 755 and files to a+rX,go-w before building.
    """
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix().encode()
        if path.is_symlink():
            raise ValueError(f"linked input: {name!r}")
        mode = path.stat().st_mode & 0o7777
        if path.is_dir():
            mode = 0o755 if official_build else mode
            digest.update(name + f"\0D{mode:o}\0".encode())
        elif path.is_file():
            if official_build:
                mode = (mode | 0o444 | (0o111 if mode & 0o111 else 0)) & ~0o022
            digest.update(name + f"\0F{mode:o}\0".encode())
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        else:
            raise ValueError(f"non-regular input: {name!r}")
    return digest.hexdigest()


def verified_review_hash(config: Path) -> str:
    conf = json.loads(config.read_text())
    task, = conf["tasks"]
    agent, = conf["agents"]
    path = Path(task["path"])
    if not path.is_dir():
        raise ValueError(f"missing review task: {path}")
    actual = pkg_sha(path)
    if actual != agent.get("env", {}).get(REVIEW_HASH_ENV):
        raise ValueError(f"review task hash mismatch: {path}")
    return actual


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 taskhash.py WORKER_JOB_CONFIG")
    try:
        print(verified_review_hash(Path(sys.argv[1])))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        sys.exit(str(exc))
