"""S7 robustness probes (2026-12-03 grader audit of the training library).

Checks that the earlier S7 probes (coverage / hidden_garbage, probe_outputs.py) did not make:

  * const_each/<f>     -- one declared deliverable replaced by a constant (numeric values -> median of that column /
                          array, labels -> mode, JSON numbers -> their median); keys and every other file keep the
                          reference's values.  BLOCKING when <f> is declared and the transform changed a value.
  * const_each/<f>:<c> -- one column only.  Advisory (a diagnostic column may legitimately be unscored).
  * drop_one/<f>       -- one declared deliverable deleted, everything else kept.  BLOCKING: a grader that still
                          gives reward 1 never reads <f>.
  * const_dup/<f>      -- const_each plus the first row appended DUP_WEIGHT times (the st-batch1-018 exploit: a
                          grader that joins without checking key uniqueness lets the copies dominate a mean / a
                          centring).  BLOCKING only when the constant itself changed a value.
  * dup_rows/<f>       -- three garbage-valued copies of the first row prepended.  Advisory.

For PROG tasks the same transform is applied inside every hidden run by a wrapper solution_cli.py; the wrapper
reports `TBSGEN_PROBE {"robust": [set, changed]}` as its last stderr line so the runner can check that every hidden set really ran it.

Copied verbatim into the verifier sandbox (like probe_outputs.py); standard library + numpy (+ nibabel if present).
"""
import csv
import json
import math
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TABLE_EXT = (".csv", ".tsv")
ARRAY_EXT = (".npy", ".npz")
NIFTI_EXT = (".nii", ".nii.gz")
JSON_EXT = (".json",)
KEY_WORDS = {"id", "name", "key", "index", "idx", "study", "site", "library", "sample", "cell", "gene", "set", "seed",
             "chrom", "pair", "group", "unit", "node", "star", "target", "file", "filename", "path", "case",
             "instance", "query", "subject", "compound", "object", "obj"}
MAX_COLUMN_PROBES = 8
DUP_WEIGHT = 1000
MAX_TABLE_BYTES = 64 << 20          # plan() reads tables on the worker: larger ones are reported, not parsed
REF_NAME = "_tbsgen_robust_ref.py"  # names inside the wrapped output dir (collision-checked by the runner)
MOD_NAME = "_tbsgen_robust_probes.py"


def _is_key_name(name):
    n = name.strip().lower()
    return n in KEY_WORDS or n.endswith(("_id", "_key", "_name", "_idx"))


def _float(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v


def _same_num(a, b):
    fa, fb = _float(a), _float(b)
    if fa is None or fb is None:
        return a == b
    return fa == fb or (math.isnan(fa) and math.isnan(fb))


def _read_table(path):
    delim = "\t" if path.name.lower().endswith(".tsv") else ","
    with path.open(newline="", encoding="utf-8", errors="strict") as fh:
        rows = list(csv.reader(fh, delimiter=delim))
    return delim, rows


def _write_table(path, delim, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, delimiter=delim, lineterminator="\n").writerows(rows)


INDEX_WORDS = {"k", "i", "j", "pos", "position", "start", "end", "stop", "bin", "step", "rank", "row", "col",
               "frame", "slice", "level", "day", "t", "chunk", "block", "replicate", "rep", "fold"}


def _ints(cells):
    return bool(cells) and all(_float(c) is not None and float(c).is_integer() for c in cells)


def key_columns(header, body):
    """row-identity columns, which every probe leaves untouched: key-named columns, integer index / coordinate
    columns (k, position, start, ...), and -- when nothing else identifies the rows -- the first column if unique.
    A value column mistaken for a key only weakens a probe; a key mistaken for a value breaks the join and turns a
    probe into a trivial rejection, so integer coordinates err on the key side."""
    keys = []
    for j, n in enumerate(header):
        cells = [r[j] for r in body if j < len(r)]
        if _is_key_name(n) or (n.strip().lower() in INDEX_WORDS and _ints(cells)):
            keys.append(j)
    if not keys and header and body:
        first = [r[0] for r in body if r]
        if len(set(first)) == len(first) and (_ints(first) or all(_float(c) is None for c in first)):
            keys = [0]
    return keys


def value_columns(header, body, keys=None):
    """numeric non-key columns"""
    keys = key_columns(header, body) if keys is None else keys
    cols = []
    for j in range(len(header)):
        if j in keys:
            continue
        cells = [r[j] for r in body if j < len(r) and r[j] != ""]
        if cells and sum(_float(c) is not None for c in cells) >= 0.5 * len(cells):
            cols.append(j)
    return cols


def label_columns(header, body, keys, vc):
    """non-numeric non-key columns with repeated values (class labels / calls): mode under a const probe"""
    cols = []
    for j in range(len(header)):
        if j in keys or j in vc:
            continue
        cells = [r[j] for r in body if j < len(r)]
        if cells and 1 < len(set(cells)) < len(cells):
            cols.append(j)
    return cols


def deliverables(root, skip=()):
    """relative paths of the output files (solution_cli.py and probe helpers excluded)"""
    out = []
    for p in sorted(Path(root).rglob("*")):
        if p.is_symlink() or not p.is_file() or p.name in ("solution_cli.py", REF_NAME, MOD_NAME) or p.name in skip:
            continue
        out.append(p.relative_to(root).as_posix())
    return out


def plan(root, declared=None):
    """-> (probes, coverage).  probes = [(probe_id, spec)], spec["blocking"] as in the module doc.  coverage =
    {declared file: "probed" | reason it is not}.  declared: output paths named by the spec / statement (empty =
    unknown -> nothing blocks)."""
    files = deliverables(root)
    declared = set(declared or ())
    probes, coverage = [], {}
    for rel in files:
        low = rel.lower()
        is_decl = rel in declared
        path = Path(root) / rel
        if low.endswith(TABLE_EXT):
            if path.stat().st_size > MAX_TABLE_BYTES:
                coverage[rel] = "table too large to plan"
                continue
            try:
                _, rows = _read_table(path)
            except (OSError, csv.Error, UnicodeDecodeError) as e:
                coverage[rel] = f"unreadable table: {type(e).__name__}"
                continue
            if len(rows) < 2:
                coverage[rel] = "empty table"
                continue
            header, body = rows[0], rows[1:]
            keys = key_columns(header, body)
            vc = value_columns(header, body, keys)
            lc = label_columns(header, body, keys, vc)
            if not (vc or lc):
                coverage[rel] = "no value column"
                continue
            probes.append((f"const_each/{rel}", {"kind": "const", "file": rel, "blocking": is_decl}))
            if len(vc) + len(lc) > 1:
                for j in (vc + lc)[:MAX_COLUMN_PROBES]:
                    probes.append((f"const_each/{rel}:{header[j]}",
                                   {"kind": "const", "file": rel, "column": header[j], "blocking": False}))
            kv = [tuple(r[j] for j in keys if j < len(r)) for r in body]
            if vc and keys and len(set(kv)) == len(kv):
                probes.append((f"dup_rows/{rel}", {"kind": "dup_rows", "file": rel, "blocking": False}))
                probes.append((f"const_dup/{rel}", {"kind": "const_dup", "file": rel, "blocking": is_decl}))
            coverage[rel] = "probed"
        elif low.endswith(ARRAY_EXT) or low.endswith(NIFTI_EXT) or low.endswith(JSON_EXT):
            probes.append((f"const_each/{rel}", {"kind": "const", "file": rel, "blocking": is_decl}))
            coverage[rel] = "probed"
        else:
            coverage[rel] = "format not transformed (drop_one only)"
    scored = [rel for rel in files if rel in declared]
    if len(scored) >= 2:
        for rel in scored:
            probes.append((f"drop_one/{rel}", {"kind": "drop_one", "file": rel, "blocking": True}))
    for rel in declared - set(files):
        coverage.setdefault(rel, "not in the reference output")
    return probes, {k: v for k, v in coverage.items() if k in declared}


def _median(vals):
    vals = sorted(vals)
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def _const_array(a):
    import numpy as np
    if a.dtype.names or not np.issubdtype(a.dtype, np.number) or np.issubdtype(a.dtype, np.bool_):
        return a, False
    # boolean-mask assignment on a copy, not reshape(-1): nibabel arrays are Fortran-ordered and reshape copies
    b = np.array(a, dtype=np.float64, copy=True)
    nz = np.isfinite(b) & (b != 0)                  # zeros are usually background outside a mask: kept
    if not nz.any():
        return a, False
    b[nz] = np.median(b[nz])
    out = b.astype(a.dtype) if np.issubdtype(a.dtype, np.floating) else np.rint(b).astype(a.dtype)
    return out, not np.array_equal(out, a, equal_nan=np.issubdtype(a.dtype, np.floating))


def _json_numbers(o, acc):
    if isinstance(o, bool):
        return
    if isinstance(o, (int, float)):
        if isinstance(o, int) or math.isfinite(o):
            acc.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            _json_numbers(v, acc)
    elif isinstance(o, list):
        for v in o:
            _json_numbers(v, acc)


def _json_const(o, c):
    if isinstance(o, bool):
        return o
    if isinstance(o, int):
        return int(round(c))
    if isinstance(o, float):
        return float(c) if math.isfinite(o) else o
    if isinstance(o, dict):
        return {k: _json_const(v, c) for k, v in o.items()}
    if isinstance(o, list):
        return [_json_const(v, c) for v in o]
    return o


def _const_table(path, column=None):
    delim, rows = _read_table(path)
    if len(rows) < 2:
        return False
    header, body = rows[0], [list(r) for r in rows[1:]]
    keys = key_columns(header, body)
    vc = value_columns(header, body, keys)
    lc = label_columns(header, body, keys, vc)
    if column is not None:
        vc = [j for j in vc if header[j] == column]
        lc = [j for j in lc if header[j] == column]
    changed = False
    for j in lc:
        cells = [r[j] for r in body if j < len(r)]
        mode = max(sorted(set(cells)), key=cells.count)
        for r in body:
            if j < len(r) and r[j] != mode:
                r[j] = mode
                changed = True
    for j in vc:
        vals = [v for v in (_float(r[j]) for r in body if j < len(r)) if v is not None and math.isfinite(v)]
        if not vals:
            continue
        med = _median(vals)
        cell = str(int(round(med))) if all(float(v).is_integer() for v in vals) else repr(float(med))
        for r in body:
            if j < len(r) and _float(r[j]) is not None and not _same_num(r[j], cell):
                r[j] = cell
                changed = True
    if changed:
        _write_table(path, delim, [header] + body)
    return changed


def apply(root, spec):
    """transform root in place; True only when a value / file actually changed"""
    root = Path(root)
    kind = spec["kind"]
    path = root / spec["file"]
    if not path.is_file() or path.is_symlink():
        return False
    if kind == "drop_one":
        path.unlink()
        return True
    low = spec["file"].lower()
    if low.endswith(TABLE_EXT):
        if kind == "const":
            return _const_table(path, spec.get("column"))
        if kind == "const_dup":
            if not _const_table(path):
                return False                       # duplicates alone are the advisory dup_rows probe
            delim, rows = _read_table(path)
            _write_table(path, delim, rows + [rows[1]] * DUP_WEIGHT)
            return True
        if kind == "dup_rows":
            delim, rows = _read_table(path)
            header, body = rows[0], rows[1:]
            vc = value_columns(header, body)
            r0 = list(body[0])
            for j in vc:
                if j < len(r0):
                    r0[j] = "1000000.0"
            _write_table(path, delim, [header] + [r0] * 3 + body)
            return True
        return False
    if kind != "const":
        return False
    if low.endswith(JSON_EXT):
        data = json.loads(path.read_text(encoding="utf-8"))
        nums = []
        _json_numbers(data, nums)
        if not nums:
            return False
        new = _json_const(data, _median(nums))
        if json.dumps(new, sort_keys=True) == json.dumps(data, sort_keys=True):
            return False
        path.write_text(json.dumps(new), encoding="utf-8")
        return True
    import numpy as np
    if low.endswith(".npy"):
        a = np.load(path, allow_pickle=False)
        b, changed = _const_array(a)
        if changed:
            with path.open("wb") as fh:        # np.save(path) appends .npy to any other suffix (e.g. .NPY)
                np.save(fh, b)
        return changed
    if low.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        changed = False
        for k, a in data.items():
            if len(data) > 1 and a.ndim == 1 and _is_key_name(k):
                continue
            data[k], c = _const_array(a)
            changed |= c
        if changed:
            with path.open("wb") as fh:
                np.savez(fh, **data)
        return changed
    if low.endswith(NIFTI_EXT):
        try:
            import nibabel as nib
        except ImportError:
            return False
        im = nib.load(str(path))
        a = np.asarray(im.dataobj)
        b, changed = _const_array(a)
        if changed:
            nib.save(nib.Nifti1Image(b, im.affine, im.header), str(path))
        return changed
    return False


def hidden_main(spec_json, *, use_cache=False):
    """wrapper solution_cli.py body (runs as the sandbox `nobody` account inside the verifier): run the reference
    CLI into a temp dir, transform, copy to the output dir, report [set name, changed]."""
    account = pwd.getpwnam("nobody")
    if os.geteuid() == 0 or (os.geteuid(), os.getegid()) != (account.pw_uid, account.pw_gid):
        raise PermissionError("robust probe reference requires the sandbox nobody account")
    spec = json.loads(spec_json)
    input_dir, dest = sys.argv[1:3]
    with tempfile.TemporaryDirectory() as tmp:
        cached = Path("/probe_hidden_cache") / Path(input_dir).name
        if use_cache and cached.is_dir():
            shutil.copytree(cached, tmp, dirs_exist_ok=True)
        else:
            subprocess.run([sys.executable, str(Path(__file__).with_name(REF_NAME)), input_dir, tmp], check=True)
        changed = apply(tmp, spec)
        shutil.copytree(tmp, dest, dirs_exist_ok=True)
    # last stderr line, `TBSGEN_PROBE ` prefix: _metrics keeps exactly that line when TBSGEN_PROBE_REPORT=1
    print("\nTBSGEN_PROBE " + json.dumps({"robust": [Path(input_dir).name, bool(changed)]}), file=sys.stderr)


if __name__ == "__main__":
    # standalone (task image): robust_probes.py apply DIR SPEC_JSON  -> prints true / false
    if sys.argv[1] == "apply":
        print(json.dumps(apply(sys.argv[2], json.loads(sys.argv[3]))))
