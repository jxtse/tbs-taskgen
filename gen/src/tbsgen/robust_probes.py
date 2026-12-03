"""S7 robustness probes (2026-12-03 grader audit of the training library).

Three checks that the earlier S7 probes (coverage / hidden_garbage, probe_outputs.py) did not make:

  * const_each   -- each declared deliverable alone (and each numeric column of a table alone) replaced by its own
                    median; every other output keeps the reference's values.  A metric that cannot tell the
                    reference from a constant answer does not measure that deliverable.  Rows / keys are untouched.
  * dup_rows     -- three garbage-valued copies of the first row are PREPENDED to every keyed table (advisory: a
                    grader that keeps the first occurrence of a key scores the garbage copy).
  * const_dup    -- the table's values set to their median AND the first row appended 1000 times.  A grader that
                    joins without checking key uniqueness lets the copies dominate a mean or a centring (the
                    st-batch1-018 exploit: zero scales + duplicates passed the centred-RMSE check).
  * drop_files   -- every deliverable file except one deleted, one at a time (only for packages with >= 2 output
                    files).  A grader that never opens a deliverable does not score it.

Each probe runs the packaged verifier on a transformed copy of the reference's PUBLIC output; for PROG tasks the
same transform is applied inside the verifier's hidden runs through a wrapper solution_cli.py (as probe_outputs.py
does), so a grader that checks the public table but not the hidden ones is caught too.

The module is copied verbatim into the verifier sandbox (like probe_outputs.py); keep it standard-library + numpy.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TABLE_EXT = (".csv", ".tsv")
ARRAY_EXT = (".npy", ".npz")
NIFTI_EXT = (".nii", ".nii.gz")
KEY_WORDS = {"id", "name", "key", "index", "idx", "label", "study", "site", "library", "sample", "cell", "gene",
             "set", "seed", "chrom", "pair", "group", "unit", "k", "t", "time", "day", "step", "node", "star",
             "target", "file", "filename", "path"}
MAX_COLUMN_PROBES = 8
DUP_WEIGHT = 1000


def _is_key_name(name):
    n = name.strip().lower()
    return n in KEY_WORDS or n.endswith("_id") or n.endswith("_key") or n.endswith("_name")


def _float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _read_table(path):
    delim = "\t" if path.name.lower().endswith(".tsv") else ","
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh, delimiter=delim))
    return delim, rows


def _write_table(path, delim, rows):
    with path.open("w", newline="") as fh:
        csv.writer(fh, delimiter=delim, lineterminator="\n").writerows(rows)


def value_columns(header, body):
    """numeric, non-key columns of a table (index list)"""
    cols = []
    for j, name in enumerate(header):
        cells = [r[j] for r in body if j < len(r)]
        vals = [_float(c) for c in cells]
        if not cells or sum(v is None for v in vals) > 0.5 * len(vals) or _is_key_name(name):
            continue
        fin = [v for v in vals if v is not None]
        if len(fin) > 3 and all(float(v).is_integer() for v in fin) and len(set(fin)) == len(fin):
            continue                       # unique integers: a row id
        cols.append(j)
    return cols


def label_columns(header, body, vc):
    """non-numeric, non-key, repeated-value columns (class labels / calls): set to their mode by a const probe"""
    cols = []
    for j, name in enumerate(header):
        if j in vc or _is_key_name(name):
            continue
        cells = [r[j] for r in body if j < len(r)]
        if not cells or sum(_float(c) is not None for c in cells) > 0.5 * len(cells):
            continue
        if len(set(cells)) < len(cells) and len(set(cells)) > 1:
            cols.append(j)
    return cols


def deliverables(root):
    """relative paths of the output files a probe can transform (solution_cli.py and helper files excluded)"""
    out = []
    for p in sorted(Path(root).rglob("*")):
        if p.is_symlink() or not p.is_file() or p.name in ("solution_cli.py", "_probe_reference.py"):
            continue
        out.append(p.relative_to(root).as_posix())
    return out


def plan(root, declared=None):
    """the probe list for one reference output directory: [(probe_id, spec)].  spec["blocking"]: whole-deliverable
    probes on a declared deliverable (const_each/<file>, drop_files/<file>).  Column-level and duplicate-row probes
    are advisory (an unscored diagnostic column or file legitimately ignores them); they go to the S9R reviewer.
    declared: set of output paths named by the spec / statement (None or empty = unknown -> nothing blocks)."""
    files = deliverables(root)
    declared = set(declared or ())
    probes = []
    for rel in files:
        low = rel.lower()
        if low.endswith(TABLE_EXT):
            try:
                _, rows = _read_table(Path(root) / rel)
            except (OSError, csv.Error, UnicodeDecodeError):
                continue
            if len(rows) < 2:
                continue
            header, body = rows[0], rows[1:]
            vc = value_columns(header, body)
            lc = label_columns(header, body, vc)
            if vc or lc:
                probes.append((f"const_each/{rel}", {"kind": "const", "file": rel, "blocking": rel in declared}))
            if len(vc) + len(lc) > 1:
                for j in (vc + lc)[:MAX_COLUMN_PROBES]:
                    probes.append((f"const_each/{rel}:{header[j]}", {"kind": "const", "file": rel, "column": header[j],
                                                                      "blocking": False}))
            keyc = [j for j in range(len(header)) if j not in vc and j not in lc]
            keys = [tuple(r[j] for j in keyc if j < len(r)) for r in body]
            if vc and keyc and len(set(keys)) == len(keys):
                probes.append((f"dup_rows/{rel}", {"kind": "dup_rows", "file": rel, "blocking": False}))
                # constant answer + one row repeated DUP_WEIGHT times: a grader that joins without checking key
                # uniqueness lets the copies dominate a mean / centring (st-batch1-018 exploit). Only meaningful
                # when the constant alone is rejected, so it is reported next to const_each/<file>.
                probes.append((f"const_dup/{rel}", {"kind": "const_dup", "file": rel, "blocking": rel in declared}))
        elif low.endswith(ARRAY_EXT) or low.endswith(NIFTI_EXT):
            probes.append((f"const_each/{rel}", {"kind": "const", "file": rel, "blocking": rel in declared}))
    scored = [rel for rel in files if rel in declared]
    if len(scored) >= 2:
        for rel in scored:
            # every OTHER declared deliverable deleted: blocking when the deleted set is all declared
            probes.append((f"drop_files/{rel}", {"kind": "drop_others", "keep": rel, "blocking": True}))
    return probes


def _const_array(a):
    import numpy as np
    if not np.issubdtype(a.dtype, np.number) or a.dtype.names:
        return a, False
    # boolean-mask assignment, not reshape(-1): nibabel arrays are Fortran-ordered and reshape would copy
    b = np.array(a, dtype=np.float64, copy=True)
    nz = np.isfinite(b) & (b != 0)                  # zeros are usually background outside a mask: kept
    if not nz.any():
        return a, False
    b[nz] = np.median(b[nz])
    out = b.astype(a.dtype) if np.issubdtype(a.dtype, np.floating) else np.rint(b).astype(a.dtype)
    return out, not np.array_equal(out, a)


def apply(root, spec):
    """transform root in place; returns True when something changed"""
    root = Path(root)
    kind = spec["kind"]
    if kind == "drop_others":
        changed = False
        for rel in deliverables(root):
            if rel != spec["keep"]:
                (root / rel).unlink()
                changed = True
        return changed
    path = root / spec["file"]
    if not path.is_file() or path.is_symlink():
        return False
    low = spec["file"].lower()
    if low.endswith(TABLE_EXT):
        delim, rows = _read_table(path)
        if len(rows) < 2:
            return False
        header, body = rows[0], [list(r) for r in rows[1:]]
        vc = value_columns(header, body)
        if kind == "const_dup":
            changed = apply(root, {"kind": "const", "file": spec["file"]})
            delim, rows = _read_table(path)
            header, body = rows[0], [list(r) for r in rows[1:]]
            _write_table(path, delim, [header] + body + [body[0]] * DUP_WEIGHT)
            return True
        if kind == "dup_rows":
            r0 = list(body[0])
            for j in vc:
                if j < len(r0):
                    r0[j] = "1000000.0"
            _write_table(path, delim, [header] + [r0] * 3 + body)
            return True
        lc = label_columns(header, body, vc)
        if spec.get("column") is not None:
            vc = [j for j in vc if header[j] == spec["column"]]
            lc = [j for j in lc if header[j] == spec["column"]]
        changed = False
        for j in lc:
            cells = [r[j] for r in body if j < len(r)]
            mode = max(sorted(set(cells)), key=cells.count)
            for r in body:
                if j < len(r) and r[j] != mode:
                    r[j] = mode
                    changed = True
        for j in vc:
            vals = sorted(v for v in (_float(r[j]) for r in body if j < len(r)) if v is not None and v == v)
            if not vals:
                continue
            med = vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2])
            ints = all(float(v).is_integer() for v in vals)
            cell = str(int(round(med))) if ints else repr(float(med))
            for r in body:
                if j < len(r) and r[j] != cell:
                    r[j] = cell
                    changed = True
        if changed:
            _write_table(path, delim, [header] + body)
        return changed
    import numpy as np
    if low.endswith(".npy"):
        a = np.load(path, allow_pickle=False)
        b, changed = _const_array(a)
        if changed:
            np.save(path, b)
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


def hidden_main(spec_json):
    """wrapper solution_cli.py body: run the reference CLI into a temp dir, transform, copy to the output dir"""
    spec = json.loads(spec_json)
    input_dir, dest = sys.argv[1:3]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(Path(__file__).with_name("_probe_reference.py")), input_dir, tmp],
                       check=True)
        changed = apply(tmp, spec)
        shutil.copytree(tmp, dest, dirs_exist_ok=True)
    print("\nTBSGEN_ROBUST " + json.dumps([Path(input_dir).name, bool(changed)]), file=sys.stderr)


if __name__ == "__main__":
    # standalone: robust_probes.py plan DIR | robust_probes.py apply DIR SPEC_JSON
    if sys.argv[1] == "plan":
        print(json.dumps(plan(sys.argv[2])))
    elif sys.argv[1] == "apply":
        print(json.dumps(apply(sys.argv[2], json.loads(sys.argv[3]))))
