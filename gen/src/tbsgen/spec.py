"""S5 spec validation (rules) and S6B thresholds-from-measurement (no model).

Spec rules:
  * form in cfg.spec.allowed_forms; INTERACT/DESIGN/CODE/MULTI/PROOF rejected in MVP
  * depgraph: unique ids; edges reference nodes; >=1 deliverable; mid_drop = exactly 1 key derive/compute node;
    naive_drop >= 2 nodes and contains mid_drop; >=1 hidden_truth node; PROG needs a shift node + hidden metrics
  * 3..8 metrics with direction <= / >=
Thresholds (S6B): for each metric, from per-seed values of ref and mid:
  * worst ref value over seeds = r, best mid value over seeds = m.
  * separating metric (mid worse than ref on every seed by > min_ref_margin relative):
      threshold = geometric (or linear if signs differ / zero) interpolation at cfg.thresholds.frac between r and m
  * other metrics: threshold = r loosened by loose_margin (reference must pass with margin; mid passes too)
  * the mid baseline must fail between min_mid_fail and max_mid_fail metrics; otherwise "not_separable"
    -> back to S5 once with a different mid_drop node.
"""
from __future__ import annotations

import math
import re

FORMS_ALL = {"ANS", "PROG", "DOMF", "CODE", "MULTI", "DESIGN", "INTERACT", "TRAJ", "PROOF"}


# The two prompt families have independent version sequences.
def _prompt_at_least(version, standard, code) -> bool:
    match = re.match(r"^(cg-)?v(\d+)(?:\.(\d+))?(?:-|$)", str(version))
    if not match:
        return False
    minimum = code if match[1] else standard
    return minimum is not None and (int(match[2]), int(match[3] or 0)) >= minimum


def _requires_assumptions(version) -> bool:
    return _prompt_at_least(version, (2, 8), (4, 0))


def requires_hidden_provenance(version) -> bool:
    return _prompt_at_least(version, (2, 10), (6, 0))


def image_prompt(version) -> bool:
    return _prompt_at_least(version, None, (7, 0))


PIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?==[0-9][A-Za-z0-9.!+_-]*")


def valid_pins(pins) -> bool:
    return isinstance(pins, list) and len(pins) <= 8 and all(isinstance(p, str) and PIN.fullmatch(p) for p in pins)


# "numpy==2.1.3", "scipy>=1.13", "foo[extra]~=1.0; python_version>'3'" -> the leading distribution name.
_PKG_SPEC = re.compile(r"\s*([A-Za-z_][\w.-]*)\s*(?:\[[^\]]*\])?\s*(?:(?:===|==|~=|!=|<=|>=|<|>)[^;]*)?(?:;.*)?")
# pip distribution names whose import name differs (only the ones S5G agents actually wrote, plus close kin)
_DIST_IMPORT = {"scikit-learn": "sklearn", "scikit-image": "skimage", "opencv-python": "cv2",
                "opencv-python-headless": "cv2", "opencv-contrib-python": "cv2",
                "opencv-contrib-python-headless": "cv2", "python-dateutil": "dateutil", "pyyaml": "yaml",
                "biom-format": "biom", "absl-py": "absl", "pyerfa": "erfa", "astropy-iers-data": "astropy_iers_data",
                "beautifulsoup4": "bs4", "pillow": "PIL", "msgpack-python": "msgpack", "biopython": "Bio",
                "pytorch": "torch", "netcdf4": "netCDF4", "python-igraph": "igraph", "igraph": "igraph",
                "typing-extensions": "typing_extensions", "ml-dtypes": "ml_dtypes"}


def normalize_image_packages(spec) -> list[dict]:
    """image.packages lists Python import names to smoke-test in the task image; S5G agents often write pip pins
    instead (tbs-prod 2026-11-26..12-01: 71 spec_invalid drops on this rule alone).  Keep the name, drop the version,
    map a known distribution name to its import name; an unknown hyphenated distribution name (no import name to
    probe) is left out of the smoke test, since the Dockerfile still installs it.  Returns the changes
    ({"from", "to"}; "to" None = left out); the spec is edited in place."""
    image = spec.get("image") if isinstance(spec, dict) else None
    if not isinstance(image, dict) or not isinstance(image.get("packages"), list):
        return []
    out, changed = [], []
    for p in image["packages"]:
        m = _PKG_SPEC.fullmatch(p) if isinstance(p, str) else None
        name = m.group(1) if m else p
        drop = False
        if isinstance(name, str):
            name = _DIST_IMPORT.get(name.lower(), name)
            if "-" in name:
                name, drop = None, True
        if name != p:
            changed.append({"from": p, "to": name})
        if not drop and name not in out:
            out.append(name)
    if changed or len(out) != len(image["packages"]):
        image["packages"] = out
    return changed


def prepare_authored_spec(spec, prompt_version, images: bool, authored: bool) -> list[dict]:
    """What S5G does to an agent's spec.json before validate_spec; the agent-side checker
    (spec_checker_script) runs the same function, so the two cannot drift.  Returns normalize_image_packages'
    changes."""
    fixed = normalize_image_packages(spec)
    if isinstance(spec, dict):
        spec.pop("image_kind", None)
        if images:
            if isinstance(spec.get("image"), dict):
                spec["image"].pop("base_resolved_from", None)
            spec["image_kind"] = "task" if authored else "legacy"
        spec["prompt_version"] = prompt_version
    return fixed


_CHECKER_MAIN = '''

# ---- agent-side entry point (generated by tbsgen.spec.spec_checker_script) ----
if __name__ == "__main__":
    import json as _json, os as _os, sys as _sys
    _path = _sys.argv[1] if len(_sys.argv) > 1 else "/app/out/_spec/spec.json"
    _root = _os.path.dirname(_os.path.dirname(_os.path.abspath(_path)))
    try:
        with open(_path) as _f:
            _spec = _json.load(_f)
    except Exception as _e:  # noqa: BLE001
        print(f"FAIL: {_path} is not readable JSON: {_e}")
        _sys.exit(1)
    _authored = _os.path.isfile(_os.path.join(_root, "task", "environment", "Dockerfile"))
    _fixed = prepare_authored_spec(_spec, PROMPT_VERSION, IMAGES, _authored)
    for _c in _fixed:
        _to = "left out of the import smoke test" if _c["to"] is None else f"read as {_c['to']!r}"
        print(f"note: image.packages {_c['from']!r} will be {_to} (write import names only)")
    _errs = validate_spec(_spec, {"spec": {"allowed_forms": ALLOWED_FORMS}})
    if _errs:
        print(f"FAIL: {len(_errs)} spec error(s); the pipeline drops the whole job on any of them:")
        for _e in _errs:
            print(f"- {_e}")
        _sys.exit(1)
    print("OK: spec.json passes the pipeline's spec check")
'''


def spec_checker_script(allowed_forms, prompt_version: str, images: bool) -> str:
    """A self-contained python3 script for the S5G container: this module's own source (the real validate_spec)
    with the task-image helpers inlined, plus a main that applies prepare_authored_spec exactly as S5G does."""
    import inspect
    from pathlib import Path
    from . import taskimage
    src = Path(__file__).read_text()
    lazy = "        from .taskimage import IMPORT, valid_base\n"
    if src.count(lazy) != 1:
        raise RuntimeError("spec.py: the task-image import moved; update spec_checker_script")
    src = src.replace(lazy, "")
    inline = ("\n\n# ---- inlined from tbsgen.taskimage ----\n"
              f"DIGEST = {taskimage.DIGEST!r}\n"
              f"BASE_REF = re.compile({taskimage.BASE_REF.pattern!r}, re.ASCII)\n"
              f"IMPORT = re.compile({taskimage.IMPORT.pattern!r})\n\n\n"
              + inspect.getsource(taskimage.valid_base)
              + f"\n\nPROMPT_VERSION = {prompt_version!r}\nIMAGES = {bool(images)!r}\n"
              f"ALLOWED_FORMS = {list(allowed_forms)!r}\n")
    return src + inline + _CHECKER_MAIN


def assumption_quote(where: str, require_long_quote: bool = True) -> str:
    """The statement quote after whitespace normalization, or empty if too short."""
    quote = " ".join(where.split())
    return quote if not require_long_quote or len(quote) >= 12 else ""


def validate_spec(spec, cfg: dict, prompt_version=None) -> list[str]:
    if not isinstance(spec, dict):
        return ["spec is not a JSON object"]
    errs = []
    for key in ("shared_inputs", "data_formats"):
        if key in spec and (not isinstance(spec[key], list) or
                            not all(isinstance(x, str) and x.strip() for x in spec[key])):
            errs.append(f"{key} must be a list of nonempty names")
    if not valid_pins(spec.get("extra_pip", [])):
        errs.append("extra_pip must contain at most 8 name==version pins")
    new_rules = any(_requires_assumptions(v) for v in (prompt_version, spec.get("prompt_version")))
    if "generator_assumptions" in spec or new_rules:
        entries = spec.get("generator_assumptions")
        if not isinstance(entries, list):
            errs.append("generator_assumptions must be a list")
        else:
            for a in entries:
                if not isinstance(a, dict) or not all(isinstance(a.get(k), str) and a[k].strip()
                                                      for k in ("assumption", "where")) or not isinstance(a.get("stated"), bool):
                    errs.append("invalid generator_assumptions entry")
                elif new_rules and a["stated"] and not assumption_quote(a["where"]):
                    errs.append("stated generator_assumptions.where needs at least 12 characters after normalization")
                elif not a["stated"] and not re.match(r"^recovered from data:\s*\S", a["where"]):
                    errs.append("unstated assumption needs recovered from data: <how>")
    image_version = any(image_prompt(v) for v in (prompt_version, spec.get("prompt_version")))
    if image_version:
        formats = spec.get("data_formats")
        if not isinstance(formats, list) or not formats or not all(
                isinstance(ext, str) and re.fullmatch(r"\.?[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", ext)
                for ext in formats):
            errs.append("data_formats must list public file extensions, e.g. bam or nii.gz")
    if (image_version and (spec.get("image_kind") != "legacy" or "image" in spec)
            or spec.get("image_kind") in ("task", "authored")):
        from .taskimage import IMPORT, valid_base
        image = spec.get("image")
        if not isinstance(image, dict):
            errs.append("image must be an object")
        elif not (valid_base(image.get("base")) and isinstance(image.get("packages"), list)
                  and all(isinstance(p, str) and IMPORT.fullmatch(p) for p in image["packages"])
                  and isinstance(image.get("notes"), str)):
            errs.append("image requires a specific base tag or digest, a list of Python import names, and text notes")
    form = spec.get("form")
    if form not in cfg["spec"]["allowed_forms"]:
        errs.append(f"form {form!r} not allowed in this phase")
    # Agent-written specs can be malformed (prod-code 2026-11-12: depgraph.nodes a list of strings, mid_drop a string):
    # report them as spec errors (-> spec_invalid drop) instead of crashing the stage.  Raw values are checked
    # (an empty value of the wrong type is still wrong).
    g = spec.get("depgraph")
    if g is not None and not isinstance(g, dict):
        return errs + ["depgraph must be an object"]
    g = g or {}
    nodes = g.get("nodes")
    if nodes is not None and (not isinstance(nodes, list) or not all(isinstance(n, dict) for n in nodes)):
        return errs + ["depgraph.nodes must be a list of objects"]
    nodes = nodes or []
    bad = []
    e_ = g.get("edges")
    if e_ is not None and (not isinstance(e_, list) or
                           not all(isinstance(e, list) and all(isinstance(x, str) for x in e) for e in e_)):
        bad.append("depgraph.edges must be a list of [from, to] lists")
    for k in ("mid_drop", "naive_drop"):
        v = g.get(k)
        if v is not None and (not isinstance(v, list) or not all(isinstance(x, str) for x in v)):
            bad.append(f"depgraph.{k} must be a list of node ids")
    m_ = spec.get("metrics")
    if m_ is not None and (not isinstance(m_, list) or not all(isinstance(m, dict) for m in m_)):
        bad.append("metrics must be a list of objects")
    if bad:
        return errs + bad
    ids = [n.get("id") for n in nodes]
    if not all(isinstance(x, str) for x in ids):
        return errs + ["depgraph node ids must be strings"]
    if len(set(ids)) != len(ids) or not ids:
        errs.append("depgraph node ids missing or duplicated")
    by = {n.get("id"): n for n in nodes}
    for e in g.get("edges") or []:
        if len(e) != 2 or e[0] not in by or e[1] not in by:
            errs.append(f"bad edge {e}")
    if not any(n.get("kind") == "deliverable" for n in nodes):
        errs.append("no deliverable node")
    if not any(n.get("provision") == "hidden_truth" for n in nodes):
        errs.append("no hidden_truth node")
    md = g.get("mid_drop") or []
    if len(md) != 1 or md[0] not in by or not (by[md[0]].get("kind") == "compute"
                                                  or by[md[0]].get("provision") == "derive"):
        errs.append("mid_drop must be exactly one derive/compute node")
    nd = g.get("naive_drop") or []
    if len(nd) < 2 or (md and md[0] not in nd) or any(x not in by for x in nd):
        errs.append("naive_drop must hold >=2 nodes including mid_drop")
    mets = spec.get("metrics") or []
    if not 3 <= len(mets) <= 8:
        errs.append("need 3..8 metrics")
    for m in mets:
        if m.get("public_only") is True and not (isinstance(m.get("public_only_reason"), str) and
                                                  m["public_only_reason"].strip()):
            errs.append("public_only needs a nonempty public_only_reason")
        if m.get("direction") not in ("<=", ">=") or not m.get("name"):
            errs.append(f"bad metric {m}")
    if form == "PROG":
        if not any(n.get("kind") == "shift" for n in nodes):
            errs.append("PROG needs a shift node")
        if not any(m.get("on") == "hidden" for m in mets):
            errs.append("PROG needs hidden metrics")
    if "resource_metric_gating" in spec and not isinstance(spec.get("resource_metric_gating"), bool):
        errs.append("resource_metric_gating must be a boolean")
    return errs


def metric_family(name: str) -> str:
    """public_rmse / hidden_rmse / rmse_public / rmse_hidden -> rmse"""
    n = re.sub(r"^(public|hidden)_", "", name)
    return re.sub(r"_(public|hidden)$", "", n)


# Resource metrics (wall time, memory): an accurate reference is legitimately slower / bigger than a trivial naive
# baseline, so "reference worse than naive" does not mean the metric fails to measure the method (e2e-prod-20261109:
# 2/2 specs had a hidden runtime metric, ref 0.58 s vs naive 0.40 s, and the item was dropped after 2 S8 rounds that
# could not make the reference faster than the shortcut).  Name-based; a spec may also mark {"kind": "resource"}.
# Unambiguous compute-resource tokens only.  Units and generic words ("seconds", "time_s", "latency", "elapsed",
# "rss" = residual sum of squares, "mb", "mem") are left out on purpose: a quality metric such as a delay-estimation
# error in seconds misread as a resource metric would lose this check.  Anything else: declare kind="resource".
RESOURCE_METRIC = re.compile(r"(?:^|_)(?:runtime|wall_?time|walltime|cpu_time|peak_memory|peak_rss|max_rss|peak_mem)"
                             r"(?:_|$)", re.I)


def is_resource_metric(m: dict) -> bool:
    return m.get("kind") == "resource" or bool(RESOURCE_METRIC.search(m.get("name", "")))


def _noise(a: float, b: float, floor_abs: float) -> bool:
    """Both values below the absolute floating-point noise floor (thresholds.noise_floor_abs): their difference is
    rounding, not a difference in method.  This drops ref/mid separation whenever both sit below the floor, even if
    naive is above it -- a metric whose natural scale is that small needs noise_floor_abs = 0 (or smaller)."""
    return abs(a) < floor_abs and abs(b) < floor_abs


def _worse(direction: str, a: float, b: float) -> bool:
    """is a worse than b"""
    return a > b if direction == "<=" else a < b


def _round_sig(x: float, sig: int, direction: str, toward_loose: bool) -> float:
    if x == 0 or not math.isfinite(x):
        return x
    e = math.floor(math.log10(abs(x))) - sig + 1
    q = 10.0 ** e
    f = math.ceil if (direction == "<=") == toward_loose else math.floor
    return round(f(x / q) * q, max(0, -e))


def set_thresholds(spec: dict, measure: dict, cfg: dict) -> dict:
    """measure = {"ref": {seed: {metric: value}}, "mid": {...}, "naive": {...}} -> thresholds report"""
    tc = cfg["thresholds"]
    floor_abs = float(tc.get("noise_floor_abs", 1e-9))
    out, sep = {}, []
    resource = {m["name"] for m in spec["metrics"] if is_resource_metric(m)}
    # spec.resource_metric_gating (default false): wall time / memory are recorded but never decide a run, so
    # they cannot separate the mid baseline either (only speed-contribution papers gate on them)
    gating = bool(spec.get("resource_metric_gating"))
    ungated = resource if not gating else set()
    for m in spec["metrics"]:
        name, d = m["name"], m["direction"]
        r_vals = [v.get(name) for v in measure["ref"].values()]
        m_vals = [v.get(name) for v in measure["mid"].values()]
        if name in ungated and any(x is None or not math.isfinite(x) for x in r_vals) and \
                any(x is not None and math.isfinite(x) for x in r_vals):
            r_vals = [x for x in r_vals if x is not None and math.isfinite(x)]   # recorded-only: some seed has it
        # (no value at all is still ref_metric_missing: every threshold must be a number downstream)
        if any(x is None or not math.isfinite(x) for x in r_vals):
            out[name] = dict(direction=d, threshold=None, error="reference metric missing/non-finite")
            continue
        r = max(r_vals) if d == "<=" else min(r_vals)
        # v2.3: the reference sitting exactly on the metric's empty-output value (measured on nop) means it did not
        # produce that deliverable (e2e-iter1 IEnKS: ref filter_rmse_public = 1e6 -> threshold 1.5e6).  Works in
        # both directions, for negative / zero / large-scale metrics (review #7).
        nop_vals = [v.get(name) for v in measure.get("nop", {}).values()]
        hit = [x for x in r_vals for nv in nop_vals if nv is not None and math.isfinite(nv) and
               math.isclose(x, nv, rel_tol=1e-12, abs_tol=1e-15)]
        if hit and name not in ungated:      # a recorded-only resource value may equal nop's (e.g. same RSS)
            out[name] = dict(direction=d, threshold=None,
                             error=f"reference value {hit[0]:g} equals the empty-output value of this metric")
            continue
        mm = [x for x in m_vals if x is not None and math.isfinite(x)]
        m_best = (min(mm) if d == "<=" else max(mm)) if mm else None
        margin = tc["min_ref_margin"]
        naive_capped = False
        cap_bound = None
        nv = [v.get(name) for v in measure.get("naive", {}).values()]
        nv = [x for x in nv if x is not None and math.isfinite(x)]
        n_best = (min(nv) if d == "<=" else max(nv)) if nv else None
        nop_fin = [x for x in nop_vals if x is not None and math.isfinite(x)]
        nop_worse = [x for x in nop_fin if _worse(d, x, r)]
        nop_best = (min(nop_worse) if d == "<=" else max(nop_worse)) if nop_worse else None
        separating = m_best is not None and _worse(d, m_best, r) and \
            abs(m_best - r) > margin * max(abs(r), 1e-12) and not _noise(r, m_best, floor_abs)
        if name in ungated:
            separating = False                 # recorded only: never decides a run, so it separates nothing
        if separating:
            if r > 0 and m_best > 0:
                thr = math.exp(math.log(r) + tc["frac"] * (math.log(m_best) - math.log(r)))
            else:
                thr = r + tc["frac"] * (m_best - r)
        else:
            # resource metrics (wall time / memory) are noisy run to run (e2e-prod-20261109: reference 0.58 s in S6A,
            # 0.93 s when S7 re-measured it -> threshold ref x1.5 = 0.88 failed the oracle gate): wider margin
            lm = tc.get("resource_loose_margin", 2.0) if name in resource else tc["loose_margin"]
            thr = r * (1 + lm) if (d == "<=") == (r >= 0) else r * (1 - lm)
            if r == 0:
                zero_floor = floor_abs if floor_abs > 0 else 1e-9
                thr = zero_floor if d == "<=" else -zero_floor
            # v2.1: a non-separating metric must still reject the naive baseline when the naive is clearly worse
            # (e2e-iter1: oracle-relative RMSE ratio, ref 1.00, naive 1.48-1.58, loose threshold 1.6 let naive pass)
            # v2.2: also when naive is worse by less than min_ref_margin (e2e-iter1: Pearson ref 0.996, naive 0.89,
            # loose rule gave 0.49), but never tighter than the reference worsened by min_ref_margin
            if n_best is not None and _worse(d, n_best, r):
                mid_n = math.exp(math.log(r) + tc["frac"] * (math.log(n_best) - math.log(r))) \
                    if r > 0 and n_best > 0 else r + tc["frac"] * (n_best - r)
                fm = tc.get("resource_loose_margin", 2.0) if name in resource else margin
                floor = r * (1 + fm) if (d == "<=") == (r >= 0) else r * (1 - fm)
                if _worse(d, floor, mid_n):          # midpoint tighter than the reference margin allows
                    mid_n = floor
                nz_max = float(tc.get("near_zero_ref_headroom_max", 0.0) or 0.0)
                if r == 0 and tc.get("zero_ref_naive_headroom", True) and not _noise(r, n_best, floor_abs):
                    # Exact-zero reference with non-noise worse naive: always use the midpoint between 0 and
                    # n_best (never a 1e-9 or floor_abs ceiling that could admit naive) and keep naive_capped=True
                    # so post-rounding rejection checks hold strictly.
                    thr, naive_capped, cap_bound = mid_n, True, n_best
                elif (d == "<=" and 0 < r <= nz_max and name not in resource
                      and not _noise(r, n_best, floor_abs)):
                    # Near-zero / clamped-floor reference (e.g. measure.py floors relerr at 1e-6) on a non-separating
                    # <= error metric: bound widening by BOTH naive and empty-output (nop) so missing deliverables
                    # are never admitted, and require the bound to be orders of magnitude worse than r.
                    bound = min(n_best, nop_best) if (nop_best is not None and _worse(d, nop_best, r)) else n_best
                    if bound >= max(r * 100.0, 1e-3):
                        mid_b = math.exp(math.log(r) + tc["frac"] * (math.log(bound) - math.log(r)))
                        if mid_b > thr and _worse(d, bound, mid_b):
                            thr, naive_capped, cap_bound = mid_b, True, bound
                if not naive_capped and _worse(d, thr, mid_n):
                    thr, naive_capped, cap_bound = mid_n, True, n_best
        # raw values (None / inf / nan included): a missing or non-finite value is not "at the floor"
        all_vals = r_vals + m_vals + [v.get(name) for v in measure.get("naive", {}).values()]
        if not separating and d == "<=" and all(x is not None and math.isfinite(x) and 0 <= x < floor_abs
                                                 for x in all_vals):
            # every measured solution (ref, mid, naive) sits at the floating-point noise floor of an error metric
            # (e2e-prod-20261109: ref 4.3e-11, mid 2.7e-11, naive 4.3e-11): the metric separates nothing, and ref x1.5
            # would fail a correct implementation that merely rounds differently
            thr, naive_capped, cap_bound = floor_abs, False, None
            at_floor = True
        else:
            at_floor = False
        exact = thr
        thr = exact if at_floor else _round_sig(exact, tc["sig_digits"], d, toward_loose=True)   # floor: kept exact
        if separating and not _worse(d, m_best, thr):   # rounding must not let the mid baseline pass
            thr = _round_sig(exact, tc["sig_digits"] + 2, d, toward_loose=False)
        eff_bound = cap_bound if cap_bound is not None else n_best
        if naive_capped and not _worse(d, eff_bound, exact):
            # the cap fell back to the reference-margin floor and the naive baseline clears even the exact value:
            # this metric does not reject naive at any precision, so keep the readable rounding.
            naive_capped = False
        if naive_capped and not _worse(d, eff_bound, thr):  # nor the naive/nop bound (review #9)
            for extra in (1, 2, 3):
                thr = _round_sig(exact, tc["sig_digits"] + extra, d, toward_loose=True)
                if _worse(d, eff_bound, thr):
                    break
        if naive_capped and not _worse(d, eff_bound, thr):
            # last readable try: tighten at sig+3 (<= 1e-5 relative, far inside the reference's >= 10 % margin)
            thr = _round_sig(exact, tc["sig_digits"] + 3, d, toward_loose=False)
        if (naive_capped and not _worse(d, eff_bound, thr)) or (separating and not _worse(d, m_best, thr)):
            out[name] = dict(direction=d, threshold=None, error="threshold_unreadable: rounding admits baseline")
            continue
        if separating:
            sep.append(name)
        ok_ref = not _worse(d, r, thr)
        noise_scale_warning = bool(
            d == "<=" and not at_floor and 0 < thr < 1e-7
            and n_best is not None and n_best >= 1e-3
        )
        entry = dict(direction=d, threshold=thr, ref_worst=r, mid_best=m_best, separating=separating,
                     ref_passes=ok_ref, naive_capped=naive_capped)
        if noise_scale_warning:
            entry["noise_scale_warning"] = True
        out[name] = entry
    # v2.2: the 1..2 "near miss" rule counts failed criteria, not metric names: the same quantity measured on public
    # and on hidden data (public_X / hidden_X / X_public ...) is one criterion (e2e-iter1 RCESPP: mid failed
    # public_optimal_frac + hidden_optimal_frac + hidden_mean_rel_gap = 2 criteria, was counted as 3 and dropped)
    mid_fail = {s: len({metric_family(k) for k, t in out.items() if k not in ungated
                        and t.get("threshold") is not None
                        and v.get(k) is not None and _worse(t["direction"], v[k], t["threshold"])
                        and (t.get("separating") or not _noise(t["ref_worst"], v[k], floor_abs))})
                for s, v in measure["mid"].items()}
    naive_fail = {s: sum(1 for k, t in out.items() if k not in ungated and t.get("threshold") is not None
                         and v.get(k) is not None
                         and _worse(t["direction"], v[k], t["threshold"])) + sum(1 for k in out if k not in v
                                                                                 and k not in ungated)
                  for s, v in measure.get("naive", {}).items()}
    # v2.2: the reference must not be clearly worse than the naive baseline on any metric; otherwise that metric
    # does not measure the method (e2e-iter1 IEnKS: on the hidden regime the reference diverged, filter RMSE 4.19
    # vs naive 3.39-3.52, and the loose rule still produced thresholds that both passed)
    ref_worse = []
    for name, t in out.items():
        if t.get("threshold") is None or name in resource:
            continue
        nv = [v.get(name) for v in measure.get("naive", {}).values()]
        nv = [x for x in nv if x is not None and math.isfinite(x)]
        if nv:
            n_best = min(nv) if t["direction"] == "<=" else max(nv)
            if _worse(t["direction"], t["ref_worst"], n_best) and \
                    abs(t["ref_worst"] - n_best) > tc["min_ref_margin"] * max(abs(n_best), 1e-12) and \
                    not _noise(t["ref_worst"], n_best, floor_abs):     # both at the noise floor: not "worse"
                ref_worse.append(name)
    lo, hi = tc["min_mid_fail"], tc["max_mid_fail"]
    status = "ok"
    decides = {k: t for k, t in out.items() if k not in ungated}     # recorded-only metrics decide nothing
    if any(t.get("threshold") is None for t in out.values()):         # (but every threshold must exist)
        status = "ref_metric_missing"
    elif ref_worse:
        status = "ref_worse_than_naive"
    elif not all(t["ref_passes"] for t in decides.values()):
        status = "ref_fails"
    elif not mid_fail or not all(lo <= n <= hi for n in mid_fail.values()):
        status = "not_separable"
    return dict(status=status, thresholds=out, separating=sep, mid_fail=mid_fail, naive_fail=naive_fail,
                ref_worse_than_naive=ref_worse, resource_metric_gating=gating,
                ungated_resource=sorted(ungated))


# ------------------------------------------------------------------------------------------------ S6B early stops
def crashed_runs(measure: dict, who: str) -> dict:
    """{run tag: stderr tail} of `who` (mid / naive / ref) runs that exited non-zero (crash / timeout)."""
    return {k: (v.get("err") or "")[-400:] for k, v in (measure.get("runs") or {}).items()
            if re.fullmatch(rf"{who}\d+", k) and v.get("solve_rc") not in (0, None)}


def ref_naive_ratios(th: dict, measure: dict, cfg: dict) -> dict:
    """For each metric flagged ref_worse_than_naive: how many times worse the reference is than the best naive seed
    (error metrics "<=": ref / naive; score metrics ">=": naive / ref).  Metrics where the denominator is at the
    noise floor or the values have mixed signs are left out (no meaningful ratio: e.g. naive FDR 0 because the
    naive baseline selects nothing)."""
    floor_abs = float(cfg["thresholds"].get("noise_floor_abs", 1e-9))
    out = {}
    for name in th.get("ref_worse_than_naive") or []:
        t = th["thresholds"][name]
        nv = [v.get(name) for v in (measure.get("naive") or {}).values()]
        nv = [x for x in nv if x is not None and math.isfinite(x)]
        if not nv:
            continue
        r = t["ref_worst"]
        if t["direction"] == "<=":
            n = min(nv)
            num, den = r, n
        else:
            n = max(nv)
            num, den = n, r
        if den is None or num is None or den <= floor_abs or num <= 0:
            continue
        out[name] = num / den
    return out


def s6b_decision(th: dict, measure: dict, cfg: dict, state: dict) -> dict:
    """What S6B does with a thresholds report: dict(action, reason, rule, detail).

    action: "S6C" (ok) | "S8" (repair) | "S6M" (rewrite mid only) | "S5" (new spec) | "S6A" (regenerate code) |
    "drop".  rule is set when an early-stop rule decided (also logged as an `early_stop` event):
      ref_gross      reference worse than naive by >= gen.ref_gross_ratio -> S6A once, then drop
      mid_crashed    mid exited non-zero -> S6M (code bug, the count of failed criteria means nothing)
      mid_far        mid fails far more criteria than allowed -> drop without S6M / S5
    Counters (state): mid_rework, back_to_spec, ref_rewrite.
    A crashed mid only matters when the item is not separable: a mid that wrote its outputs and then exited
    non-zero but still fails 1..max_mid_fail criteria is a valid near miss (status ok -> S6C, as before)."""
    g = cfg["gen"]
    st = th["status"]
    if st == "ok":
        return dict(action="S6C", reason="ok", rule=None, detail={})
    if st == "ref_worse_than_naive":
        ratios = ref_naive_ratios(th, measure, cfg)
        gross = {k: v for k, v in ratios.items() if v >= float(g.get("ref_gross_ratio", 10.0))}
        detail = dict(ratios={k: float(f"{v:.3g}") for k, v in ratios.items()}, gross_ratio=g.get("ref_gross_ratio"))
        if gross:
            if state.get("ref_rewrite", 0) < int(g.get("ref_rewrite_max", 1)):
                return dict(action="S6A", reason="ref_grossly_wrong", rule="ref_gross", detail=detail)
            return dict(action="drop", reason="ref_grossly_wrong", rule="ref_gross", detail=detail)
        return dict(action="S8", reason=st, rule=None, detail=detail)
    if st != "not_separable":
        return dict(action="S8", reason=st, rule=None, detail={})
    lo, hi = cfg["thresholds"]["min_mid_fail"], cfg["thresholds"]["max_mid_fail"]
    n_crit = len({metric_family(k) for k in th["thresholds"]})
    fails = list((th.get("mid_fail") or {}).values())
    crashed = crashed_runs(measure, "mid")
    detail = dict(mid_fail=th.get("mid_fail"), criteria=n_crit, allowed=[lo, hi], mid_crashed=sorted(crashed))
    rework_left = state.get("mid_rework", 0) < g.get("mid_rework_max", 1)
    if crashed:
        if rework_left:
            return dict(action="S6M", reason="mid_crashed", rule="mid_crashed", detail=detail)
    elif fails:
        n = min(fails)          # every seed must be far: one seed near the band keeps the item
        far = n >= hi + int(g.get("mid_far_above", 2)) or (n >= hi + 1 and n >= n_crit)
        if far:
            return dict(action="drop", reason="mid_far_from_ref", rule="mid_far", detail=detail)
    if rework_left:
        return dict(action="S6M", reason="mid_not_separable", rule=None, detail=detail)
    # back to S5 (new spec + all code) only for a near miss: mid ran, failed at least one criterion and at most one
    # more than allowed.  A mid that fails nothing after S6M (the dropped steps do not matter) or far too much is
    # a content verdict, not a near miss.
    near = not crashed and bool(fails) and min(fails) >= 1 and max(fails) <= hi + 1
    if near and state.get("back_to_spec", 0) < g["back_to_spec_max"]:
        return dict(action="S5", reason="mid_not_separable", rule=None, detail=detail)
    return dict(action="drop", reason="mid_not_separable", rule=None if near or not g["back_to_spec_max"]
                else "not_near_miss", detail=detail)
