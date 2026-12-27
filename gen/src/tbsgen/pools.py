"""Provider-wide concurrency pools: one cap per model route, shared by every stage and every worker process.

Configured in one place (`[concurrency]`, README section "Concurrency").  When the section is absent the older
per-module caps (`code.max_concurrent_agent_jobs`, `code.agent_job_caps`, `calib.max_concurrent_jobs`,
`calib.max_concurrent_jobs_by_who`) apply exactly as before; when it is present it replaces them.

    [concurrency.pools.opus]
    cap = 4                                  # 0 = unlimited
    reserve = { teacher = 1, review = 1 }    # roles that keep up to r slots for themselves

    [concurrency.pools.deepseek]
    cap = 0

    [concurrency.routes]
    S4c = "deepseek"
    S5G = "opus"
    "S9:glm" = "deepseek"
    "S9:teacher" = "opus"
    S9R = "opus"

Semantics:
  * a pool counts every running job routed to it, across S4c / S5G / S9 / S9R and every worker process;
  * a reserve guarantees that role up to r slots: another role may only use cap - sum(unused reserves);
  * no preemption: lowering a cap never stops a running job, admission simply waits;
  * cross-process admission is serialised by one flock per pool (<run>/.pool-<name>.lock), held from the
    admission check until the caller has written the job record, so two workers never both take the last slot.

Role names (what `reserve` is keyed by): runnability (S4c), authoring (S5G), glm (S9 student), neon (S9 neon),
teacher (S9 teacher, also accepted as `calibrate_teacher`), review (S9R).  A route is `S4c`, `S5G`, `S9:<role>`,
`S9R`; a bare role name is accepted wherever a route is.

Lock order: item lock -> legacy slot lock -> pool lock.  Nothing takes an item lock while holding a pool lock.
"""
from __future__ import annotations

import contextlib
import copy
import fcntl
import os
import re
import threading
import time
from pathlib import Path

from .state import mark_pool_active, pool_index_lock, read_json

#: slot states of an S4c / S5G run record (stages_a._agent_admission)
SLOT_STATES = ("reserved", "launched", "remote_unknown")

#: active-slot directory index under <run>/.pool-active/ (bootstrapped once for runs > INDEX_MIN_ITEMS)
INDEX_DIR = ".pool-active"
INDEX_READY = ".ready-v2"
INDEX_MIN_ITEMS = 64
RECONCILE_INTERVAL_S = 300.0
PRUNE_GRACE_S = 10.0

ROLE_OF = {"S4c": "runnability", "S5G": "authoring", "S9:glm": "glm", "S9:neon": "neon",
           "S9:teacher": "teacher", "S9R": "review"}
ALIASES = {"runnability": "S4c", "s4c": "S4c", "authoring": "S5G", "s5g": "S5G",
           "glm": "S9:glm", "student": "S9:glm", "neon": "S9:neon", "teacher": "S9:teacher",
           "calibrate_teacher": "S9:teacher", "review": "S9R", "s9r": "S9R"}

#: the documented defaults, used to fill whatever the user's [concurrency] table leaves out
TEMPLATE = {
    "pools": {"opus": {"cap": 4, "reserve": {"teacher": 1, "review": 1}},
              "deepseek": {"cap": 0, "reserve": {}}},
    "routes": {"S4c": "deepseek", "S5G": "opus", "S9:glm": "deepseek", "S9:teacher": "opus", "S9R": "opus"},
}

_QUEUED = re.compile(r"queued:\s*pool\s+(\S+)\s+full")
_ANNOUNCED: set = set()
_LOCAL = threading.local()          # pool name -> open file handle of this thread's hold
_LOCK = threading.Lock()


# ------------------------------------------------------------------ config
def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def enabled(cfg: dict) -> bool:
    """True when the run is configured with the [concurrency] section (pools replace the old keys)."""
    return isinstance(cfg.get("concurrency"), dict) and bool(cfg.get("concurrency"))


def config(cfg: dict) -> dict | None:
    """The effective [concurrency] table, or None when the section is absent.

    The documented TEMPLATE supplies everything the run does not state: unchanged routes and the pools it names.
    For a pool you do mention, only the keys you write change (so `[concurrency.pools.opus] cap = 8` keeps the
    teacher/review reserves, and `reserve = {}` clears them); a pool the template does not know gets the defaults
    cap 0 (unlimited) and no reserves.
    """
    sec = cfg.get("concurrency")
    if not isinstance(sec, dict) or not sec:
        return None
    out = _merge({k: v for k, v in TEMPLATE.items() if k != "pools"}, {k: v for k, v in sec.items() if k != "pools"})
    pools = copy.deepcopy(TEMPLATE["pools"])
    for name, body in (sec.get("pools") or {}).items():
        pool = copy.deepcopy(pools.get(str(name)) or {})
        pool.update(copy.deepcopy(body or {}))
        pool.setdefault("cap", 0)
        pool.setdefault("reserve", {})
        pools[str(name)] = pool
    out["pools"] = pools
    return out


def legacy_keys(cfg: dict) -> list[str]:
    """The old scattered caps that a [concurrency] section replaces (for the both-set warning)."""
    code, calib = cfg.get("code") or {}, cfg.get("calib") or {}
    out = []
    if code.get("max_concurrent_agent_jobs") is not None:
        out.append("code.max_concurrent_agent_jobs")
    if code.get("agent_job_caps"):
        out.append("code.agent_job_caps")
    if calib.get("max_concurrent_jobs") is not None:
        out.append("calib.max_concurrent_jobs")
    if calib.get("max_concurrent_jobs_by_who"):
        out.append("calib.max_concurrent_jobs_by_who")
    return out


def check(P) -> None:
    """The one-time per-run warnings: [concurrency] set while the old caps are too, and an over-reserved pool."""
    check_legacy(P)
    check_reserves(P)


def check_legacy(P) -> None:
    """Emit one warning event per run and process when [concurrency] and the old keys are both set."""
    if not enabled(P.cfg):
        return
    keys = legacy_keys(P.cfg)
    root = str(getattr(P.store, "root", ""))
    with _LOCK:
        if not keys or ("legacy", root) in _ANNOUNCED:
            return
        _ANNOUNCED.add(("legacy", root))
    P.store.event("concurrency_legacy_caps_ignored", keys=keys,
                  note="[concurrency] is set: the old per-module caps are ignored")


def check_reserves(P) -> None:
    """Warn (once per run and process) when a pool reserves more slots than it has: its roles would then be
    blocked from the shared part entirely, which is almost never what the operator meant."""
    c = config(P.cfg)
    if c is None:
        return
    root = str(getattr(P.store, "root", ""))
    for name, pool in (c.get("pools") or {}).items():
        cap, total = int(pool.get("cap") or 0), sum(_reserves(pool).values())
        if not cap or total <= cap:
            continue
        with _LOCK:
            if ("reserve", root, name) in _ANNOUNCED:
                continue
            _ANNOUNCED.add(("reserve", root, name))
        P.store.event("concurrency_pool_over_reserved", pool=name, cap=cap, reserved=total,
                      note="reserves exceed the pool cap: only the reserved roles can start jobs")


# ------------------------------------------------------------------ routes
def key_of(name: str | None) -> str | None:
    """Route key for a stage ('S4c', 'S5G', 'S9R'), a role-qualified key ('S9:teacher') or a bare role."""
    if not name:
        return None
    name = str(name)
    if name in ROLE_OF:
        return name
    if name.lower() in ALIASES:
        return ALIASES[name.lower()]
    head = name.split(":", 1)
    if len(head) == 2 and f"{head[0]}:{head[1].lower()}" in ROLE_OF:
        return f"{head[0]}:{head[1].lower()}"
    return None


def role_of(key: str) -> str:
    return ROLE_OF.get(key) or (key.split(":", 1)[1].lower() if ":" in key else key.lower())


def _routes(c: dict) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for key, pool in (c.get("routes") or {}).items():
        k = key_of(key) or str(key)
        if isinstance(pool, str) and pool:
            out[k] = (pool, role_of(k))
    return out


def _route(c: dict, key: str) -> tuple[str, str] | None:
    """(pool, role) for a job key: its own route, else the stage's, else 'default'."""
    routes = _routes(c)
    if key in routes:
        return routes[key]
    stage = key.split(":", 1)[0]
    if stage in routes:
        return routes[stage][0], role_of(key)
    if "default" in routes:
        return routes["default"][0], role_of(key)
    return None


def _reserves(pool: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, n in (pool.get("reserve") or {}).items():
        key = key_of(str(name))
        out[role_of(key) if key else str(name).lower()] = int(n)
    return out


# ------------------------------------------------------------------ counting
def _items(P):
    """The item directories of the run (the job records are what counts, state.json need not exist yet)."""
    root = Path(P.store.root) / "items"
    try:
        return sorted(Path(e.path) for e in os.scandir(root) if e.is_dir())
    except FileNotFoundError:
        return []


def _index_dir(P) -> Path:
    return Path(P.store.root) / INDEX_DIR


def _index_ready_fresh(idx: Path) -> bool:
    ready = idx / INDEX_READY
    try:
        st = ready.stat()
    except FileNotFoundError:
        return False
    return (time.time() - st.st_mtime) < RECONCILE_INTERVAL_S


def _bootstrap_index(P, dirs: list[Path], calib_occupied_items: set[str], agent_active_items: set[str]) -> None:
    """Populate `<run>/.pool-active/` after a full scan so subsequent checks stay O(active)."""
    if (Path(P.store.root) / ".pool-index-unaware").exists():
        return
    idx = _index_dir(P)
    try:
        idx.mkdir(parents=True, exist_ok=True)
        owners = calib_occupied_items | agent_active_items
        for iid in owners:
            mark_pool_active(Path(P.store.root), iid)
        if any(not (idx / iid).is_file() for iid in owners):
            (idx / ".invalid").touch()
            return
        ready = idx / INDEX_READY
        tmp = idx / f".ready.tmp{os.getpid()}"
        tmp.write_text(f"{len(dirs)}\n")
        os.replace(tmp, ready)
        (idx / ".invalid").unlink(missing_ok=True)
    except OSError:
        pass


def _unresolved(item):
    return any(isinstance(run, dict) and run.get("outcome") is None
               for directory in ("calib", "review")
               for run in read_json(item / directory / "runs.json", []) or [])


def active_item_ids(P) -> list[str] | None:
    """Active item ids from `<run>/.pool-active/` when the index is ready and fresh, else None (full scan)."""
    if not P.cfg["run"].get("pool_index", False) or (Path(P.store.root) / ".pool-index-unaware").exists():
        return None
    idx = _index_dir(P)
    if (idx / ".invalid").exists() or not _index_ready_fresh(idx):
        return None
    try:
        return sorted(e.name for e in os.scandir(idx) if not e.name.startswith(".") and e.is_file())
    except FileNotFoundError:
        return None


def _prune_inactive(P, candidate_ids: list[str], active_ids: set[str]) -> None:
    """Lazily remove stale markers older than PRUNE_GRACE_S that no longer hold any slot."""
    idx = _index_dir(P)
    cutoff = time.time() - PRUNE_GRACE_S
    for iid in candidate_ids:
        if iid in active_ids:
            continue
        marker = idx / iid
        try:
            if marker.stat().st_mtime < cutoff:
                with pool_index_lock(Path(P.store.root)):
                    if marker.stat().st_mtime >= cutoff:
                        continue
                    from .stages_b import _occupied_slots
                    item = Path(P.store.root) / "items" / iid
                    if any((read_json(item / stage / "run.json", {}) or {}).get("state") in SLOT_STATES
                           for stage in ("S4c", "S5G")) or _unresolved(item) or _occupied_slots(P, item_ids=[iid]):
                        continue
                    marker.unlink(missing_ok=True)
        except OSError:
            pass


def running(P) -> list[dict]:
    """Every job holding a slot right now: {'key', 'job', 'item'} (item is None for S9 / S9R records)."""
    out: list[dict] = []
    indexed = active_item_ids(P)
    root_items = Path(P.store.root) / "items"
    from .stages_b import _occupied_slots            # lazy: stages_b imports stages_a which imports this module
    if indexed is not None:
        agent_active: set[str] = set()
        for iid in indexed:
            d = root_items / iid
            for kind in ("S4c", "S5G"):
                r = read_json(d / kind / "run.json", None) or {}
                if r.get("state") in SLOT_STATES:
                    agent_active.add(iid)
                    out.append(dict(key=kind, job=r.get("job_name"), item=iid))
        calib_active: set[str] = set()
        for job, who in _occupied_slots(P, item_ids=indexed, active_items=calib_active):
            key = "S9R" if who == "review" else f"S9:{who}"
            out.append(dict(key=key, job=job, item=None))
        _prune_inactive(P, indexed, agent_active | calib_active)
        return out
    index_enabled = P.cfg["run"].get("pool_index", False)
    with pool_index_lock(Path(P.store.root)) if index_enabled else contextlib.nullcontext():
        return _scan_running(P, index_enabled)


def _scan_running(P, index_enabled):
    from .stages_b import _occupied_slots
    out = []
    dirs = _items(P)
    agent_active = set()
    for d in dirs:
        for kind in ("S4c", "S5G"):
            r = read_json(d / kind / "run.json", None) or {}
            if r.get("state") in SLOT_STATES:
                agent_active.add(d.name)
                out.append(dict(key=kind, job=r.get("job_name"), item=d.name))
    calib_active = set()
    for job, who in _occupied_slots(P, item_ids=[d.name for d in dirs] if index_enabled else None, active_items=calib_active):
        key = "S9R" if who == "review" else f"S9:{who}"
        out.append(dict(key=key, job=job, item=None))
    if index_enabled and len(dirs) > INDEX_MIN_ITEMS:
        calib_active.update(d.name for d in dirs if _unresolved(d))
        _bootstrap_index(P, dirs, calib_active, agent_active)
    return out


def pool_of(cfg: dict, kind_or_role: str | None) -> tuple[str, str] | None:
    """Return `(pool_name, role)` for a route key when `[concurrency]` is enabled, else None."""
    c = config(cfg)
    if c is None:
        return None
    k = key_of(kind_or_role)
    return _route(c, k) if k else None


def _counts(P, c: dict) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for rec in running(P):
        route = _route(c, str(rec["key"]))
        if route is None:
            continue
        pool, role = route
        out.setdefault(pool, {})
        out[pool][role] = out[pool].get(role, 0) + 1
    return out


def _queued(P, items=None) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in (P.store.items() if items is None else items):
        if it.state.get("status") != "waiting":
            continue
        m = _QUEUED.search(str(it.state.get("reason") or ""))
        if m:
            out[m.group(1)] = out.get(m.group(1), 0) + 1
    return out


def usage(P, *, items=None) -> dict:
    """Per-pool used / cap, used by role, reserves and the number of items queued on the pool."""
    c = config(P.cfg)
    if c is None:
        return {}
    counts = _counts(P, c)
    queued = _queued(P, items=items)
    out = {}
    for name, pool in (c.get("pools") or {}).items():
        by = counts.get(name) or {}
        out[str(name)] = dict(cap=int(pool.get("cap") or 0), used=sum(by.values()), by_role=dict(by),
                              reserve=_reserves(pool), queued=queued.get(str(name), 0),
                              routes=sorted(k for k, (p, _) in _routes(c).items() if p == str(name)))
    return out


# ------------------------------------------------------------------ admission
def _busy_reason(name: str, pool: dict, by: dict[str, int], role: str) -> str | None:
    """None when one more job of `role` may start, else the reason it must wait.

    cap counts every running job of the pool (0 = unlimited).  A reserve is a floor: the slots nobody uses yet
    (sum over roles of max(0, reserve - used)) are held back from the shared part, so a reserved role always finds
    its slot free while every other role shares what is left over.
    """
    cap = int(pool.get("cap") or 0)
    if not cap:                                     # 0 = unlimited
        return None
    used = sum(by.values())
    if used >= cap:                                 # a full pool blocks every role equally
        return f"pool {name} full ({used}/{cap})"
    reserves = _reserves(pool)
    unused = {r: max(0, n - by.get(r, 0)) for r, n in reserves.items()}
    allowed = cap - sum(unused.values())            # slots the shared part may fill right now
    if used + 1 <= allowed or by.get(role, 0) < reserves.get(role, 0):
        return None
    held = ", ".join(f"{r} {n}" for r, n in sorted(unused.items()) if n)
    return f"pool {name} full ({used}/{cap}, reserved for {held})" if held else f"pool {name} full ({used}/{cap})"


def admit(P, kind_or_role: str | None, own_job: str | None = None, *, own_item: str | None = None) -> str | None:
    """None when a new job of `kind_or_role` may start, else the reason it must wait.

    `kind_or_role` is 'S4c', 'S5G', 'S9:<role>', 'S9R' or a bare role.  `own_job` / `own_item` are excluded from
    the occupancy (a job never counts against itself).  Call under `hold(P, [kind])` when the caller then writes
    the job record: that keeps the check and the record in one critical section.
    """
    c = config(P.cfg)
    if c is None:
        return None
    key = key_of(kind_or_role)
    if key is None:
        return None
    route = _route(c, key)
    if route is None:
        return None
    name, role = route
    pool = (c.get("pools") or {}).get(name) or {}
    with _pool_lock(P, name):
        by = _live_counts(P, c, name, own_job=own_job, own_item=own_item)
        return _busy_reason(name, pool, by, role)


def any_full(P) -> str | None:
    """A reason when any configured pool is at its cap (the bare `_slots_full(P)` check)."""
    c = config(P.cfg)
    if c is None:
        return None
    counts = _counts(P, c)
    for name, pool in (c.get("pools") or {}).items():
        cap = int(pool.get("cap") or 0)
        used = sum((counts.get(name) or {}).values())
        if cap and used >= cap:
            return f"pool {name} full ({used}/{cap})"
    return None


def _live_counts(P, c: dict, name: str, *, own_job=None, own_item=None) -> dict[str, int]:
    by: dict[str, int] = {}
    for rec in running(P):
        if own_job and rec.get("job") == own_job:
            continue
        if own_item and rec.get("item") == own_item:
            continue
        route = _route(c, str(rec["key"]))
        if route is None or route[0] != name:
            continue
        by[route[1]] = by.get(route[1], 0) + 1
    return by


# ------------------------------------------------------------------ locking
def _lock_path(P, name: str) -> Path:
    return Path(P.store.root) / f".pool-{name}.lock"


@contextlib.contextmanager
def _pool_lock(P, name: str):
    """Thread- and process-reentrant hold of one pool lock (flock on <run>/.pool-<name>.lock)."""
    held = getattr(_LOCAL, "held", None)
    if held is None:
        held = _LOCAL.held = {}
    key = (str(Path(P.store.root).resolve()), name)
    if key in held:                                   # already held by this thread: nothing to do
        yield
        return
    path = _lock_path(P, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        held[key] = fh
        try:
            yield
        finally:
            held.pop(key, None)
            fcntl.flock(fh, fcntl.LOCK_UN)


@contextlib.contextmanager
def hold(P, keys):
    """Hold the pool lock(s) of `keys` for the admission check *and* the job-record write.

    A no-op when [concurrency] is absent.  Pools are taken in name order so two processes can never deadlock.
    """
    c = config(P.cfg)
    if c is None:
        yield
        return
    names = set()
    for key in keys:
        k = key_of(key)
        route = _route(c, k) if k else None
        if route:
            names.add(route[0])
    with contextlib.ExitStack() as stack:
        for name in sorted(names):
            stack.enter_context(_pool_lock(P, name))
        yield


def keys_for(P, *keys) -> tuple[str, ...]:
    """Normalise ('S9', 'teacher') -> ('S9:teacher',) style arguments for hold()."""
    out = []
    for key in keys:
        k = key_of(key)
        out.append(k or key)
    return tuple(out)
