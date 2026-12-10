"""Live job caps: change a few concurrency limits of a running `tbsgen run --loop` / `calib watch` worker without a
restart (e.g. a night profile for the shared Opus route).

The worker reads <run>/limits.override.toml at the start of every pass and (run --loop) before every item step;
an unchanged file costs one stat().  These keys are accepted:

    [concurrency.pools.opus]
    cap = 8                         # provider pool size (0 = unlimited)
    reserve = { teacher = 2 }       # merged over config.toml's reserves (other roles keep theirs)

    [code]                          # older per-module caps, still honoured for runs without [concurrency]
    max_concurrent_agent_jobs = 8                # shared S4c/S5G pool (stages with their own agent_job_caps excluded)
    [calib]
    max_concurrent_jobs = 16                     # all S9 / S9R jobs
    max_concurrent_jobs_by_who = { teacher = 2 } # merged over config.toml's table (other roles keep their caps)

Semantics:
  * the file overrides config.toml's values; deleting it restores them at the next pass;
  * an unreadable or invalid file changes nothing (the last good values stay) and is reported once per file version;
  * lowering a cap never stops a running job: admission simply waits until occupancy falls below the new cap.
Every change of the effective caps (and every rejected file version) is written to events.jsonl as `live_caps`
with the worker's pid and stage filter; each worker also keeps <run>/livecaps-status/<pid>.json with the caps it
currently enforces, so a scheduler can verify that every live worker took a new profile.
"""
from __future__ import annotations

import copy
import json
import os
import time
import tomllib
from pathlib import Path

FILE_NAME = "limits.override.toml"
MAX_CAP = 64
ALLOWED = {"code": ("max_concurrent_agent_jobs",), "calib": ("max_concurrent_jobs", "max_concurrent_jobs_by_who")}
#: [concurrency.pools.<name>] keys
POOL_KEYS = ("cap", "reserve")


def _cap(v, where: str):
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= MAX_CAP:
        raise ValueError(f"{where} must be an integer in 0..{MAX_CAP}")
    return v


def _pool(body, name: str) -> dict:
    if not isinstance(body, dict):
        raise ValueError(f"concurrency.pools.{name} must be a table")
    out: dict = {}
    for key, v in body.items():
        if key not in POOL_KEYS:
            raise ValueError(f"unsupported key concurrency.pools.{name}.{key}")
        if key == "reserve":
            if not isinstance(v, dict):
                raise ValueError(f"concurrency.pools.{name}.reserve must be a table")
            v = {str(who): _cap(n, f"concurrency.pools.{name}.reserve.{who}") for who, n in v.items()}
        else:
            v = _cap(v, f"concurrency.pools.{name}.cap")
        out[key] = v
    if not out:
        raise ValueError(f"concurrency.pools.{name} has no cap or reserve")
    return out


def parse(text: str) -> dict:
    """The override table, validated (ValueError on any unknown key or bad value)."""
    data = tomllib.loads(text)
    out: dict = {}
    for section, body in data.items():
        if section == "concurrency":
            if not isinstance(body, dict) or set(body) - {"pools"}:
                raise ValueError("unsupported key under [concurrency] (only [concurrency.pools.<name>])")
            pools = body.get("pools") or {}
            if not isinstance(pools, dict) or not pools:
                raise ValueError("[concurrency] needs at least one [concurrency.pools.<name>] table")
            out["concurrency"] = {"pools": {str(n): _pool(b, str(n)) for n, b in pools.items()}}
            continue
        if section not in ALLOWED or not isinstance(body, dict):
            raise ValueError(f"unsupported section [{section}]")
        for key, v in body.items():
            if key not in ALLOWED[section]:
                raise ValueError(f"unsupported key {section}.{key}")
            if key == "max_concurrent_jobs_by_who":
                if not isinstance(v, dict) or not v:
                    raise ValueError(f"{section}.{key} must be a non-empty table")
                v = {str(who): _cap(n, f"{section}.{key}.{who}") for who, n in v.items()}
            else:
                v = _cap(v, f"{section}.{key}")
            out.setdefault(section, {})[key] = v
    return out


def _effective(base: dict, override: dict) -> dict:
    eff = copy.deepcopy(base)
    for section, body in override.items():
        if section == "concurrency":
            for name, pool in (body.get("pools") or {}).items():
                # only the keys the override states: pools.config() fills the rest from the run's own table or
                # the template (an override of `cap` alone keeps the template's teacher / review reserves)
                cur = eff.setdefault("concurrency", {}).setdefault("pools", {}).setdefault(name, {})
                if "cap" in pool:
                    cur["cap"] = pool["cap"]
                if "reserve" in pool:
                    cur["reserve"] = {**(cur.get("reserve") or {}), **pool["reserve"]}
            continue
        for key, v in body.items():
            if key == "max_concurrent_jobs_by_who":
                eff[section][key] = {**(eff[section].get(key) or {}), **v}
            else:
                eff[section][key] = v
    return eff



def _pools_enabled(cfg: dict) -> bool:
    """The run is in pool mode ([concurrency] configured, its pools possibly all from the template defaults)."""
    from .pools import enabled
    return enabled(cfg)

class LiveCaps:
    """Owned by one worker process; call apply() at a pass boundary (never while holding an admission lock)."""

    def __init__(self, cfg: dict, root: str | Path, event=None, worker: str = ""):
        self.cfg = cfg
        self.path = Path(root) / FILE_NAME
        self.status_path = Path(root) / "livecaps-status" / f"{os.getpid()}.json"
        self.event = event
        self.worker = worker
        # the config.toml values this process started with: what a missing file means
        self.base = {s: {k: copy.deepcopy(cfg.get(s, {}).get(k)) for k in keys} for s, keys in ALLOWED.items()}
        if isinstance(cfg.get("concurrency"), dict) and cfg["concurrency"]:
            self.base["concurrency"] = copy.deepcopy(cfg["concurrency"])
        self.current = copy.deepcopy(self.base)
        self._seen = None          # (mtime_ns, size) of the last file version handled, or "absent"

    def _emit(self, **data):
        if self.event:
            self.event("live_caps", pid=os.getpid(), worker=self.worker, file=str(self.path), **data)
        try:                                     # best effort: a status file must never stop a worker
            self.status_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(pid=os.getpid(), worker=self.worker, ts=time.time(), **data)))
            os.replace(tmp, self.status_path)
        except OSError:
            pass

    def apply(self) -> dict | None:
        """Re-read the override if it changed; returns the new effective caps when they changed, else None."""
        try:
            st = self.path.stat()
            stamp = (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            stamp = "absent"
        if stamp == self._seen:
            return None
        self._seen = stamp
        override: dict = {}
        if stamp != "absent":
            try:
                override = parse(self.path.read_text())
                if "concurrency" in override and not _pools_enabled(self.base):
                    # a pool override for a run that does not configure [concurrency]: switching the run into pool
                    # mode is a config.toml change (it replaces the old caps), never a live tweak
                    raise ValueError("concurrency.pools.* needs a [concurrency] section in config.toml")
            except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
                self._emit(status="rejected", error=f"{type(exc).__name__}: {exc}", caps=self.current)
                return None
        eff = _effective(self.base, override)
        if eff == self.current:
            self._emit(status="unchanged", source="override" if override else "config", caps=eff)
            return None
        for section, body in eff.items():
            if section == "concurrency":
                # the effective [concurrency] table (config.toml's, plus the file's cap/reserve changes); a pool the
                # config did not have is introduced here, and pools.config() fills the documented defaults
                self.cfg["concurrency"] = copy.deepcopy(body)
                continue
            for key, v in body.items():
                self.cfg.setdefault(section, {})[key] = copy.deepcopy(v)
        self.current = eff
        self._emit(status="applied", source="override" if override else "config", caps=eff)
        return eff
