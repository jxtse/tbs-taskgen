"""[concurrency]: provider pools shared by S4c / S5G / S9 / S9R across worker processes, their reserves, unlimited
pools, live overrides, backward compatibility and cross-process admission.  No Docker, no network, no real jobs."""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tbsgen import livecaps, pools, stages_a, stages_b
from tbsgen.config import DEFAULTS, load_config
from tbsgen.pipeline import Pipeline
from tbsgen.state import Store, read_json, write_json

from test_calib_s9 import _env, _finish, _runs
from test_codeagent import _agent_item
from test_difficulty import _files

OPUS = {"cap": 4, "reserve": {"teacher": 1, "review": 1}}
ROUTES = {"S4c": "deepseek", "S5G": "opus", "S9:glm": "deepseek", "S9:teacher": "opus", "S9R": "opus"}


def _concurrency(**pools_):
    return {"pools": dict({"opus": OPUS, "deepseek": {"cap": 0}}, **pools_), "routes": dict(ROUTES)}


def _cfg(tmp_path, **pools_):
    """A run config with the [concurrency] section set (opus 4 with teacher/review reserves by default)."""
    return load_config(None, {"run": {"root": str(tmp_path / "run")}, "concurrency": _concurrency(**pools_)})


def _launched(it, kind, job):
    write_json(it.p(kind, "run.json"), {"state": "launched", "job_name": job})


def _calib_run(it, stage, job, who):
    """An item sitting in S9 / S9R with one running job record."""
    it.state.update(stage=stage, status="waiting", reason=f"awaiting {who} run {job}")
    it.save()
    write_json(it.p("review" if stage == "S9R" else "calib", "runs.json"),
               [dict(job_name=job, who=who, state="launched", outcome=None, n=1)])


def _has_runs(P, iid):
    return P.store.item(iid).p("calib", "runs.json").exists()


# ------------------------------------------------------------------ config / route plumbing
def test_section_absent_keeps_the_old_keys_and_disables_pools():
    cfg = load_config(None, {})
    assert DEFAULTS["concurrency"] is None
    assert "concurrency" not in cfg and not pools.enabled(cfg)
    assert pools.config(cfg) is None
    assert pools.admit(SimpleNamespace(cfg=cfg, store=None), "S5G") is None      # never consulted, never blocks


def test_section_present_fills_the_documented_defaults():
    cfg = load_config(None, {"concurrency": {"pools": {"opus": {"cap": 6}}}})
    c = pools.config(cfg)
    assert c["pools"]["opus"]["cap"] == 6
    assert c["pools"]["opus"]["reserve"] == {"teacher": 1, "review": 1}          # documented defaults kept
    assert c["pools"]["deepseek"]["cap"] == 0                                    # documented default pool
    assert c["routes"]["S5G"] == "opus" and c["routes"]["S4c"] == "deepseek"
    assert pools.TEMPLATE["pools"]["opus"] == {"cap": 4, "reserve": {"teacher": 1, "review": 1}}


def test_route_keys_normalise_stage_and_role():
    assert pools.key_of("S4c") == "S4c" and pools.key_of("S5G") == "S5G" and pools.key_of("S9R") == "S9R"
    assert pools.key_of("S9:glm") == "S9:glm" and pools.key_of("S9:Teacher") == "S9:teacher"
    assert pools.key_of("teacher") == "S9:teacher" and pools.key_of("calibrate_teacher") == "S9:teacher"
    assert pools.key_of("review") == "S9R" and pools.key_of("glm") == "S9:glm"
    assert pools.role_of("S5G") == "authoring" and pools.role_of("S9:teacher") == "teacher"


# ------------------------------------------------------------------ one pool, several stages
def test_opus_pool_is_shared_by_s5g_and_s9_teacher_and_review(tmp_path):
    P = Pipeline(_cfg(tmp_path))
    ids = P.ingest([dict(doi=f"10.1/p{i}") for i in range(4)])
    for i in range(3):                                  # three S5G (authoring) jobs are running
        _launched(P.store.item(ids[i]), "S5G", f"a{i}")
    # cap 4, reserves 1 + 1 -> authoring may use the 2 shared slots and is already over them
    assert pools.admit(P, "S5G", own_item=ids[3]) == "pool opus full (3/4, reserved for review 1, teacher 1)"
    assert pools.admit(P, "S9:teacher") is None         # the teacher's reserved slot is still free
    assert pools.admit(P, "S9R") is None
    # the teacher takes it: the pool is full for every role, whatever its reserve
    _calib_run(P.store.item(ids[0]), "S9", "t1", "teacher")
    assert pools.admit(P, "S9:teacher") == "pool opus full (4/4)"
    assert pools.admit(P, "S5G", own_item=ids[3]) == "pool opus full (4/4)"
    assert pools.usage(P)["opus"]["used"] == 4
    assert pools.admit(P, "S9:glm") is None             # the student is on the unlimited pool


def test_counts_across_stages_and_roles(tmp_path):
    P = Pipeline(_cfg(tmp_path))
    ids = P.ingest([dict(doi=f"10.1/q{i}") for i in range(3)])
    _launched(P.store.item(ids[0]), "S5G", "a0")
    _calib_run(P.store.item(ids[1]), "S9", "t1", "teacher")
    _calib_run(P.store.item(ids[2]), "S9R", "r1", "review")
    usage = pools.usage(P)["opus"]
    assert usage["by_role"] == {"authoring": 1, "teacher": 1, "review": 1} and usage["used"] == 3
    assert usage["reserve"] == {"teacher": 1, "review": 1} and usage["cap"] == 4
    assert usage["routes"] == ["S5G", "S9:teacher", "S9R"]
    # a finished run holds no slot; nor does an intent that never launched
    write_json(P.store.item(ids[1]).p("calib", "runs.json"),
               [dict(job_name="t1", who="teacher", state="launched", outcome="pass", n=1)])
    assert pools.usage(P)["opus"]["used"] == 2
    write_json(P.store.item(ids[0]).p("S5G", "run.json"), {"state": "intent"})
    assert pools.usage(P)["opus"]["used"] == 1


def test_own_job_and_own_item_are_not_counted_against_themselves(tmp_path):
    P = Pipeline(_cfg(tmp_path, opus={"cap": 1, "reserve": {}, "reserve_extra": None} if False else
                   {"cap": 1, "reserve": {}}))
    ids = P.ingest([dict(doi="10.1/z")])
    _launched(P.store.item(ids[0]), "S5G", "a0")
    assert pools.admit(P, "S5G") == "pool opus full (1/1)"
    assert pools.admit(P, "S5G", own_item=ids[0]) is None       # this item's own running job
    assert pools.admit(P, "S5G", own_job="a0") is None


# ------------------------------------------------------------------ reserves
def test_reserve_guarantees_a_slot_and_others_use_the_rest(tmp_path):
    P = Pipeline(_cfg(tmp_path, opus={"cap": 3, "reserve": {"teacher": 1}}))
    ids = P.ingest([dict(doi=f"10.1/r{i}") for i in range(4)])
    for i in range(2):                                  # authoring fills the shared part: cap - reserves = 2
        _launched(P.store.item(ids[i]), "S5G", f"a{i}")
    assert pools.admit(P, "S5G", own_item=ids[3]) == "pool opus full (2/3, reserved for teacher 1)"
    assert pools.admit(P, "S9:teacher") is None         # the reserve keeps one slot for the teacher
    _calib_run(P.store.item(ids[2]), "S9", "t1", "teacher")
    assert pools.admit(P, "S9:teacher") == "pool opus full (3/3)"       # its own job excluded: 3 of 3 used
    assert pools.admit(P, "S5G", own_item=ids[3]) == "pool opus full (3/3)"
    assert pools.admit(P, "S9R") == "pool opus full (3/3)"


def test_unlimited_pool_never_blocks(tmp_path):
    P = Pipeline(_cfg(tmp_path))
    ids = P.ingest([dict(doi=f"10.1/u{i}") for i in range(12)])
    for i, iid in enumerate(ids):
        _launched(P.store.item(iid), "S4c", f"u{i}")
    assert pools.admit(P, "S4c") is None and pools.admit(P, "S9:glm") is None
    assert pools.usage(P)["deepseek"] == dict(cap=0, used=12, by_role={"runnability": 12}, reserve={}, queued=0,
                                              routes=["S4c", "S9:glm"])


def test_queued_items_are_counted_per_pool(tmp_path):
    P = Pipeline(_cfg(tmp_path))
    ids = P.ingest([dict(doi=f"10.1/w{i}") for i in range(3)])
    for iid, reason in zip(ids, ("S5G:queued: pool opus full (4/4)",
                                 "calib teacher run 1 queued: pool opus full (4/4)",
                                 "calib glm run 1 queued: pool deepseek full (2/2)")):
        it = P.store.item(iid)
        it.state.update(stage="S5G", status="waiting", reason=reason)
        it.save()
    usage = pools.usage(P)
    assert usage["opus"]["queued"] == 2 and usage["deepseek"]["queued"] == 1


# ------------------------------------------------------------------ stage integration
def test_s5g_admission_uses_the_pool_and_waits_with_a_pool_reason(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    P.cfg["concurrency"] = _concurrency(opus={"cap": 1, "reserve": {}})
    [b] = P.ingest([{"doi": "10.1/b", "title": "Other"}])
    _launched(P.store.item(b), "S5G", "jb")
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    st = P.store.item(it.item_id).state
    assert st["status"] == "waiting" and "queued: pool opus full (1/1)" in st["reason"] and not fl.calls
    assert pools.usage(P)["opus"]["used"] == 1
    # the running job ends: the next pass admits (the pool lock is the one the stage took)
    write_json(P.store.item(b).p("S5G", "run.json"), {"state": "finished"})
    it = P.store.item(it.item_id)
    it.state.update(status="active")
    it.save()
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    assert len(fl.calls) == 1 and pools.usage(P)["opus"]["used"] == 1


def test_s9_jobs_share_the_pool_across_items(tmp_path):
    P, ids, _, jobs = _env(tmp_path, n_items=2, allow_submit=True)
    # route the student onto the shared opus pool too: one running job of item A holds the only slot
    P.cfg["concurrency"] = {"pools": {"opus": {"cap": 1, "reserve": {}}},
                            "routes": {"S9:glm": "opus", "S9:teacher": "opus", "S9R": "opus"}}
    for iid in ids:
        P.run(only=[iid], stages={"S9"}, poll_calib=True)
    started = [i for i in ids if _has_runs(P, i)]
    assert len(started) == 1
    assert pools.usage(P)["opus"]["used"] == 1
    queued = next(i for i in ids if i not in started)
    assert "queued: pool opus full (1/1)" in P.store.item(queued).state["reason"]
    # the running job ends: the next pass fills the single slot again (with either item), the other stays queued
    _finish(jobs, _runs(P, started[0])[0]["job_name"], reward=0.0, cost=1.0)
    stages_b.watch_tick(P, only=[started[0]])                     # ingest A: its record stops holding the slot
    for iid in ids:
        P.run(only=[iid], stages={"S9"}, poll_calib=True)
    assert pools.usage(P)["opus"]["used"] == 1
    waiting = [i for i in ids if P.store.item(i).state["status"] == "waiting"
               and "queued: pool opus full" in str(P.store.item(i).state.get("reason"))]
    assert len(waiting) == 1                                     # never two jobs on a cap-1 pool


def test_teacher_then_review_share_the_same_opus_slot(tmp_path):
    P, [iid], _, jobs = _env(tmp_path, n_items=1, allow_submit=True)
    P.cfg["concurrency"] = {"pools": {"opus": {"cap": 1, "reserve": {}}},
                            "routes": {"S9:glm": "deepseek", "S9:teacher": "opus", "S9R": "opus"}}
    P.run(only=[iid], stages={"S9"}, poll_calib=True)
    assert _runs(P, iid)[0]["who"] == "glm" and pools.usage(P)["deepseek"]["used"] == 1
    assert pools.usage(P)["opus"]["used"] == 0
    _finish(jobs, _runs(P, iid)[0]["job_name"], reward=0.0, cost=1.0)
    stages_b.watch_tick(P, only=[iid])
    P.run(only=[iid], stages={"S9"}, poll_calib=True)
    assert _runs(P, iid)[-1]["who"] == "teacher"                  # the teacher's run is on the opus pool
    assert pools.usage(P)["opus"]["used"] == 1 and pools.usage(P)["deepseek"]["used"] == 0


def test_ds4_launches_four_students_on_the_unlimited_deepseek_pool(tmp_path):
    P, [iid], counter, jobs = _env(tmp_path, policy="ds4")
    P.cfg["concurrency"] = _concurrency()
    P.cfg["package"].update(agent_hours=8, task_cpus=4, task_memory_mb=8192)
    P.store.item(iid).p("pkg", "task.toml").write_text(
        '[agent]\ntimeout_sec = 28800.0\n[environment]\ncpus = 4\nmemory_mb = 8192\nnetwork_mode = "public"\n')
    P.run()
    runs = _runs(P, iid)
    assert [r["who"] for r in runs] == ["glm"] * 4 and counter.read_text().count("x") == 4
    usage = pools.usage(P)
    assert usage["deepseek"]["used"] == 4 and usage["deepseek"]["by_role"] == {"glm": 4}
    assert usage["opus"]["used"] == 0
    for r in runs:                                     # all four solve it -> easy, no teacher run
        _finish(jobs, r["job_name"], reward=1.0, cost=1.0)
    for _ in range(4):
        stages_b.watch_tick(P, only=[iid])
    assert P.store.item(iid).state["status"] == "dropped" and pools.usage(P)["deepseek"]["used"] == 0


def test_ds4_teacher_runs_wait_on_the_opus_cap(tmp_path):
    P, [iid], counter, jobs = _env(tmp_path, policy="ds4")
    P.cfg["concurrency"] = _concurrency(opus={"cap": 1, "reserve": {"teacher": 1}})
    P.cfg["package"].update(agent_hours=8, task_cpus=4, task_memory_mb=8192)
    P.store.item(iid).p("pkg", "task.toml").write_text(
        '[agent]\ntimeout_sec = 28800.0\n[environment]\ncpus = 4\nmemory_mb = 8192\nnetwork_mode = "public"\n')
    P.run()
    for r in _runs(P, iid):
        _finish(jobs, r["job_name"], reward=0.0, cost=1.0)       # nobody solved it -> two teacher runs
    for _ in range(4):
        stages_b.watch_tick(P, only=[iid])
    runs = _runs(P, iid)
    assert [r["who"] for r in runs] == ["glm"] * 4 + ["teacher"]          # cap 1 admits one of the two
    assert pools.usage(P)["opus"]["used"] == 1
    assert "awaiting 1 run" in P.store.item(iid).state["reason"]
    _finish(jobs, runs[-1]["job_name"], reward=0.0, cost=1.0)
    for _ in range(3):
        stages_b.watch_tick(P, only=[iid])
    assert [r["who"] for r in _runs(P, iid)] == ["glm"] * 4 + ["teacher"] * 2


def test_status_cli_and_daily_report_print_pool_usage(tmp_path, capsys):
    from tbsgen import cli
    from tbsgen.report import daily_report
    root = tmp_path / "run"
    root.mkdir(parents=True)
    cfgp = tmp_path / "config.toml"
    cfgp.write_text("[concurrency.pools.opus]\ncap = 4\nreserve = { teacher = 1, review = 1 }\n")
    P = Pipeline(load_config(cfgp, {"run": {"root": str(root)}}))
    [iid] = P.ingest([dict(doi="10.1/s")])
    _launched(P.store.item(iid), "S5G", "a0")
    st = P.status()
    assert st["pools"]["opus"]["used"] == 1 and st["pools"]["opus"]["cap"] == 4
    cli.main(["status", "--run", str(root), "--config", str(cfgp)])
    out = json.loads(capsys.readouterr().out)
    assert out["pools"]["opus"]["used"] == 1 and out["pools"]["opus"]["by_role"] == {"authoring": 1}
    rep = daily_report(P).read_text()
    assert "并发池" in rep and "| opus | 1/4 | authoring 1 | review 1, teacher 1 | 0 |" in rep


# ------------------------------------------------------------------ live overrides
def _write(root, text):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    p = root / livecaps.FILE_NAME
    p.write_text(text)
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    return p


def test_livecaps_parses_and_validates_pool_overrides():
    assert livecaps.parse('[concurrency.pools.opus]\ncap = 8\nreserve = { teacher = 2 }\n') == {
        "concurrency": {"pools": {"opus": {"cap": 8, "reserve": {"teacher": 2}}}}}
    for bad in ("[concurrency.pools]\nopus = 3\n",                     # a pool must be a table
                "[concurrency.pools.opus]\ncap = -1\n",
                "[concurrency.pools.opus]\ncap = 1000\n",
                "[concurrency.pools.opus]\ncap = true\n",
                "[concurrency.pools.opus]\nslug = 1\n",
                "[concurrency.pools.opus]\nreserve = 2\n",
                "[concurrency]\nfoo = 1\n",
                "[concurrency.routes]\nS5G = 'opus'\n"):                # routes are config.toml's business
        with pytest.raises(ValueError):
            livecaps.parse(bad)


def test_live_override_widens_the_pool_without_stopping_running_jobs(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    P.cfg["concurrency"] = _concurrency(opus={"cap": 1, "reserve": {}})
    caps = livecaps.LiveCaps(P.cfg, P.store.root, P.store.event)
    [b] = P.ingest([{"doi": "10.1/b", "title": "Other"}])
    itb = P.store.item(b)
    _launched(itb, "S5G", "jb")
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    assert "queued: pool opus full (1/1)" in P.store.item(it.item_id).state["reason"] and not fl.calls
    # night profile: one number changes, the next item of the same pass is admitted
    _write(P.store.root, "[concurrency.pools.opus]\ncap = 2\n")
    assert caps.apply() is not None and pools.config(P.cfg)["pools"]["opus"]["cap"] == 2
    it = P.store.item(it.item_id)
    it.state.update(status="active")
    it.save()
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    assert len(fl.calls) == 1
    # back to the day profile: both jobs keep running, nothing is cancelled
    _write(P.store.root, "[concurrency.pools.opus]\ncap = 1\n")
    caps.apply()
    assert read_json(itb.p("S5G", "run.json"))["state"] == "launched"
    assert pools.usage(P)["opus"]["used"] == 2


def test_live_override_reserve_merges_and_removal_restores(tmp_path):
    cfg = _cfg(tmp_path)
    caps = livecaps.LiveCaps(cfg, tmp_path / "run")
    assert caps.apply() is None
    _write(tmp_path / "run", "[concurrency.pools.opus]\nreserve = { teacher = 2 }\n")
    assert caps.apply() is not None
    assert pools.config(cfg)["pools"]["opus"]["reserve"] == {"teacher": 2, "review": 1}   # merged
    assert pools.config(cfg)["pools"]["opus"]["cap"] == 4
    (tmp_path / "run" / livecaps.FILE_NAME).unlink()
    assert caps.apply() is not None
    assert pools.config(cfg)["pools"]["opus"]["reserve"] == {"teacher": 1, "review": 1}


def test_pool_override_is_rejected_without_a_concurrency_section(tmp_path):
    cfg = load_config(None, {"run": {"root": str(tmp_path / "run")}})
    events = []
    caps = livecaps.LiveCaps(cfg, tmp_path / "run", lambda kind, **d: events.append((kind, d)))
    _write(tmp_path / "run", "[concurrency.pools.opus]\ncap = 2\n")
    assert caps.apply() is None and "concurrency" not in cfg
    assert events[-1][1]["status"] == "rejected"


def test_old_live_keys_still_work(tmp_path):
    cfg = load_config(None, {"run": {"root": str(tmp_path / "run")}})
    cfg["code"]["max_concurrent_agent_jobs"] = 4
    caps = livecaps.LiveCaps(cfg, tmp_path / "run")
    _write(tmp_path / "run", "[code]\nmax_concurrent_agent_jobs = 8\n[calib]\nmax_concurrent_jobs = 3\n")
    assert caps.apply() is not None
    assert cfg["code"]["max_concurrent_agent_jobs"] == 8 and cfg["calib"]["max_concurrent_jobs"] == 3


# ------------------------------------------------------------------ backward compatibility
def test_old_code_cap_still_decides_when_the_section_is_absent(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    assert not pools.enabled(P.cfg)
    P.cfg["code"]["max_concurrent_agent_jobs"] = 1
    [b] = P.ingest([{"doi": "10.1/b", "title": "Other"}])
    _launched(P.store.item(b), "S5G", "jb")
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    assert "agent slots full (1/1)" in P.store.item(it.item_id).state["reason"] and not fl.calls
    assert "pools" not in P.status()


def test_old_calib_role_caps_still_decide_when_the_section_is_absent(tmp_path):
    P = Pipeline(load_config(None, {"run": {"root": str(tmp_path / "run")},
                                    "calib": {"max_concurrent_jobs_by_who": {"teacher": 1}}}))
    ids = P.ingest([dict(doi="10.1/c")])
    _calib_run(P.store.item(ids[0]), "S9", "t1", "teacher")
    assert "teacher 1/1" in (stages_b._slots_full(P, who="teacher") or "")
    assert stages_b._slots_full(P, who="review") is None
    assert P.status()["reasons"] and "pools" not in P.status()


def test_both_configured_logs_one_warning_and_the_pool_wins(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    P.cfg["code"]["max_concurrent_agent_jobs"] = 1                    # replaced by [concurrency]
    P.cfg["concurrency"] = _concurrency(opus={"cap": 2, "reserve": {}})
    [b, c] = P.ingest([{"doi": "10.1/b", "title": "Other"}, {"doi": "10.1/c", "title": "Third"}])
    _launched(P.store.item(b), "S5G", "jb")
    # the old cap of 1 would block this admission; the pool of 2 does not
    assert stages_a._agent_admission(P, P.store.item(c), "S5G") is None
    events = [e for e in P.store.events() if e["kind"] == "concurrency_legacy_caps_ignored"]
    assert len(events) == 1 and "code.max_concurrent_agent_jobs" in events[0]["keys"]


def test_agent_job_caps_are_ignored_when_the_section_is_present(tmp_path):
    P = Pipeline(_cfg(tmp_path, opus={"cap": 2, "reserve": {}}))
    P.cfg["code"]["agent_job_caps"] = {"S4c": 1}
    ids = P.ingest([dict(doi=f"10.1/k{i}") for i in range(3)])
    for i in range(2):
        _launched(P.store.item(ids[i]), "S4c", f"u{i}")
    # S4c has its own pool (unlimited here); the old per-stage cap of 1 no longer counts
    assert stages_a._agent_admission(P, P.store.item(ids[2]), "S4c") is None
    _launched(P.store.item(ids[2]), "S5G", "a2")
    assert pools.usage(P)["opus"]["used"] == 1


# ------------------------------------------------------------------ multi-process
@pytest.mark.parametrize("procs,rounds,cap", [(6, 15, 4), (5, 3, 1)])
def test_multi_process_admission_never_exceeds_the_cap(tmp_path, procs, rounds, cap):
    root = tmp_path / "run"
    Store(root)                                                 # creates items/
    cfg = {"run": {"root": str(root)}, "concurrency": {"pools": {"opus": {"cap": cap, "reserve": {}}}}}

    def child(idx):
        P = SimpleNamespace(cfg=load_config(None, cfg), store=Store(root))
        it = P.store.item(f"w{idx}")
        for _ in range(rounds):
            with pools.hold(P, ["S5G"]):
                if pools.admit(P, "S5G", own_item=it.item_id) is None:
                    write_json(it.p("S5G", "run.json"), {"state": "launched", "job_name": f"j{idx}"})
                    used = pools.usage(P)["opus"]["used"]    # read under the same lock, after the record landed
                    with open(root / "seen.jsonl", "a") as fh:
                        fh.write(json.dumps(dict(pid=os.getpid(), used=used)) + "\n")
            time.sleep(0.003)
            write_json(it.p("S5G", "run.json"), {"state": "finished"})
            time.sleep(0.003)

    ctx = mp.get_context("fork")
    jobs = [ctx.Process(target=child, args=(i,)) for i in range(procs)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join(120)
        assert j.exitcode == 0
    seen = [json.loads(x) for x in (root / "seen.jsonl").read_text().splitlines() if x.strip()]
    assert seen and max(s["used"] for s in seen) <= cap              # the cap was never exceeded
    assert min(s["used"] for s in seen) >= 1                         # the occupancy check saw its own job
    assert len({s["pid"] for s in seen}) >= min(procs, 2)             # workers really did race for the pool
    P = SimpleNamespace(cfg=load_config(None, cfg), store=Store(root))
    assert pools.usage(P)["opus"]["used"] == 0


def test_multi_process_reserve_is_honoured_under_the_lock(tmp_path):
    """With cap 2 and a teacher reserve of 1, two racing authoring workers can never both take both slots."""
    root = tmp_path / "run"
    Store(root)
    cfg = {"run": {"root": str(root)},
           "concurrency": {"pools": {"opus": {"cap": 2, "reserve": {"teacher": 1}}}}}

    def child(idx):
        P = SimpleNamespace(cfg=load_config(None, cfg), store=Store(root))
        it = P.store.item(f"a{idx}")
        with pools.hold(P, ["S5G"]):
            if pools.admit(P, "S5G", own_item=it.item_id) is None:
                write_json(it.p("S5G", "run.json"), {"state": "launched", "job_name": f"a{idx}"})
        time.sleep(0.02)

    ctx = mp.get_context("fork")
    jobs = [ctx.Process(target=child, args=(i,)) for i in range(3)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join(60)
        assert j.exitcode == 0
    P = SimpleNamespace(cfg=load_config(None, cfg), store=Store(root))
    usage = pools.usage(P)["opus"]
    assert usage["used"] == 1                                        # shared slots = cap - reserve = 1
    assert usage["by_role"] == {"authoring": 1}


def test_ds4_reschedule_checks_only_the_planned_route_pool(tmp_path, monkeypatch):
    """A ds4 item with runs still out whose plan needs another DeepSeek student is woken while the Opus pool is
    full: only the pool of the planned route (S9:glm -> deepseek) is consulted."""
    P, [iid], _, _ = _env(tmp_path, policy="ds4")
    P.cfg["concurrency"] = _concurrency()
    it = P.store.item(iid)
    it.state.update(stage="S9", status="waiting")
    it.save()
    from tbsgen import calib
    monkeypatch.setattr(calib, "pending_launcher", lambda r: True)
    monkeypatch.setattr(calib, "preflight_wait", lambda cfg, r: None)
    monkeypatch.setattr(stages_b, "_job_runs", lambda cfg, it, st: [dict(who="glm", state="launched",
                                                                         launch_attempted=True)])
    asked = []
    monkeypatch.setattr(calib, "ds4_plan", lambda runs, cfg: ("run", "glm", 1))
    monkeypatch.setattr(pools, "any_full", lambda P: "pool opus full (4/4)")
    real_admit = pools.admit
    monkeypatch.setattr(pools, "admit", lambda P, kind, own_job=None, **k: asked.append(kind) or (
        "pool opus full" if kind.startswith("S9:teacher") or kind == "S9R" else real_admit(P, kind, own_job, **k)))
    P.cfg["calib"]["allow_submit"] = True
    assert stages_b.reschedulable(P.cfg, it, P) is True and asked == ["S9:glm"]
    monkeypatch.setattr(calib, "ds4_plan", lambda runs, cfg: ("run", "teacher", 1))
    assert stages_b.reschedulable(P.cfg, it, P) is False and asked[-1] == "S9:teacher"


def test_live_override_works_when_pools_come_from_the_template(tmp_path):
    """[concurrency] with routes only (pools from the template): limits.override.toml can still change a pool, and
    a cap-only override keeps the template reserves."""
    cfg = load_config(None, {"run": {"root": str(tmp_path / "run")}, "concurrency": {"routes": dict(ROUTES)}})
    assert pools.config(cfg)["pools"]["opus"] == {"cap": 4, "reserve": {"teacher": 1, "review": 1}}
    events = []
    caps = livecaps.LiveCaps(cfg, tmp_path / "run", lambda kind, **d: events.append((kind, d)))
    caps.apply()
    _write(tmp_path / "run", "[concurrency.pools.opus]\ncap = 6\n")
    assert caps.apply() is not None, events[-1]
    assert pools.config(cfg)["pools"]["opus"] == {"cap": 6, "reserve": {"teacher": 1, "review": 1}}
