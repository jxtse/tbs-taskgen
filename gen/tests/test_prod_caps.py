"""Production throttles: per-paper authoring USD cap (budget.item_usd_cap), papers admitted to S4c / S5G per
day (code.daily_new_*), concurrent agent jobs (code.max_concurrent_agent_jobs).  No network, fake launcher."""
import json
from pathlib import Path

import pytest

from tbsgen.budget import BudgetStop, Ledger, item_usd_left
from tbsgen.config import load_config
from tbsgen.state import read_json

from test_codeagent import _agent_item
from test_difficulty import _files


def test_item_usd_cap_in_the_ledger(tmp_path):
    from tbsgen.config import load_config
    cfg = load_config(None, {"run": {"root": str(tmp_path)}, "budget": {"daily_usd_total": 100.0, "item_usd_cap": 10.0}})
    L = Ledger(tmp_path / "ledger.sqlite", cfg)
    c = L.reserve("m", "S5G", "a", True, est_usd=6.0)
    L.settle(c, 7.0)
    assert item_usd_left(L, cfg, "a") == pytest.approx(3.0)
    L.reserve("m", "S9", "a", True, est_usd=30.0)                # calibration is not an authoring stage
    assert item_usd_left(L, cfg, "a") == pytest.approx(3.0)
    with pytest.raises(BudgetStop) as e:
        L.reserve("m", "S6C", "a", True, est_usd=4.0)
    assert e.value.reason == "item_usd"
    L.reserve("m", "S6C", "b", True, est_usd=4.0)               # another paper is unaffected


def test_s5g_job_budget_clamped_to_the_paper_cap(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    P.cfg["budget"]["item_usd_cap"] = 10.0
    c = P.ledger.reserve("claude-opus-5-5", "S4c", it.item_id, True, est_usd=2.0)
    P.ledger.settle(c, 2.5)
    P.run(max_steps=1, until="S5G")
    rec = read_json(it.p("S5G", "run.json"))
    conf = json.loads(open(rec["config"]).read())
    assert conf["agents"][0]["kwargs"]["max_budget_usd"] == "7.50"      # 10 - 2.5 (authoring_max_usd is 20)


def test_s5g_dropped_when_the_paper_cap_is_used_up(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    P.cfg["budget"]["item_usd_cap"] = 10.0
    c = P.ledger.reserve("claude-opus-5-5", "S4c", it.item_id, True, est_usd=9.5)
    P.ledger.settle(c, 9.5)
    P.run(max_steps=1, until="S5G")
    st = P.store.item(it.item_id).state
    assert st["status"] == "dropped" and st["reason"] == "s5g_budget_exhausted" and not fl.calls


def test_daily_new_authoring_and_concurrency(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    [b] = P.ingest([{"doi": "10.1/b", "title": "Other"}])
    itb = P.store.item(b)
    itb.p("fulltext.txt").write_text("paper")
    from tbsgen.state import write_json
    write_json(itb.p("S3c_code.json"), {"ok": True, "pin": "p", "remote_dir": "/r/y"})
    itb.state["stage"] = "S5G"
    itb.save()
    P.cfg["code"]["daily_new_authoring"] = 1
    P.run(max_steps=4, until="S5G")
    sa, sb = P.store.item(it.item_id).state, P.store.item(b).state
    admitted = [x for x in (sa, sb) if x["stage"] == "S6A_run"]
    paused = [x for x in (sa, sb) if x["status"] == "paused"]
    assert len(admitted) == 1 and len(paused) == 1 and paused[0]["reason"].startswith("budget:daily_s5g_papers")
    assert len(fl.calls) == 1
    # the admitted paper's second job (re-authoring) is not counted again
    a_id = admitted[0]["item_id"]
    ita = P.store.item(a_id)
    ita.state.update(stage="S5G", status="active", S5G_rerun=True)
    ita.save()
    P.run(max_steps=1, only=[a_id], until="S5G")
    assert len(fl.calls) == 2
    # concurrency: a running job elsewhere blocks a new one (item waits, no launch)
    P.cfg["code"]["daily_new_authoring"] = None
    P.cfg["code"]["max_concurrent_agent_jobs"] = 1
    other = paused[0]["item_id"]
    write_json(ita.p("S5G", "run.json"), dict(read_json(ita.p("S5G", "run.json")), state="launched"))
    ito = P.store.item(other)
    ito.state.update(status="active")
    ito.save()
    P.run(max_steps=1, only=[other], until="S5G")
    so = P.store.item(other).state
    assert so["status"] == "waiting" and "agent slots full" in so["reason"] and len(fl.calls) == 2


def test_reservation_is_the_job_allowance_and_admission_only_on_launch(tmp_path, monkeypatch):
    """With a paper cap the ledger reserves the whole job allowance (an unknown final cost cannot under-count), a
    resumed intent reuses that amount, and a paper is counted for the day only once its job really started."""
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    P.cfg["budget"]["item_usd_cap"] = 10.0
    P.cfg["code"]["daily_new_authoring"] = 1
    from tbsgen import codeagent
    import subprocess as sp
    monkeypatch.setattr(codeagent.subprocess, "run", lambda args, **kw: sp.CompletedProcess(args, 1, "", "no server running"))
    P.run(max_steps=1, until="S5G")
    st = P.store.item(it.item_id).state
    assert st["status"] == "paused" and st["reason"] == "code:S5G:launch_failed"
    assert not (P.store.root / "s5g-admissions.jsonl").read_text().strip()  # tmux failed: admission withdrawn
    with P.ledger._db() as db:
        rows = db.execute("SELECT est_usd, usd, status FROM calls WHERE item=? AND stage='S5G'", (it.item_id,)).fetchall()
    assert rows == [(10.0, 0.0, "error")]                        # reserved at the allowance, released at 0
    monkeypatch.setattr(codeagent.subprocess, "run", fl)
    P.resume(("code:",))
    P.run(max_steps=1, until="S5G")
    rec = read_json(it.p("S5G", "run.json"))
    assert rec["state"] == "launched" and rec["est_usd"] == 10.0
    assert len((P.store.root / "s5g-admissions.jsonl").read_text().splitlines()) == 1


def test_intent_holds_no_slot_and_resumed_intent_is_readmitted(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    [b] = P.ingest([{"doi": "10.1/b", "title": "Other"}])
    itb = P.store.item(b)
    itb.p("fulltext.txt").write_text("paper")
    from tbsgen.state import write_json
    write_json(itb.p("S3c_code.json"), {"ok": True, "pin": "p", "remote_dir": "/r/y"})
    itb.state["stage"] = "S5G"
    itb.save()
    # item A: budget stop at reservation -> intent left behind
    P.cfg["budget"]["daily_usd_per_model"] = {"claude-opus-5-5": 1.0}
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    assert read_json(it.p("S5G", "run.json"))["state"] == "intent"
    assert P.store.item(it.item_id).state["reason"].startswith("budget:")
    # the intent holds no slot: B starts with max_concurrent_agent_jobs = 1
    P.cfg["budget"]["daily_usd_per_model"] = {}
    P.cfg["code"]["max_concurrent_agent_jobs"] = 1
    P.cfg["code"]["daily_new_authoring"] = 1
    P.stopped_models.clear()
    P.run(max_steps=1, only=[b], until="S5G")
    assert read_json(itb.p("S5G", "run.json"))["state"] == "launched"
    # A resumed: its intent goes through admission again -> daily cap (1) reached by B
    P.resume(("budget:",))
    P.cfg["code"]["max_concurrent_agent_jobs"] = None
    P.run(max_steps=1, only=[it.item_id], until="S5G")
    st = P.store.item(it.item_id).state
    assert st["status"] == "paused" and st["reason"].startswith("budget:daily_s5g_papers"), st
    assert len(fl.calls) == 1


def test_admission_backfilled_after_a_crash(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    P.cfg["code"]["daily_new_authoring"] = 5
    P.run(max_steps=1, until="S5G")
    (P.store.root / "s5g-admissions.jsonl").unlink()               # lost: crash after "launched"
    P.run(max_steps=1, until="S5G")                                # the launched branch re-records it
    rows = (P.store.root / "s5g-admissions.jsonl").read_text().splitlines()
    assert len(rows) == 1 and it.item_id in rows[0]


def test_reserved_without_launch_rechecks_admission_and_admit_uses_launch_day(tmp_path, monkeypatch):
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    P.cfg["code"]["daily_new_authoring"] = 1
    from tbsgen import stages_a
    # another paper already took today's slot
    (P.store.root / "s5g-admissions.jsonl").write_text(json.dumps(dict(day=stages_a._cst_day(), item="x")) + "\n")
    from tbsgen.state import write_json
    (it.p("S5G")).mkdir(parents=True, exist_ok=True)
    write_json(it.p("S5G", "job.json"), {"job_name": "J", "jobs_dir": str(tmp_path), "agents": [{"model_name": "m"}]})
    write_json(it.p("S5G", "run.json"), dict(job_name="J", state="reserved", config=str(it.p("S5G", "job.json")),
                                             job_dir=str(tmp_path / "J"), kind="S5G", est_usd=1.0))
    P.run(max_steps=1, until="S5G")                 # crash before the launch, resumed: admission checked again
    st = P.store.item(it.item_id).state
    assert st["status"] == "paused" and st["reason"].startswith("budget:daily_s5g_papers") and not fl.calls
    # a job launched yesterday whose admission line was lost is recorded on yesterday's date
    rec = read_json(it.p("S5G", "run.json"))
    rec.update(state="launched", launch_attempted=__import__("time").time() - 86400)
    write_json(it.p("S5G", "run.json"), rec)
    with stages_a._agent_slot_lock(P):
        stages_a._agent_admit(P, P.store.item(it.item_id), "S5G")
    rows = [json.loads(x) for x in (P.store.root / "s5g-admissions.jsonl").read_text().splitlines()]
    assert rows[-1]["item"] == it.item_id and rows[-1]["day"] != stages_a._cst_day()


def _fail_launch(P, it, monkeypatch, fl, log_text, exit_code="3"):
    import subprocess as sp
    from tbsgen import codeagent
    P.cfg["calib"]["preflight_retry_s"] = 0         # a relay refusal waits 0 s here: the next run relaunches
    monkeypatch.setattr(codeagent.subprocess, "run", lambda args, **kw: sp.CompletedProcess(args, 0, "", ""))
    P.run(max_steps=1, until="S5G")                 # tmux started; the launcher then ends without a Harbor job
    rec = read_json(it.p("S5G", "run.json"))
    assert rec["state"] == "launched" and Path(rec["log"]).name.startswith(rec["job_name"])
    Path(rec["log"]).write_text(log_text)
    Path(rec["log"] + ".exit").write_text(exit_code)
    monkeypatch.setattr(codeagent.subprocess, "run", fl)
    P.run(max_steps=1, until="S5G")                 # poll -> launcher_failed -> infra retry / relay wait
    st = P.store.item(it.item_id).state
    assert st["stage"] == "S5G" and (st["status"] == "active" or st["reason"].startswith("relay_down")), st
    P.run(max_steps=1, until="S5G")                 # next job: the failed one is charged first
    return rec, read_json(it.p("S5G", "spent.json"))


def test_launcher_failed_at_relay_preflight_is_not_charged(tmp_path, monkeypatch):
    """The relay preflight refused (explicit evidence in the job's own log, exit 3): no model ran, so the
    per-paper / per-round allowance (spent.json) is not charged the job's whole max_usd."""
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    rec, spent = _fail_launch(P, it, monkeypatch, fl, "x: started on h\nrelay preflight try 6 http=503; retry in 30 s\n"
                              "relay preflight http=503\n2026 J: harbor exit 3\n")
    assert spent[rec["job_name"]]["usd"] == 0.0, spent
    assert read_json(it.p("S5G", "run.json"))["job_name"] != rec["job_name"]     # retried with the full allowance
    with P.ledger._db() as db:
        row = db.execute("SELECT usd, status FROM calls WHERE id=?", (rec["ledger_call"],)).fetchone()
    assert row == (0.0, "error")


def test_launcher_failed_without_preflight_evidence_stays_conservative(tmp_path, monkeypatch):
    """No config.json copied back but no pre-start evidence (e.g. the copy-back failed after a real run): the job
    is charged its whole allowance as before."""
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S5G")
    rec, spent = _fail_launch(P, it, monkeypatch, fl, "relay preflight http=200\nrsync failed\nJ: harbor exit 1\n", "1")
    assert spent[rec["job_name"]]["usd"] == float(rec["budget"]["max_usd"]) > 0, spent
    # the whole allowance is used up: the paper is not re-authored on an unknown spend
    assert P.store.item(it.item_id).state["reason"] == "s5g_budget_exhausted"


# ------------------------------------------------------------------ relay preflight refusals are no attempts
_S4C_OK = {"runnability.json": json.dumps({"runnable": True, "reason": "ok", "language": "Python", "seconds": 3,
                                          "entry": "python -m x"}),
           "HOWTO.md": "pip install .", "runs/0.json": json.dumps({"cmd": "python -m x", "rc": 0, "seconds": 3,
                                                                   "log": "runs/0.log"}), "runs/0.log": "ok"}
REFUSED = "x: started on h\nrelay preflight try 6 http=400; retry in 30 s\nrelay preflight http=400\n2026 J: harbor exit 3\n"


def _refuse_once(P, it, monkeypatch, fl, kind="S5G"):
    """One job of `kind` that the model relay refused at its preflight (launcher log + exit 3, no Harbor job)."""
    import subprocess as sp
    from tbsgen import codeagent
    monkeypatch.setattr(codeagent.subprocess, "run", lambda args, **kw: sp.CompletedProcess(args, 0, "", ""))
    P.run(max_steps=1, until=kind)                  # launched (tmux ok); the launcher then exits 3 at the preflight
    rec = read_json(it.p(kind, "run.json"))
    assert rec["state"] == "launched", rec
    Path(rec["log"]).write_text(REFUSED)
    Path(rec["log"] + ".exit").write_text("3")
    monkeypatch.setattr(codeagent.subprocess, "run", fl)
    P.run(max_steps=1, until=kind)                  # poll: refused -> waits, nothing counted
    return rec


@pytest.mark.parametrize("kind", ["S4c", "S5G"])
def test_relay_refusals_never_drop_a_paper_or_use_its_quota(tmp_path, monkeypatch, kind):
    """2026-11-19: the relay answered 400 for 75 minutes; every S4c / S5G job was refused at the preflight, the
    two infra retries ran out and 14 papers were dropped (code_runnability_agent_failed / s5g_missing_files) and
    used up the day's S4c admissions.  A refused job ran nothing: the paper waits and retries, without an infra
    retry, an authoring_max_jobs job, a daily admission or spent time."""
    files = _S4C_OK if kind == "S4c" else _files(design=None)
    P, it, fl = _agent_item(tmp_path, monkeypatch, files, stage=kind)
    monkeypatch.setattr("tbsgen.stages_a.validate_spec", lambda s, c: [])
    P.cfg["code"]["daily_new_runnability" if kind == "S4c" else "daily_new_authoring"] = 1
    P.cfg["calib"]["preflight_retry_s"] = 3600
    rec = _refuse_once(P, it, monkeypatch, fl, kind)
    st = P.store.item(it.item_id).state
    assert st["status"] == "waiting" and st["reason"].startswith("relay_down"), st
    assert not (P.store.root / f"{kind.lower()}-admissions.jsonl").read_text().strip()   # admission withdrawn
    P.run(max_steps=1, until=kind)                  # still inside preflight_retry_s: no new job
    assert read_json(it.p(kind, "run.json"))["job_name"] == rec["job_name"] and len(fl.calls) == 0
    P.cfg["calib"]["preflight_retry_s"] = 0
    for _ in range(4):                              # more refusals than any retry budget
        _refuse_once(P, it, monkeypatch, fl, kind)
    st = P.store.item(it.item_id).state
    assert st["status"] == "waiting" and st["reason"].startswith("relay_down"), st
    a = st["attempts"]
    assert a.get(f"{kind}:infra", 0) == 0 and a[f"{kind}:job"] == len(st["agent_nostart"][kind]) == 5
    spent = read_json(it.p(kind, "spent.json"))
    assert all(c == dict(usd=0.0, sec=0.0) for c in spent.values()) and len(spent) == 4
    P.run(max_steps=1, until=kind)                  # relay back: a real job is launched ...
    P.run(max_steps=1, until=kind)                  # ... and collected: the paper moves on
    st = P.store.item(it.item_id).state
    assert st["stage"] != kind and st["status"] == "active", (st.get("reason"), st["history"][-1])
    assert len(fl.calls) == 1
    rows = (P.store.root / f"{kind.lower()}-admissions.jsonl").read_text().splitlines()
    assert len(rows) == 1 and it.item_id in rows[0]   # admitted once, by the job that really ran


def test_relay_refusal_keeps_its_paper_out_of_a_full_day(tmp_path, monkeypatch):
    """A refused paper gives its daily slot back; when another paper took the slot meanwhile, it waits for the
    next day like any other (budget:daily_*) instead of starting past the cap."""
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S4c")
    P.cfg["code"]["daily_new_runnability"] = 1
    P.cfg["calib"]["preflight_retry_s"] = 0
    _refuse_once(P, it, monkeypatch, fl, "S4c")
    from tbsgen import stages_a
    (P.store.root / "s4c-admissions.jsonl").write_text(json.dumps(dict(day=stages_a._cst_day(), item="other")) + "\n")
    P.run(max_steps=1, until="S4c")
    st = P.store.item(it.item_id).state
    assert st["status"] == "paused" and st["reason"].startswith("budget:daily_s4c_papers"), st
    assert not fl.calls


def test_non_preflight_launcher_failure_still_uses_infra_retries(tmp_path, monkeypatch):
    """Only the explicit relay refusal is exempt: a launcher that failed otherwise (no preflight line) is still an
    infra failure, charged conservatively (PR #37), and the paper is dropped as before (by the infra retries or the
    exhausted allowance, whichever comes first) -- never parked in relay_down."""
    P, it, fl = _agent_item(tmp_path, monkeypatch, _files(design=None), stage="S4c")
    import subprocess as sp
    from tbsgen import codeagent
    for _ in range(2):
        monkeypatch.setattr(codeagent.subprocess, "run", lambda args, **kw: sp.CompletedProcess(args, 0, "", ""))
        P.run(max_steps=1, until="S4c")
        rec = read_json(it.p("S4c", "run.json"))
        Path(rec["log"]).write_text("rsync task failed\n")
        Path(rec["log"] + ".exit").write_text("4")
        monkeypatch.setattr(codeagent.subprocess, "run", fl)
        P.run(max_steps=1, until="S4c")
    st = P.store.item(it.item_id).state
    assert st["status"] == "dropped" and st["reason"] in ("code_runnability_agent_failed", "s4c_budget_exhausted"), st
    assert not st.get("agent_nostart")


def test_relay_refusal_accounting_survives_a_crash_mid_way(tmp_path, monkeypatch):
    """Codex r1: a crash after poll_agent wrote finished/launcher_failed, or after preflight_refused was persisted
    but before the admission was withdrawn, must be completed on resume -- never counted as an infra failure."""
    import subprocess as sp
    from tbsgen import codeagent, stages_a
    P, it, fl = _agent_item(tmp_path, monkeypatch, _S4C_OK, stage="S4c")
    P.cfg["code"]["daily_new_runnability"] = 1
    P.cfg["calib"]["preflight_retry_s"] = 3600
    monkeypatch.setattr(codeagent.subprocess, "run", lambda args, **kw: sp.CompletedProcess(args, 0, "", ""))
    P.run(max_steps=1, until="S4c")
    rec = read_json(it.p("S4c", "run.json"))
    Path(rec["log"]).write_text(REFUSED)
    Path(rec["log"] + ".exit").write_text("3")
    # crash right after poll_agent persisted the finished record (before any refusal accounting)
    real = stages_a._account_refusal
    monkeypatch.setattr(stages_a, "_account_refusal", lambda *a, **k: (_ for _ in ()).throw(SystemExit("crash")))
    with pytest.raises(SystemExit):
        P.run(max_steps=1, until="S4c")
    assert read_json(it.p("S4c", "run.json"))["state"] == "finished"
    monkeypatch.setattr(stages_a, "_account_refusal", real)
    it2 = P.store.item(it.item_id)
    it2.state["status"] = "active"                  # what the driver sees after the crash: the item is stepped again
    it2.save()
    monkeypatch.setattr(codeagent.subprocess, "run", fl)
    P.run(max_steps=1, until="S4c")
    st = P.store.item(it.item_id).state
    assert st["status"] == "waiting" and st["reason"].startswith("relay_down"), st
    assert st["attempts"].get("S4c:infra", 0) == 0 and not fl.calls
    assert not (P.store.root / "s4c-admissions.jsonl").read_text().strip()


def test_tmux_failure_then_refusal_gives_the_daily_slot_back(tmp_path, monkeypatch):
    """Codex r1: a first job tmux never started (not_started) and a second one the relay refused: no job of the
    paper ran, so it holds no daily admission."""
    import subprocess as sp
    from tbsgen import codeagent
    P, it, fl = _agent_item(tmp_path, monkeypatch, _S4C_OK, stage="S4c")
    P.cfg["code"]["daily_new_runnability"] = 1
    P.cfg["calib"]["preflight_retry_s"] = 3600
    monkeypatch.setattr(codeagent.subprocess, "run", lambda args, **kw: sp.CompletedProcess(args, 1, "", "no server running"))
    P.run(max_steps=1, until="S4c")
    assert read_json(it.p("S4c", "run.json"))["state"] == "launch_failed"
    from tbsgen.cli import main
    it2 = P.store.item(it.item_id)
    it2.state.update(status="active")
    it2.save()
    _refuse_once(P, it, monkeypatch, fl, "S4c")
    st = P.store.item(it.item_id).state
    assert st["reason"].startswith("relay_down") and len(st["agent_nostart"]["S4c"]) == 2, st
    assert not (P.store.root / "s4c-admissions.jsonl").read_text().strip()


def test_refused_reservations_do_not_use_up_call_caps(tmp_path):
    """Codex r1/r2: relay-refused reservations (cost_kind relay_refused: no Harbor job) are no calls for
    run_calls_per_model / daily_calls_per_model / max_calls_per_item; other not_launched settlements still count."""
    from tbsgen.budget import BudgetStop, Ledger
    from tbsgen.config import load_config
    cfg = load_config(None, {"budget": {"run_calls_per_model": {"m": 1}, "daily_calls_per_model": {"m": 1},
                                        "max_calls_per_item": 1, "daily_usd_total": 100.0}})
    L = Ledger(tmp_path / "l.sqlite", cfg)
    c = L.reserve("m", "S9R", "i", True, est_usd=1.0)
    L.settle(c, 0.0, status="error", kind="relay_refused", note="relay preflight refused")
    c2 = L.reserve("m", "S9R", "i", True, est_usd=1.0)          # not blocked by the refused one
    L.settle(c2, 0.0, status="error", kind="not_launched", note="launcher exit 4")
    with pytest.raises(BudgetStop):                              # any other not_launched still counts (Codex r2:
        L.reserve("m", "S9R", "i", True, est_usd=1.0)            # Harbor may have created and run that job)


def test_crash_between_numbering_and_launch_keeps_the_admission(tmp_path, monkeypatch):
    """Codex r2: a job number with no never-started evidence (crash after it.bump, before the intent) counts as a
    started job, so a later refusal does not hand the paper's daily slot back (conservative side of the cap)."""
    P, it, fl = _agent_item(tmp_path, monkeypatch, _S4C_OK, stage="S4c")
    P.cfg["code"]["daily_new_runnability"] = 1
    P.cfg["calib"]["preflight_retry_s"] = 3600
    it.bump("S4c:job")                              # number 1 handed out, then the process died
    _refuse_once(P, it, monkeypatch, fl, "S4c")     # number 2 refused by the relay
    st = P.store.item(it.item_id).state
    assert st["reason"].startswith("relay_down") and st["attempts"]["S4c:job"] == 2, st
    assert it.item_id in (P.store.root / "s4c-admissions.jsonl").read_text()


def test_daily_total_exempt_models(tmp_path):
    """budget.daily_total_exempt_models: an exempt model is never stopped by daily_usd_total and its spend does not
    count toward it; other models still are, and the exempt model's own per-model cap still applies."""
    from tbsgen.budget import BudgetStop, Ledger
    cfg = load_config(None, {"run": {"root": str(tmp_path)},
                             "budget": {"daily_usd_total": 10.0, "daily_total_exempt_models": ["flash"],
                                        "daily_usd_per_model": {"flash": 50.0}}})
    led = Ledger(tmp_path / "ledger.sqlite", cfg)
    for _ in range(4):                                            # $32 of flash: over the shared total, allowed
        cid = led.reserve("flash", "S4c", "it", True, est_usd=8.0)
        led.settle(cid, usd=8.0)
    cid = led.reserve("opus", "S5G", "it", True, est_usd=8.0)   # flash spend is not counted for opus
    led.settle(cid, usd=8.0)
    with pytest.raises(BudgetStop, match="daily_total"):
        led.reserve("opus", "S5G", "it", True, est_usd=3.0)    # 8 + 3 > 10 for the shared models
    with pytest.raises(BudgetStop, match="daily_model"):
        led.reserve("flash", "S4c", "it", True, est_usd=20.0)  # 32 + 20 > its own 50 cap


def test_review_cap_documents_launcher_prices():
    import inspect
    from tbsgen import config
    prices = config.load_config()["models"]["prices"]["claude-opus-5-5"]
    doc = inspect.getsource(config).split('"item_review_usd_cap": None')[0].split('"item_variant_usd_cap":')[-1]
    assert "readiness ping is excluded" in doc
    assert f"${6 * 4 * prices['out'] / 1e6:.6f}" in doc
    assert f"${prices['in'] / 1e6:.6f}" in doc
