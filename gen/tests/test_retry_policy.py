"""Automatic retry policy (retry.py): classification, backoff, counters, exhaustion, re-prepare, caps, locks."""
import json
import time

import pytest

from tbsgen import calib, retry
from tbsgen.config import load_config
from tbsgen.pipeline import Pipeline
from tbsgen.state import read_json

from test_calib_s9 import _env, _hook


def pipeline(tmp_path, **cfg):
    return Pipeline(load_config(None, {"run": {"root": str(tmp_path / "run")}, **cfg}))


_N = iter(range(1_000_000))


def item(p, stage, status, reason, **history):
    [iid] = p.ingest([dict(doi=f"10.1/{stage}-{next(_N)}")])
    it = p.store.item(iid)
    it.state["stage"] = stage
    it.state["status"] = status
    it.state["reason"] = reason
    it.state["history"] = [dict(stage=stage, result=status, reason=reason, ts=time.time(), **history)]
    it.save()
    return it


# ------------------------------------------------------------------ classification
PRODUCTION = [
    ("S9", "waiting", "calib blocked: prepare_command failed (exit 255: ssh: Could not resolve hostname x)", "calib_prepare"),
    ("S8", "parked", "model_error:S8:server", "model_error"),
    ("S8", "parked", "model_error:S8:stream", "model_error"),
    ("S6C", "parked", "model_error:S6C:server", "model_error"),
    ("S6C", "parked", "model_error:S6C:empty", "model_error"),
    ("S5", "parked", "model_error:S5:network", "model_error"),
    ("S9R", "parked", "review:infra (3 infra, 0 invalid verdicts)", "review_infra"),
    ("S5G", "paused", "code:S5G:launch_failed", "code_launch"),
    ("S4c", "paused", "code:S4c:launch_failed", "code_launch"),
    ("S3c", "paused", "code:fetch:download_failed", "code_fetch"),
    ("S3b", "paused", "code:code_host_unavailable", "code_host"),
    ("S3", "parked", "fulltext_unavailable", "fulltext"),
    ("S5G", "parked", "remote_unknown: job-abc", "remote_unknown"),
    ("S9", "parked", "remote_unknown: job-abc", "remote_unknown"),
]


@pytest.mark.parametrize("stage,status,reason,expected", PRODUCTION)
def test_production_reasons_classified(stage, status, reason, expected):
    assert retry.classify(stage, status, reason) == expected


NEVER = [
    ("S5", "dropped", "spec_invalid", "gates" or None),
    ("S7", "dropped", "gates:oracle,leak", None),
    ("S8", "dropped", "repair_limit:gates:oracle", None),
    ("S9R", "dropped", "review:drop r1 (reference_wrong)", None),
    ("S9R", "parked", "review:human r1 (reference_wrong)", None),
    ("S9R", "dropped", "review:invalid r1 (1 invalid verdicts; last: bad)", None),
    ("S5G", "paused", "budget:daily_total", None),
    ("S5G", "paused", "budget:item_usd_cap", None),
    ("S5G", "paused", "s5g_budget_exhausted", None),
    ("S2", "dropped", "diversity:area_full:optics", None),
    ("S9", "done", "label:easy (ds4: student solved every run)", None),
    ("S9", "parked", "parked:teacher_failed", None),
    ("S9R", "parked", "parked:probe_unreviewed", None),
    ("S2", "dropped", "blocklist:elsevier-pre2000", None),
]


@pytest.mark.parametrize("stage,status,reason,_", NEVER)
def test_deterministic_and_operator_reasons_are_never_retried(stage, status, reason, _):
    name = retry.classify(stage, status, reason)
    assert name is not None and name.startswith(retry.NEVER)
    assert retry.retryable(name) is False


def test_unknown_reason_stays_unclassified(tmp_path):
    # an S6I waiting reason from the production log that no class owns: left exactly as it is
    assert retry.classify("S6I", "waiting", "migration:cutover_resume") is None
    p = pipeline(tmp_path)
    it = item(p, "S6I", "waiting", "migration:cutover_resume")
    assert retry.sweep(p, now=time.time(), force=True) == []
    assert p.store.item(it.item_id).state["status"] == "waiting"


def test_owned_classes_do_not_act(tmp_path):
    """fulltext_unavailable (fetch queue) and remote_unknown (reconciliation) are known but never touched."""
    p = pipeline(tmp_path)
    a = item(p, "S3", "parked", "fulltext_unavailable")
    b = item(p, "S5G", "parked", "remote_unknown: job-1")
    assert retry.sweep(p, now=time.time(), force=True) == []
    for iid in (a.item_id, b.item_id):
        assert p.store.item(iid).state["status"] == "parked"


# ------------------------------------------------------------------ backoff and counters
def test_backoff_schedule_and_counter_persistence(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    t0 = 1_700_000_000.0
    [first] = retry.sweep(p, now=t0, force=True)
    assert first["action"] == "scheduled" and first["applied"] is False
    assert first["next_at"] == t0 + 600                      # first backoff step
    counter = read_json(it.p("state.json"))["auto_retry"]["model_error"]
    assert counter["n"] == 0 and counter["next_at"] == t0 + 600 and counter["last_reason"] == "model_error:S6C:server"
    assert retry.sweep(p, now=t0 + 599, force=True) == []     # not due yet
    [act] = retry.sweep(p, now=t0 + 600, force=True)
    assert act["action"] == "reactivate" and act["attempt"] == 1 and act["stage"] == "S6C"
    st = read_json(it.p("state.json"))
    assert st["status"] == "active" and "reason" not in st
    assert st["auto_retry"]["model_error"]["n"] == 1
    assert st["auto_retry"]["model_error"]["next_at"] == t0 + 600 + 1800    # second backoff step
    # the stage failed the same way again: the second attempt waits the longer step
    it2 = p.store.item(it.item_id)
    it2.finish("parked", "model_error:S6C:server")
    assert retry.sweep(p, now=t0 + 600 + 1799, force=True) == []
    [act] = retry.sweep(p, now=t0 + 600 + 1800, force=True)
    assert act["attempt"] == 2


def test_counter_resets_when_the_item_reaches_another_stage(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S6A", "parked", "model_error:S6A:server")
    t0 = 1_700_000_000.0
    retry.sweep(p, now=t0, force=True)
    retry.sweep(p, now=t0 + 600, force=True)
    assert read_json(it.p("state.json"))["auto_retry"]["model_error"]["n"] == 1
    it = p.store.item(it.item_id)
    it.state["stage"] = "S6C"                                # advanced: S6C failed later, same class
    it.state["status"] = "parked"
    it.state["reason"] = "model_error:S6C:server"
    it.save()
    [sched] = retry.sweep(p, now=t0 + 700, force=True)
    assert sched["action"] == "scheduled" and sched["attempt"] == 0    # counter started over
    assert read_json(it.p("state.json"))["auto_retry"]["model_error"]["n"] == 0


def test_exhausted_parks_once_and_a_human_resume_restarts(tmp_path):
    p = pipeline(tmp_path, retry=dict(classes={"model_error": dict(max_attempts=3, backoff=[10])}))
    it = item(p, "S8", "parked", "model_error:S8:server")
    t = 1_700_000_000.0
    assert retry.sweep(p, now=t, force=True)[0]["action"] == "scheduled"
    assert retry.sweep(p, now=t + 10, force=True)[0]["attempt"] == 1
    p.store.item(it.item_id).finish("parked", "model_error:S8:server")
    assert retry.sweep(p, now=t + 20, force=True)[0]["attempt"] == 2
    p.store.item(it.item_id).finish("parked", "model_error:S8:server")
    assert retry.sweep(p, now=t + 30, force=True)[0]["attempt"] == 3
    p.store.item(it.item_id).finish("parked", "model_error:S8:server")
    [parked] = retry.sweep(p, now=t + 40, force=True)
    assert parked["action"] == "exhausted"
    st = p.store.item(it.item_id).state
    assert st["status"] == "parked" and st["reason"] == "auto_retry_exhausted:model_error: model_error:S8:server"
    assert any(e["kind"] == "auto_retry_exhausted" for e in p.store.events())
    assert retry.sweep(p, now=t + 10_000, force=True) == []   # a human owns it (reason auto_retry_exhausted)
    # the human re-activates the item (`tbsgen resume --reason auto_retry_exhausted:` / reset); it fails the same
    # way again: the class starts over instead of staying parked
    it = p.store.item(it.item_id)
    it.state["status"] = "active"
    it.state.pop("reason")
    it.save()
    assert retry.sweep(p, now=t + 20_000, force=True) == []
    p.store.item(it.item_id).finish("parked", "model_error:S8:server")
    [fresh] = retry.sweep(p, now=t + 20_100, force=True)
    assert fresh["action"] == "scheduled" and fresh["attempt"] == 0


def test_same_normalised_reason_is_tracked_and_a_new_reason_resets_it(tmp_path):
    """Ids and paths do not make a failure new: an identical normalised reason keeps counting, a different one
    starts the repeat count over while the attempt budget keeps counting."""
    p = pipeline(tmp_path, retry=dict(classes={"code_fetch": dict(max_attempts=5, backoff=[0])}))
    it = item(p, "S3c", "paused", "code:fetch:download_failed exit 255", paused_stage="S3c")
    t = 1_700_000_000.0
    retry.sweep(p, now=t, force=True)
    retry.sweep(p, now=t, force=True)                       # attempt 1 (first backoff is 0)
    counter = read_json(it.p("state.json"))["auto_retry"]["code_fetch"]
    assert counter["n"] == 1 and counter["same"] == 1
    # the same failure with another id / path: still the same normalised reason
    p.store.item(it.item_id).finish("paused", "code:fetch:download_failed exit 7", paused_stage="S3c")
    retry.sweep(p, now=t + 1, force=True)
    counter = read_json(it.p("state.json"))["auto_retry"]["code_fetch"]
    assert counter["n"] == 2 and counter["same"] == 2
    # a different failure reason of the same class: the repeat count restarts, the attempts continue
    p.store.item(it.item_id).finish("paused", "code:fetch:clone_failed", paused_stage="S3c")
    retry.sweep(p, now=t + 2, force=True)
    counter = read_json(it.p("state.json"))["auto_retry"]["code_fetch"]
    assert counter["n"] == 3 and counter["same"] == 0


# ------------------------------------------------------------------ actions
def test_resume_returns_a_paused_item_to_its_paused_stage(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S3b", "paused", "code:code_host_unavailable", paused_stage="S3b")
    t = time.time()
    retry.sweep(p, now=t, force=True)
    [act] = retry.sweep(p, now=t + 600, force=True)
    assert act["action"] == "resume" and act["stage"] == "S3b"
    st = p.store.item(it.item_id).state
    assert st["status"] == "active" and st["stage"] == "S3b" and "reason" not in st


def test_reactivate_gives_the_stage_a_fresh_try_budget_and_keeps_files(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S6A", "parked", "model_error:S6A:server")
    it.p("_spec").mkdir(parents=True, exist_ok=True)
    it.p("_spec", "spec.json").write_text("{}")
    it.state["attempts"] = {"err:S6A": 2}
    it.save()
    t = time.time()
    retry.sweep(p, now=t, force=True)
    retry.sweep(p, now=t + 600, force=True)
    st = p.store.item(it.item_id).state
    assert st["status"] == "active" and st["stage"] == "S6A"
    assert "err:S6A" not in st["attempts"] and it.p("_spec", "spec.json").exists()


def test_dry_run_changes_nothing(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    t = time.time()
    before = it.p("state.json").read_text()
    out = retry.sweep(p, now=t, dry_run=True, force=True)
    # dry run still schedules nothing and writes nothing (not even the sweep marker)
    assert out and out[0]["action"] == "scheduled"
    assert it.p("state.json").read_text() == before
    assert not (p.store.root / "retry.json").exists() or not read_json(p.store.root / "retry.json").get("sweeps")
    assert p.store.item(it.item_id).state["status"] == "parked"


def test_dry_run_reports_the_action_that_is_due(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    t = time.time()
    retry.sweep(p, now=t, force=True)
    [act] = retry.sweep(p, now=t + 600, dry_run=True, force=True)
    assert act["action"] == "reactivate" and act["applied"] is False
    assert p.store.item(it.item_id).state["status"] == "parked"


def test_item_lock_is_respected(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    t = time.time()
    retry.sweep(p, now=t, force=True)
    with it.step_lock():
        assert retry.sweep(p, now=t + 600, force=True) == []
        assert p.store.item(it.item_id).state["status"] == "parked"
    [act] = retry.sweep(p, now=t + 600, force=True)
    assert act["action"] == "reactivate"
    assert p.store.item(it.item_id).state["status"] == "active"


def test_a_running_job_is_skipped(tmp_path):
    p = pipeline(tmp_path, review=dict(enabled=True))
    it = item(p, "S9R", "parked", "review:infra (3 infra, 0 invalid verdicts)")
    it.state["review_round"] = 1
    it.save()
    it.p("review").mkdir(parents=True, exist_ok=True)
    it.p("review", "runs.json").write_text(json.dumps([
        dict(who="review", n=1, job_name="review1", outcome=None, state="launched", job_dir=str(tmp_path / "job"))]))
    t = time.time()
    retry.sweep(p, now=t, force=True)
    assert retry.sweep(p, now=t + 1800, force=True) == []
    assert p.store.item(it.item_id).state["status"] == "parked"


def test_exhausted_never_parks_an_item_whose_job_is_running(tmp_path):
    p = pipeline(tmp_path, retry=dict(classes={"review_infra": dict(max_attempts=1, backoff=[0])}))
    it = item(p, "S9R", "parked", "review:infra (1 infra, 0 invalid verdicts)")
    it.state["review_round"] = 1
    it.save()
    it.p("review").mkdir(parents=True, exist_ok=True)
    it.p("review", "runs.json").write_text(json.dumps([
        dict(who="review", n=1, job_name="review1", outcome=None, state="launched",
             job_dir=str(tmp_path / "job"))]))
    assert retry.sweep(p, now=time.time(), dry_run=True) == []       # the preview agrees with the real sweep
    assert retry.sweep(p, now=time.time(), force=True) == []
    assert p.store.item(it.item_id).state["reason"] == "review:infra (1 infra, 0 invalid verdicts)"


def test_review_infra_reopens_the_round_runs(tmp_path):
    p = pipeline(tmp_path, review=dict(enabled=True))
    it = item(p, "S9R", "parked", "review:infra (2 infra, 0 invalid verdicts)")
    it.state["review_round"] = 1
    it.save()
    it.p("review").mkdir(parents=True, exist_ok=True)
    it.p("review", "runs.json").write_text(json.dumps([
        dict(who="review", n=1, job_name="a", outcome="infra", error="no verdict"),
        dict(who="review", n=1, job_name="b", outcome="infra", error="no verdict"),
        dict(who="review", n=0, job_name="old", outcome="infra", error="earlier round")]))
    t = time.time()
    retry.sweep(p, now=t, force=True)
    [act] = retry.sweep(p, now=t + 1800, force=True)
    assert act["action"] == "resume" and act["stage"] == "S9R"
    runs = {r["job_name"]: r for r in read_json(it.p("review", "runs.json"))}
    assert runs["a"]["retry_reopened"] and runs["b"]["retry_reopened"]
    assert not runs["old"].get("retry_reopened")               # another round's runs are untouched
    st = p.store.item(it.item_id).state
    assert st["status"] == "active" and st["stage"] == "S9R"


def test_scope_limits_the_sweep_to_the_workers_stages(tmp_path):
    p = pipeline(tmp_path)
    code = item(p, "S6C", "parked", "model_error:S6C:server")
    calib = item(p, "S9R", "parked", "review:infra (2 infra, 0 invalid verdicts)")
    calib.state["review_round"] = 1
    calib.save()
    t = time.time()
    out = retry.sweep(p, now=t, force=True, stages={"S9", "S9R"})
    assert [a["item"] for a in out] == [calib.item_id]
    assert p.store.item(code.item_id).state["status"] == "parked"
    out = retry.sweep(p, now=t, force=True, stages={"S6C"})
    assert [a["item"] for a in out] == [code.item_id]


def test_two_sweeps_do_not_run_at_once(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    p = pipeline(tmp_path)
    item(p, "S6C", "parked", "model_error:S6C:server")
    t = time.time()
    started, release = threading.Event(), threading.Event()
    original = retry._maybe

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    retry._maybe = slow
    try:
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(retry.sweep, p, t, False, None, True)
            assert started.wait(5)
            assert retry.sweep(p, now=t, force=True) == []      # the other sweep holds the run lock
            release.set()
            assert first.result(5)[0]["action"] == "scheduled"
    finally:
        retry._maybe = original


def test_review_infra_sweep_lets_the_review_run_again(tmp_path):
    """The production case: S9R parked review:infra after review.infra_retries runs without a verdict.  The sweep
    reopens the round's infra runs and S9R launches a fresh review instead of parking again."""
    from test_review_s9r import _env as review_env, _finish, _to_label
    from tbsgen.stages_b import watch_tick

    p, iid, jobs = review_env(tmp_path, review_kw={"infra_retries": 1})
    _to_label(p, iid, jobs)
    for _ in range(2):
        _finish(jobs, p.store.item(iid).p("review", "runs.json").read_text() and
                read_json(p.store.item(iid).p("review", "runs.json"))[-1]["job_name"])
        watch_tick(p, only=[iid])
    st = p.store.item(iid).state
    assert st["status"] == "parked" and st["reason"].startswith("review:infra (2 infra")
    assert len(read_json(p.store.item(iid).p("review", "runs.json"))) == 2
    t = time.time()
    retry.sweep(p, now=t, force=True)
    [act] = retry.sweep(p, now=t + 1800, force=True)
    assert act["action"] == "resume" and act["stage"] == "S9R"
    watch_tick(p, only=[iid])
    st = p.store.item(iid).state
    runs = read_json(p.store.item(iid).p("review", "runs.json"))
    assert st["status"] == "waiting" and len(runs) == 3        # the review runs again, not parked
    assert all(r.get("retry_reopened") for r in runs[:2])


# ------------------------------------------------------------------ the S9 prepare hook
def test_prepare_failure_is_repaired_and_the_hook_runs_again(tmp_path):
    prep = tmp_path / "prepared"
    P, [iid], counter, _ = _env(tmp_path, prepared_tasks_dir=str(prep),
                                prepare_command=_hook(tmp_path, fail=True))
    P.run(only=[iid])
    it = P.store.item(iid)
    st = it.state
    assert st["status"] == "waiting" and "prepare_command failed" in st["reason"]
    assert read_json(it.p("calib", "prepare.json"))["ok"] is False
    assert (tmp_path / "prep_calls").read_text().count("\n") == 1
    # no automatic second run of the same package: it parks for a human (unchanged stage behaviour); this targeted
    # pass's own sweep already schedules the class (an --only pass is never held back by the sweep interval)
    P.run(only=[iid])
    assert (tmp_path / "prep_calls").read_text().count("\n") == 1
    assert P.store.item(iid).state["auto_retry"]["calib_prepare"]["n"] == 0
    # the environment is fixed (the hook now succeeds); the retry sweep clears the cached failure
    P.cfg["calib"]["prepare_command"] = _hook(tmp_path)
    t = time.time()
    [act] = retry.sweep(P, now=t + 600, force=True)
    assert act["action"] == "reprepare" and len(act["moved"]) == 1
    assert act["moved"][0].startswith("prepare-failed-") and act["moved"][0].endswith(".json")
    assert not it.p("calib", "prepare.json").exists()
    assert list(it.p("calib").glob("prepare-failed-*.json"))
    assert P.store.item(iid).state["status"] == "active"
    P.run(only=[iid])
    launched = read_json(it.p("calib", "runs.json"))[0]
    assert launched["state"] == "launched"
    assert read_json(it.p("calib", "prepare.json"))["ok"] is True
    assert (tmp_path / "prep_calls").read_text().count("\n") == 2


# ------------------------------------------------------------------ caps and switches
def test_daily_paid_cap_limits_model_retries(tmp_path):
    p = pipeline(tmp_path, retry=dict(max_paid_per_day=1))
    items = [item(p, "S6C", "parked", "model_error:S6C:server") for _ in range(2)]
    t = time.time()
    retry.sweep(p, now=t, force=True)
    out = retry.sweep(p, now=t + 600, force=True)
    assert [a["action"] for a in out].count("reactivate") == 1
    assert [a["action"] for a in out].count("paid_cap") == 1
    assert retry.summary(p)["paid_today"] == 1
    # free classes are not capped
    free = item(p, "S3c", "paused", "code:fetch:download_failed", paused_stage="S3c")
    retry.sweep(p, now=t + 601, force=True)
    out = retry.sweep(p, now=t + 601 + 1800, force=True)      # code_fetch's first backoff is 1800 s
    assert [a["item"] for a in out if a["action"] == "resume"] == [free.item_id]
    # the cap resets on the next day
    assert retry.sweep(p, now=t + 2 * 86400, force=True)[0]["action"] != "paid_cap"


def test_kill_switch(tmp_path):
    p = pipeline(tmp_path, retry=dict(enabled=False))
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    assert retry.sweep(p, now=time.time(), force=True) == []
    assert p.store.item(it.item_id).state["status"] == "parked"
    # the switch off means nothing is waiting on the retry path (the counts still show the class)
    assert retry.summary(p)["enabled"] is False


def test_sweep_interval_is_respected(tmp_path):
    p = pipeline(tmp_path)
    item(p, "S6C", "parked", "model_error:S6C:server")
    t = time.time()
    assert retry.sweep(p, now=t) != []
    item(p, "S6A", "parked", "model_error:S6A:server")
    assert retry.sweep(p, now=t + 1) == []                    # interval not elapsed: the new item is not seen
    assert retry.sweep(p, now=t + 300) != []                  # due again
    assert all(i.load().state["auto_retry"].get("model_error") for i in p.store.items())


def test_summary_counts_waiting_and_exhausted(tmp_path):
    p = pipeline(tmp_path, retry=dict(classes={"model_error": dict(max_attempts=1, backoff=[0])}))
    item(p, "S6C", "parked", "model_error:S6C:server")
    item(p, "S8", "parked", "model_error:S8:stream")
    gone = item(p, "S5", "parked", "auto_retry_exhausted:model_error: model_error:S5:server")
    out = retry.summary(p)
    assert out["waiting"] == {"model_error": 2} and out["exhausted"] == {"model_error": 1}
    assert p.status()["retry"]["waiting"] == {"model_error": 2}
    assert gone.item_id not in {k for k in out["waiting"]}


# ------------------------------------------------------------------ CLI
def test_cli_retry_dry_run_and_apply(tmp_path, capsys):
    from tbsgen import cli
    p = pipeline(tmp_path)
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    t = time.time()
    assert cli.main(["retry", "--run", str(p.store.root), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["retry"][0]["action"] == "scheduled"
    assert p.store.item(it.item_id).state["status"] == "parked"
    assert cli.main(["retry", "--run", str(p.store.root), "--only", it.item_id]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["waiting"] == {"model_error": 1}
    # the sweep just ran, so it is not due again until the first backoff elapses
    assert payload["retry"][0]["action"] == "scheduled" or payload["retry"] == []
    retry_book = read_json(p.store.root / "retry.json")
    retry_book["last_sweep"] = t - 10_000
    (p.store.root / "retry.json").write_text(json.dumps(retry_book))
    due = read_json(it.p("state.json"))
    due["auto_retry"]["model_error"]["next_at"] = t - 1
    it.p("state.json").write_text(json.dumps(due))
    assert cli.main(["retry", "--run", str(p.store.root)]) == 0
    assert json.loads(capsys.readouterr().out)["retry"][0]["action"] == "reactivate"
    assert p.store.item(it.item_id).state["status"] == "active"


def test_cli_status_shows_retry_counts(tmp_path, capsys):
    from tbsgen import cli
    p = pipeline(tmp_path)
    item(p, "S6C", "parked", "model_error:S6C:server")
    assert cli.main(["status", "--run", str(p.store.root)]) == 0
    assert json.loads(capsys.readouterr().out)["retry"]["waiting"] == {"model_error": 1}


def test_run_sweeps_before_stepping(tmp_path, monkeypatch):
    p = pipeline(tmp_path)
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    t = time.time()
    retry.sweep(p, now=t, force=True)
    (p.store.root / "retry.json").write_text(json.dumps(dict(read_json(p.store.root / "retry.json"),
                                                             sweeps={"*": t - 10_000})))
    due = read_json(it.p("state.json"))
    due["auto_retry"]["model_error"]["next_at"] = t - 1
    it.p("state.json").write_text(json.dumps(due))
    calls = []
    monkeypatch.setitem(__import__("tbsgen.pipeline", fromlist=["HANDLERS"]).HANDLERS, "S6C",
                        lambda P, it: calls.append(it.item_id) or it.finish("parked", "model_error:S6C:server"))
    p.run(max_steps=1)
    assert calls == [it.item_id]                              # the sweep re-activated it, the run stepped it
    assert read_json(it.p("state.json"))["auto_retry"]["model_error"]["n"] == 1


def test_resume_command_reactivates_an_exhausted_item(tmp_path):
    """The documented recovery (`tbsgen resume --reason auto_retry_exhausted:`) really re-activates the parked item."""
    p = pipeline(tmp_path, retry=dict(classes={"model_error": dict(max_attempts=1, backoff=[10])}))
    it = item(p, "S8", "parked", "model_error:S8:server")
    t = 1_700_000_000.0
    retry.sweep(p, now=t, force=True)
    assert retry.sweep(p, now=t + 10, force=True)[0]["action"] == "reactivate"
    p.store.item(it.item_id).finish("parked", "model_error:S8:server")
    assert retry.sweep(p, now=t + 20, force=True)[0]["action"] == "exhausted"
    assert p.store.item(it.item_id).state["reason"].startswith("auto_retry_exhausted:")
    assert p.resume(("auto_retry_exhausted:",)) == [it.item_id]
    st = p.store.item(it.item_id).state
    assert st["status"] == "active" and st["stage"] == "S8" and "reason" not in st


def test_counter_resets_when_the_stage_is_left_and_re_entered(tmp_path):
    """S6A -> S6A_run/S6B -> S6A (a reference rewrite): the second S6A cycle gets a fresh retry budget even though
    the sweep never saw the item outside S6A (active items are not swept)."""
    p = pipeline(tmp_path, retry=dict(classes={"model_error": dict(max_attempts=2, backoff=[10])}))
    it = item(p, "S6A", "parked", "model_error:S6A:server")
    t = 1_700_000_000.0
    retry.sweep(p, now=t, force=True)
    assert retry.sweep(p, now=t + 10, force=True)[0]["attempt"] == 1
    it = p.store.item(it.item_id)
    it.advance("S6A", "S6A_run")
    it.advance("S6A_run", "S6B")
    it.goto("S6A", "rewrite reference")
    it.finish("parked", "model_error:S6A:server")
    [again] = retry.sweep(p, now=t + 100, force=True)
    assert again["action"] == "scheduled" and again["attempt"] == 0


def test_an_only_pass_does_not_mark_the_scope_swept(tmp_path):
    """`tbsgen retry --only X` / run(only=[X]) sees a subset: the next ordinary pass must still sweep the others."""
    p = pipeline(tmp_path, retry=dict(sweep_interval_s=300))
    a = item(p, "S8", "parked", "model_error:S8:server")
    b = item(p, "S8", "parked", "model_error:S8:server")
    t = 1_700_000_000.0
    assert [x["item"] for x in retry.sweep(p, now=t, only=[a.item_id])] == [a.item_id]
    assert b.item_id in [x["item"] for x in retry.sweep(p, now=t + 1)]
    assert retry.sweep(p, now=t + 2) == []                     # a full pass did mark it: interval applies again


def test_resume_no_model_allowance(tmp_path):
    from tbsgen import stages_a
    p = pipeline(tmp_path)
    reason = "s5g_no_model_retry_limit"
    it = item(p, "S5G", "parked", reason)
    jobs = [f"j{i}" for i in range(6)]
    it.state["agent_nostart"] = {"S5G": jobs.copy()}
    it.save()
    assert p.resume((reason,)) == [it.item_id]
    it.load()
    assert it.state["agent_nostart"]["S5G"] == jobs
    for i in range(6):
        assert not stages_a._no_model_limit(p, it, "S5G")
        stages_a._record_nostart(it, "S5G", f"next{i}")
    assert stages_a._no_model_limit(p, it, "S5G")
