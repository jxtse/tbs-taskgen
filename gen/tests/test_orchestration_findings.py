import pytest

from tbsgen import cli, retry
from tbsgen.config import load_config
from tbsgen.pipeline import HANDLERS, STAGE_GROUPS
from tbsgen.state import write_json
from test_retry_policy import pipeline, item


@pytest.mark.parametrize("key,value", [("ds4_student_runs", 0), ("ds4_teacher_runs", False),
                                        ("ds4_medium_min", 0), ("ds4_medium_min", 5)])
def test_ds4_config_bounds(key, value):
    with pytest.raises(ValueError, match=key):
        load_config(overrides={"calib": {key: value}})


def test_worker_groups_cover_handlers():
    assert set(HANDLERS) <= set.union(*STAGE_GROUPS.values())


@pytest.mark.parametrize("command", [["status"], ["diversity"], ["report", "--prereview"]])
def test_missing_explicit_config(tmp_path, command):
    with pytest.raises(FileNotFoundError):
        cli.main([*command, "--run", str(tmp_path), "--config", str(tmp_path / "missing.toml")])


@pytest.mark.parametrize("settings", [{"package": {"layout": "offical"}},
                                      {"concurrency": {"routes": {"S5G": "opuss"}}}])
def test_layout_and_route_validation(settings):
    with pytest.raises(ValueError, match="layout|S5G"):
        load_config(overrides=settings)


def test_reset_missing_item(tmp_path):
    with pytest.raises(SystemExit, match="unknown item"):
        cli.main(["reset", "--run", str(tmp_path), "--item", "missing", "--stage", "package"])
    assert not (tmp_path / "items/missing").exists()


@pytest.mark.parametrize("selector", [",", "phase:no-such-phase"])
def test_resume_invalid_filter(tmp_path, selector):
    with pytest.raises(SystemExit) as exc:
        cli.main(["resume", "--run", str(tmp_path), "--stage", selector])
    assert exc.value.code == 2


def test_corrupt_state_preserved(tmp_path):
    p = pipeline(tmp_path)
    [iid] = p.ingest([{"doi": "10.1/abc"}])
    path = p.store.item(iid).p("state.json")
    path.write_text("{")
    with pytest.raises(ValueError, match="state.json"):
        p.store.item(iid)
    assert path.read_text() == "{"


def test_torn_event_line(tmp_path):
    store = pipeline(tmp_path).store
    (store.root / "events.jsonl").write_text('{"kind":"a"}\n{\n{"kind":"b"}\n')
    with pytest.warns(RuntimeWarning, match=r"events.jsonl:2"):
        assert [event["kind"] for event in store.events()] == ["a", "b"]


@pytest.mark.parametrize("source", ["launch", "reservation", "pending"])
def test_reset_preserves_job_owner(tmp_path, source):
    p = pipeline(tmp_path)
    it = item(p, "S9", "waiting", "awaiting job")
    if source == "launch":
        write_json(it.p("calib/runs.json"), [{"state": "launched", "job_name": "job-31"}])
    elif source == "reservation":
        p.ledger.reserve("fake", "S9", it.item_id, False, reservation_key="job-31")
    else:
        it.state["pending_job_finish"] = {"stage": "S9", "reason": "job-31"}
        it.save()
    args = ["reset", "--run", str(p.store.root), "--item", it.item_id, "--stage", "package"]
    with pytest.raises(SystemExit, match="job-31"):
        cli.main(args)
    assert it.load().state["stage"] == "S9"
    cli.main(args + ["--force"])
    assert it.load().state["stage"] == "PKG"


@pytest.mark.parametrize("after_save", [True, False])
def test_paid_retry_crash_recovery(tmp_path, monkeypatch, after_save):
    settings = {"retry": {"max_paid_per_day": 1}}
    p = pipeline(tmp_path, **settings)
    first, second = [item(p, "S6C", "parked", "model_error:S6C:server") for _ in range(2)]
    retry.sweep(p, now=100, force=True)
    apply = retry._apply

    def interrupted(*args):
        if after_save:
            apply(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(retry, "_apply", interrupted)
        with pytest.raises(KeyboardInterrupt):
            retry.sweep(p, now=900, only=[first.item_id])
    restarted = pipeline(tmp_path, **settings)
    assert retry.sweep(restarted, now=901, only=[second.item_id])[0]["action"] == "paid_cap"
    retry.sweep(restarted, now=901, only=[first.item_id])
    assert first.load().state["status"] == "active"
    assert retry._book(p.store.root)["paid_count"] == 1


@pytest.mark.parametrize("stage", ["S9", "S9R"])
def test_worker_polls_remote_park(tmp_path, monkeypatch, stage):
    from tbsgen import stages_b
    p = pipeline(tmp_path)
    it = item(p, stage, "parked", "remote_unknown: job")
    polls = []
    monkeypatch.setattr(stages_b, "poll_calibration",
                        lambda pipe, current: polls.append(current.item_id) or {"action": "ingest"})
    p.run(stages=STAGE_GROUPS["calib"])
    assert polls == [it.item_id]


@pytest.mark.parametrize("mode", ["cutoff", "worker"])
def test_run_limits_recovery(tmp_path, monkeypatch, mode):
    from tbsgen import stages_a
    p = pipeline(tmp_path)
    if mode == "cutoff":
        it = item(p, "S6M", "parked", "model_error:S6M:server")
        retry.sweep(p, now=100, force=True)
        p.run(until="S4", only=[it.item_id])
        assert it.load().state["status"] == "parked"
        assert not retry._book(p.store.root).get("paid_count")
    else:
        it = item(p, "S5G", "parked", "remote_unknown: job")
        calls = []
        monkeypatch.setattr(stages_a, "reconcile_parked_agent", lambda *args: calls.append(it.item_id))
        p.run(stages=STAGE_GROUPS["intake"])
        assert not calls


def test_recovery_rechecks_worker_scope_under_lock(tmp_path, monkeypatch):
    from tbsgen import codeagent, stages_a
    p = pipeline(tmp_path)
    it = item(p, "S5G", "parked", "remote_unknown: job")
    reconcile = stages_a.reconcile_parked_agent
    reads = []

    def change_owner(*args, **kwargs):
        it.state["stage"] = "S4c"
        it.save()
        return reconcile(*args, **kwargs)

    monkeypatch.setattr(stages_a, "reconcile_parked_agent", change_owner)
    monkeypatch.setattr(codeagent, "read_agent_run", lambda *args: reads.append(args[-1]))
    p.run(stages={"S5G"})
    assert not reads


@pytest.mark.parametrize("historical", [None, "10.1/ABC", "https://doi.org/10.1/ABC", "doi: 10.1/ABC"])
def test_doi_reuses_existing_item(tmp_path, historical):
    import hashlib
    p = pipeline(tmp_path)
    expected = "doi-" + hashlib.sha256((historical or "10.1/abc").lower().encode()).hexdigest()[:16]
    if historical:
        old = p.store.item(expected)
        write_json(old.p("S1_candidate.json"), {"doi": historical})
        old.finish("done", "released")
    for doi in ("DOI:10.1/abc", "https://doi.org/10.1/ABC", "10.1/ABC"):
        assert p.ingest([{"doi": doi}]) == [expected]
    assert len(p.store.items()) == 1
    if historical:
        assert old.load().state["status"] == "done"


def test_projected_area_cap(tmp_path):
    import json
    from tbsgen import diversity
    p = pipeline(tmp_path, diversity={"enforce": True, "min_released": 20, "max_area_share": 0.25})
    manifest = p.store.root / "release/manifest.jsonl"
    manifest.parent.mkdir(exist_ok=True)
    with manifest.open("w") as stream:
        for i in range(20):
            old = p.store.item(str(i))
            write_json(old.p("S1_candidate.json"), {"title": "astronomy" if i < 5 else "chemistry"})
            stream.write(json.dumps({"item_id": str(i)}) + "\n")
    candidate = p.store.item("next")
    write_json(candidate.p("S1_candidate.json"), {"title": "astronomy"})
    assert diversity.admission(p, candidate, "S10").startswith("diversity:area_full:")
    assert candidate.state["diversity"]["S10"]["share"] == pytest.approx(6/21)


def test_enumerate_past_invalid_state(tmp_path, caplog):
    from test_calib_s9 import _env
    p, [healthy], launches, _ = _env(tmp_path)
    bad = p.store.item("bad")
    bad.save()
    path = bad.p("state.json")
    path.write_bytes(b"{broken")
    p.run(only=[healthy])
    assert launches.exists() and p.store.item(healthy).state["status"] == "waiting"
    assert str(path) in caplog.text
    assert path.read_bytes() == b"{broken"
