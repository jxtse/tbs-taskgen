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
