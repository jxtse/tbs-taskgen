"""Medium tier (2026-11-30): first-pass student runs decide unstable vs easy, and harden-cancel withdraws rounds that
were never authored (previous version + its calibration back, S9 continues)."""
import json

import pytest

from tbsgen import calib
from tbsgen.config import load_config
from tbsgen.state import read_json, write_json

from test_difficulty import _calib_item  # noqa: F401  (fixture-like helper)


def _r(outcome, who="glm"):
    return dict(who=who, outcome=outcome, minutes=60)


@pytest.mark.parametrize("runs,expect", [
    ([_r("pass")], ("run", "glm")),
    ([_r("pass"), _r("pass")], ("run", "glm")),
    ([_r("pass"), _r("fail")], ("label", "unstable")),          # 1/2: medium, no third run needed
    ([_r("pass"), _r("pass"), _r("fail")], ("label", "unstable")),  # 2/3
    ([_r("pass"), _r("pass"), _r("pass")], ("label", "easy")),
    ([_r("pass"), _r("infra"), _r("pass")], ("run", "glm")),     # infra is not an attempt
])
def test_three_student_runs_on_first_pass(runs, expect):
    cfg = load_config(None, {"calib": {"student_runs_on_first_pass": 3}})
    assert calib.next_action(runs, cfg) == expect


def test_default_keeps_the_two_run_rule():
    cfg = load_config(None, {})
    assert cfg["calib"]["student_runs_on_first_pass"] == 2
    assert calib.next_action([_r("pass"), _r("pass")], cfg) == ("label", "easy")
    assert calib.next_action([_r("pass"), _r("fail")], cfg) == ("label", "unstable")


def test_quick_pass_still_short_circuits():
    cfg = load_config(None, {"calib": {"student_runs_on_first_pass": 3, "quick_pass_minutes": 30}})
    assert calib.next_action([dict(who="glm", outcome="pass", minutes=10)], cfg) == ("label", "easy")


def _harden_started(tmp_path, monkeypatch):
    from tbsgen.stages_b import watch_tick
    P, iid, counter, jobs = _calib_item(tmp_path, monkeypatch)
    watch_tick(P, only=[iid])                                    # first pass -> round 1 -> S5G (paused, no host)
    st = P.store.item(iid).state
    assert st["stage"] == "S5G" and st["harden_active"] and st["harden_round"] == 1
    return P, iid, counter, jobs


def test_harden_cancel_restores_the_previous_version_and_continues_s9(tmp_path, monkeypatch):
    from tbsgen.stages_b import harden_cancel
    P, iid, counter, jobs = _harden_started(tmp_path, monkeypatch)
    P.cfg["calib"]["student_runs_on_first_pass"] = 3
    P.cfg["difficulty"]["harden"] = False                         # production: the loop is off when rounds are withdrawn
    it = P.store.item(iid)
    assert harden_cancel(P, it, "medium tier", apply=False)["dry_run"]
    assert P.store.item(iid).state["stage"] == "S5G"            # dry run changes nothing
    out = harden_cancel(P, P.store.item(iid), "medium tier", apply=True)
    assert out["cancelled"] and out["stage"] == "S9" and out["status"] == "active"
    it = P.store.item(iid)
    st = it.state
    assert not st.get("harden_active") and not st.get("harden_revert_pending") and not st.get("S5G_rerun")
    assert st["harden_exhausted"] and st["harden_reverted"][-1]["why"].startswith("operator_cancel:")
    assert it.p("task", "solution", "solve.py").read_text() == "v1 solution/solve.py"
    runs = read_json(it.p("calib", "runs.json"))
    assert len(runs) == 1 and runs[0]["outcome"] == "pass"     # the first pass is back
    rec = read_json(it.p("harden", "round-1", "record.json"))
    assert rec["reverted"]["why"].startswith("operator_cancel:")
    assert "harden_cancelled" in [e["kind"] for e in P.store.events()]
    # S9 continues: the second student run of the same (original) version is launched, no new round
    P.run(only=[iid], until="S9")
    assert counter.read_text().count("x") == 2
    assert P.store.item(iid).state["harden_round"] == 1


def test_harden_cancel_leaves_authored_or_running_rounds(tmp_path, monkeypatch):
    from tbsgen.stages_b import harden_cancel
    P, iid, counter, jobs = _harden_started(tmp_path, monkeypatch)
    it = P.store.item(iid)
    write_json(it.p("S5G", "run.json"), dict(job_name="J-s5g2", state="launched", harden_round=1))
    assert "launched" in harden_cancel(P, it, "x", apply=True)["skipped"]
    write_json(it.p("S5G", "run.json"), dict(job_name="J-s5g2", state="finished", harden_round=1))
    it = P.store.item(iid)
    it.state["harden_built"] = True
    it.save()
    assert "authored" in harden_cancel(P, P.store.item(iid), "x", apply=True)["skipped"]
    it = P.store.item(iid)
    it.state.pop("harden_built")
    it.state.update(stage="S6B")
    it.save()
    assert "past authoring" in harden_cancel(P, P.store.item(iid), "x", apply=True)["skipped"]
    assert P.store.item(iid).state.get("harden_active")


def test_harden_cancel_cli_dry_run_then_apply(tmp_path, monkeypatch, capsys):
    from tbsgen.cli import main
    P, iid, counter, jobs = _harden_started(tmp_path, monkeypatch)
    cfgp = tmp_path / "c.toml"
    cfgp.write_text("")
    args = ["harden-cancel", "--run", str(P.store.root), "--config", str(cfgp), "--reason", "medium tier"]
    main(args)
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out == [dict(item=iid, round=1, kind="harden", dry_run=True)]
    assert P.store.item(iid).state["stage"] == "S5G"
    main(args + ["--apply"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out[0]["cancelled"] and P.store.item(iid).state["stage"] == "S9"
