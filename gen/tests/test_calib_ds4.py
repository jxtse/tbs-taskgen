"""calib.policy = "ds4" (Richard 2026-12-10): four parallel student runs, then two teacher runs unless the student
solved all four; easy (4/4) is dropped, 2-3/4 medium, 0-1/4 hard (a teacher pass) or frontier.  Plus the 8 h / 4 CPU
package limits it runs under.  No Docker, no network, no real jobs."""
import json

import pytest

from tbsgen import calib, package
from tbsgen.config import load_config
from tbsgen.stages_b import watch_tick

from test_calib_s9 import _env, _finish, _runs

LIMITS = dict(agent_sec=28800.0, cpus=4, memory_mb=8192)
TOML = ('[agent]\ntimeout_sec = 28800.0\n[environment]\ncpus = 4\nmemory_mb = 8192\nnetwork_mode = "public"\n')


def _cfg(**kw):
    return load_config(None, {"calib": dict(policy="ds4", **kw),
                              "package": dict(agent_hours=8, task_cpus=4, task_memory_mb=8192)})


def _r(who, outcome, **kw):
    return dict(who=who, outcome=outcome, minutes=60, policy="ds4", limits=LIMITS, **kw)


def _g(*outs):
    return [_r("glm", o) for o in outs]


def _t(*outs, **kw):
    return [_r("teacher", o, **kw) for o in outs]


# ------------------------------------------------------------------ the rule
@pytest.mark.parametrize("runs,expect", [
    ([], ("run", "glm", 4)),
    (_g("pass", "pass"), ("run", "glm", 2)),
    (_g("pass", "pass", "pass", "pass"), ("label", "easy", 0)),
    (_g("pass", "pass", "pass", "fail"), ("run", "teacher", 2)),
    (_g("pass", "pass", "pass", "fail") + _t("fail", "fail"), ("label", "medium", 0)),
    (_g("pass", "fail", "pass", "fail") + _t("pass", "pass"), ("label", "medium", 0)),
    (_g("pass", "fail", "fail", "fail") + _t("pass"), ("run", "teacher", 1)),
    (_g("pass", "fail", "fail", "fail") + _t("fail", "pass"), ("label", "hard", 0)),
    (_g("fail", "fail", "fail", "fail") + _t("fail", "fail"), ("label", "frontier", 0)),
    (_g("fail", "fail", "fail", "fail") + _t("fail", "fail", timeouts=True), ("label", "frontier", 0)),
    (_g("pass", "infra", "pass", "pass"), ("run", "glm", 1)),          # infra is no attempt: one more run
])
def test_ds4_rule(runs, expect):
    assert calib.ds4_plan(runs, _cfg()) == expect


def test_ds4_counts_pending_runs():
    pend = [dict(_r("glm", None), outcome=None) for _ in range(3)]
    assert calib.ds4_plan(_g("pass") + pend, _cfg()) == ("wait", None, 0)
    assert calib.ds4_plan(pend[:1], _cfg()) == ("run", "glm", 3)


def test_ds4_ignores_runs_of_another_policy_or_package():
    old = [dict(who="glm", outcome="pass", minutes=10)] * 3                       # sequential 2 h runs
    small = [dict(_r("glm", "pass"), limits=dict(LIMITS, agent_sec=7200.0))]
    assert calib.ds4_plan(old + small + _g("pass"), _cfg()) == ("run", "glm", 3)


def test_ds4_parks_an_infra_streak():
    # one launch wave is one infra attempt: infra_retries 4 parks on the fifth all-infra wave
    runs = [_r("glm", "infra", wave=w) for w in range(1, 6)]
    assert calib.ds4_plan(runs, _cfg(infra_retries=4))[1] == "parked:infra"


def test_ds4_flags():
    cfg = _cfg()
    assert calib.ds4_flags(_g("pass", "pass", "fail", "fail") + _t("fail", "fail"), cfg, "medium") == ["opus_0of2"]
    to = _t("fail", "fail", trial={"exception": "AgentTimeoutError"})
    assert calib.ds4_flags(_g("fail") * 4 + to, cfg, "frontier") == ["opus_timeouts_2"]


def test_sequential_rule_unchanged():
    cfg = load_config(None, {"calib": {"student_runs_on_first_pass": 3}})
    assert calib.next_action([dict(who="glm", outcome="fail", minutes=5)], cfg) == ("run", "teacher")
    assert calib.next_action([dict(who="glm", outcome="pass", minutes=5)] * 3, cfg) == ("label", "easy")


# ------------------------------------------------------------------ package limits
def test_package_limits_follow_config():
    cfg = _cfg()
    toml = package.TASK_TOML.format(task_id="x", desc='"d"', keywords="[]", domain='""', field='""', form='""',
                                    expert_h=1.0, verifier_sec=60.0, agent_sec=28800.0, cpus=package.task_cpus(cfg),
                                    memory_mb=package.task_memory_mb(cfg), verifier_network="", agent_network="",
                                    env_network="")
    assert "cpus = 4\n" in toml and "memory_mb = 8192\n" in toml
    assert "OMP_NUM_THREADS=4" in package.dockerfile(cfg)
    note = package.instruction_text(cfg, {"form": "PROG"}, "do it\n")
    assert "on 4 CPU cores" in note


@pytest.mark.parametrize("text,gone,kept", [
    ("Intro.\n\n**Time budget:** about 2 hours.\n\n## Data\n", "Time budget", "## Data"),
    ("You have about **2 hours**. The image provides numpy.\n", "2 hours", "The image provides numpy."),
    ("Solve it. Time budget: about 2 h.\n", "2 h", "Solve it."),
    ("Rules.\n\n## Time budget\n\nAbout 2 hours.\n\n<!-- tbsgen:verifier-time -->\n", "About 2 hours",
     "<!-- tbsgen:verifier-time -->"),
    ("You have a 2 h time budget.\nGo.\n", "time budget", "Go."),
    ("Each hidden run must finish well under the time budget.\n", "time budget", "time limit"),
    ("All hidden runs share a total time budget of 600 s.\n", "~", "600 s"),            # the verifier's, kept
    ("A block ends when its time budget (`block_seconds`) is used up.\n", "~", "block_seconds"),
])
def test_strip_time_budget(text, gone, kept):
    out = package.strip_time_budget(text)
    assert (gone == "~" and out == text) or gone not in out
    assert kept in out


def test_instruction_without_budget_only_when_configured():
    text = "Do it. Time budget: about 2 hours.\n"
    assert "Time budget" in package.instruction_text(load_config(None, {}), {}, text)
    cfg = load_config(None, {"package": {"no_time_budget": True}})
    assert "Time budget" not in package.instruction_text(cfg, {}, text)


# ------------------------------------------------------------------ the S9 stage
def _ds4_env(tmp_path, **kw):
    P, ids, counter, jobs = _env(tmp_path, policy="ds4", max_concurrent_jobs=8, **kw)
    P.cfg["package"].update(agent_hours=8, task_cpus=4, task_memory_mb=8192)
    for iid in ids:
        P.store.item(iid).p("pkg", "task.toml").write_text(TOML)
    return P, ids, counter, jobs


def test_s9_launches_four_students_then_two_teachers_then_medium(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.run()
    runs = _runs(P, iid)
    assert [r["who"] for r in runs] == ["glm"] * 4 and counter.read_text().count("x") == 4
    assert all(r["policy"] == "ds4" and r["limits"] == LIMITS for r in runs)
    assert len({r["job_name"] for r in runs}) == 4
    for r, rew in zip(runs, (1.0, 1.0, 0.0, 1.0)):
        _finish(jobs, r["job_name"], reward=rew, cost=1.0)
    for _ in range(5):
        watch_tick(P, only=[iid])
    runs = _runs(P, iid)
    assert [r["who"] for r in runs] == ["glm"] * 4 + ["teacher"] * 2 and counter.read_text().count("x") == 6
    for r in runs[4:]:
        _finish(jobs, r["job_name"], reward=0.0, cost=3.0)
    for _ in range(3):
        watch_tick(P, only=[iid])
    st = P.store.item(iid).state
    assert st["calib_label"] == "medium"
    assert st["calib_counts"] == dict(ds_pass=3, ds_n=4, opus_pass=0, opus_n=2, policy="ds4:8h:4c:8192m",
                                      flags=["opus_0of2"])
    summ = json.loads(P.store.item(iid).p("calib", "summary.json").read_text())
    assert summ["label"] == "medium" and len(summ["runs"]) == 6 and all(r["job_dir"] for r in summ["runs"])
    idx = (P.store.root / "calib-index.jsonl").read_text().splitlines()
    assert json.loads(idx[-1])["item_id"] == iid


def test_s9_easy_is_dropped_and_its_runs_are_kept(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.run()
    for r in _runs(P, iid):
        _finish(jobs, r["job_name"], reward=1.0, cost=1.0)
    for _ in range(5):
        watch_tick(P, only=[iid])
    st = P.store.item(iid).state
    assert st["status"] == "dropped" and st["calib_label"] == "easy" and "ds4" in st["reason"]
    assert counter.read_text().count("x") == 4                                  # no teacher run
    assert all((jobs / r["job_name"]).is_dir() for r in _runs(P, iid))


def test_s9_respects_the_slot_cap(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.cfg["calib"]["max_concurrent_jobs"] = 3
    P.run()
    assert len(_runs(P, iid)) == 3 and P.store.item(iid).state["status"] == "waiting"
    _finish(jobs, _runs(P, iid)[0]["job_name"], reward=1.0, cost=1.0)
    for _ in range(3):
        watch_tick(P, only=[iid])
    assert len(_runs(P, iid)) == 4


def test_s9_sends_an_old_package_back_to_pkg(tmp_path):
    P, [iid], counter, jobs = _ds4_env(tmp_path)
    P.store.item(iid).p("pkg", "task.toml").write_text(TOML.replace("28800.0", "7200.0"))
    from tbsgen.stages_b import s9
    s9(P, P.store.item(iid))
    st = P.store.item(iid).state
    assert st["stage"] == "PKG" and counter.exists() is False


def test_ds4_skip_prior_easy_drops_unchanged_and_keeps_revised(tmp_path):
    """ds4_skip_prior_easy skips 4x student reruns on unchanged prior-easy items (e.g. policy migration / repackage)
    but never skips items revised in S8, manually reset, superseded by a harder label, or switched to a new student."""
    P, [iid], counter, jobs = _ds4_env(tmp_path, ds4_skip_prior_easy=True)
    it = P.store.item(iid)
    # Unchanged prior-easy migrated from sequential policy -> dropped immediately with 0 launches
    it.state["history"] = [
        {"stage": "S9", "result": "goto", "to": "S9R", "reason": "label:easy"},
        {"stage": "S9R", "result": "regate", "to": "S9", "reason": "probe_policy_migration"},
    ]
    it.save()
    P.step(it)
    st = it.load().state
    assert st["status"] == "dropped" and st["calib_label"] == "easy"
    assert "prior easy unchanged" in st["reason"]
    assert not counter.exists() and not it.p("calib", "runs.json").exists()

    # Same history, but after an S8 review revision -> must NOT skip; launches ds4 students normally
    (tmp_path / "rev").mkdir()
    P2, [iid2], counter2, jobs2 = _ds4_env(tmp_path / "rev", ds4_skip_prior_easy=True)
    it2 = P2.store.item(iid2)
    it2.state["history"] = [
        {"stage": "S9", "result": "goto", "to": "S9R", "reason": "label:easy"},
        {"stage": "S9R", "result": "goto", "to": "S8", "reason": "review r1: revise (I1)"},
        {"stage": "S8", "result": "goto", "to": "S6A_run", "reason": "review revision 1"},
    ]
    it2.save()
    P2.step(it2)
    assert it2.load().state["status"] == "waiting" and counter2.read_text().count("x") == 4

    # Operator manual_reset -> must NOT skip
    cfg_on = _cfg(ds4_skip_prior_easy=True)
    st_reset = {"history": [
        {"stage": "S9", "result": "goto", "to": "S9R", "reason": "label:easy"},
        {"stage": "S9", "result": "manual_reset", "to": "S9"},
    ]}
    assert not calib.prior_easy_unchanged(st_reset, [], [], cfg_on)

    # Superseded by a later hard label -> must NOT skip
    st_hard = {"history": [
        {"stage": "S9", "result": "goto", "to": "S9R", "reason": "label:easy"},
        {"stage": "S9", "result": "goto", "to": "S9R", "reason": "label:hard"},
        {"stage": "S9R", "result": "regate", "to": "S9", "reason": "probe_policy_migration"},
    ]}
    assert not calib.prior_easy_unchanged(st_hard, [], [], cfg_on)

    # Different prior student model -> must NOT skip
    st_easy = {"history": [{"stage": "S9", "result": "goto", "to": "S9R", "reason": "label:easy"}]}
    other_model = [dict(who="glm", model="other-student", outcome="pass", ts=1.0)]
    assert not calib.prior_easy_unchanged(st_easy, other_model, [], cfg_on)

    # Existing decisive ds4 run on current package -> must NOT skip
    assert not calib.prior_easy_unchanged(st_easy, _g("fail"), _g("fail"), cfg_on)

    # Disabled by default -> must NOT skip
    assert not calib.prior_easy_unchanged(st_easy, [], [], _cfg())


def test_review_and_s8_prompts_forbid_algorithm_recipe_leakage():
    """S8 revision and S9R review prompts forbid turning instruction.md into a step-by-step recipe of solve.py."""
    from tbsgen import prompts, review
    assert "step-by-step recipe" in review.REVIEW_PROMPT
    assert "core_invalid" in review.REVIEW_PROMPT
    assert "numbered solution steps" in prompts.S8_REVIEW
    assert "do NOT soften any legitimate scientific difficulty" in prompts.S8_REVIEW
