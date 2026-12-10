from tbsgen import stages_b
from tbsgen.state import write_json
from test_calib_ds4_review import _ds4_env


def test_invalid_item_keeps_job_slots(tmp_path):
    P, [iid], _, _ = _ds4_env(tmp_path)
    it = P.store.item(iid)
    for folder, who in [("review", "review"), ("calib", "teacher")]:
        write_json(it.p(folder, "runs.json"), [dict(who=who, state="reserved", job_name=who)])
    it.p("state.json").write_text("{")
    assert P.store.items() == []
    assert sorted(stages_b._occupied_slots(P)) == [("review", "review"), ("teacher", "teacher")]
    P.cfg["calib"]["max_concurrent_jobs"] = 2
    assert "2/2" in stages_b._slots_full(P, who="teacher")
    P.cfg["concurrency"] = {"pools": {"opus": {"cap": 2}}}
    assert stages_b._slots_full(P, who="teacher") == "pool opus full (2/2)"
