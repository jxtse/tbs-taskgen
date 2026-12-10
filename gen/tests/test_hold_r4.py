from tbsgen import stages_b
from tbsgen.state import write_json
from test_calib_ds4_review import _ds4_env
from test_calib_findings import _stale_gate
from test_calib_s9 import _finish, _runs


def test_bad_finished_sibling_does_not_starve_next(tmp_path):
    P, [iid], _, jobs = _ds4_env(tmp_path)
    P.run()
    it = P.store.item(iid)
    runs = _runs(P, iid)
    runs[0].update(state="remote_unknown", remote_route=True)
    write_json(it.p("calib/runs.json"), runs)
    _stale_gate(it)
    write_json(jobs / runs[1]["job_name"] / "result.json", {"finished_at": "today"})
    _finish(jobs, runs[2]["job_name"], reward=1, cost=2)
    assert P.step(it) == "ok"
    assert _runs(P, iid)[2]["cost_usd"] == 2
    assert P.step(it.load()) == "skipped"
    assert runs[1]["job_name"] in stages_b.running_jobs(P)
