import pytest

from tbsgen import stages_b
from tbsgen.state import write_json
from test_calib_ds4_review import _ds4_env
from test_calib_findings import _stale_gate


@pytest.mark.parametrize("extra", [
    dict(status="parked", reason="model_error:S8:server"),
    dict(status="active", thresholds_locked=True, post_revision=True, review_revisions=2,
         revision_feedback="reference fails a locked threshold after the revision: public_err_p2"),
])
def test_migration_preserves_routed_revision(tmp_path, extra, monkeypatch):
    P, [iid], _, _ = _ds4_env(tmp_path)
    it = P.store.item(iid)
    it.state.update(stage="S8", review_round=2, repair_from="review:r2", **extra)
    _stale_gate(it)
    assert stages_b.migrate_probe_report(P, it) is False
    assert it.load().state["repair_from"] == "review:r2"
    for key in ("revision_feedback", "review_revisions"):
        assert it.state.get(key) == extra.get(key)

    # Resume the parked model-error case as a normal S8 retry.
    it.state["status"] = "active"
    it.save()
    write_json(it.p("review/verdict.json"), dict(round=2, _normalized=dict(verdict="revise", issues=[])))
    write_json(it.p("_spec/spec.json"), dict(depgraph={}))
    prompts = []

    def patch(pipeline, item, prompt):
        prompts.append(prompt)
        return {"instruction.md": "revised statement"}

    monkeypatch.setattr(stages_b, "_request_revision_patch", patch)
    monkeypatch.setattr(stages_b.review, "revision_review", lambda *_: {"ok": True})
    stages_b.s8(P, it)
    assert it.p("task/instruction.md").read_text() == "revised statement"
    assert it.state["stage"] == "S6A_run"
    assert it.state["review_revisions"] == extra.get("review_revisions", 0) + 1
    assert extra.get("revision_feedback", "") in prompts[0]
    assert it.state["regates"][-1]["probe_report_id"].startswith("attempt-1:")
