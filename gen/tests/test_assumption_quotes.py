"""assumptions_stated: format-only differences pass, rewording fails; S6C / S8 / review revisions are told the exact
S5G quotes S7 checks (a paraphrase of a correctly disclosed assumption dropped 6 papers on 2026-11-27)."""
import json
from types import SimpleNamespace

from tbsgen import stages_b
from tbsgen.config import load_config
from tbsgen.statement import assumptions_stated, quote_block, quote_key, stated_quotes

A = dict(assumption="match rule", stated=True,
         where="take the predicted nucleus that contains the\n  largest number of its particles")


def test_markdown_and_typography_do_not_hide_a_quote():
    assert not assumptions_stated("Gravity: it points **down** and has norm 9.81 m/s^2.",
                                  [dict(A, where="it points **down** and has norm 9.81")])
    assert not assumptions_stated("Gravity: it points down and has norm 9.81.",
                                  [dict(A, where="it points **down** and has norm 9.81")])
    # the real 2026-11-27 case (doi-5837...): the quote opens a list item, so S6C capitalized it
    assert not assumptions_stated("   - It points **down** and has norm 9.81 m/s\u00b2.",
                                  [dict(A, where="it points **down** and has norm 9.81")])
    assert not assumptions_stated("the rectifier ReLU(z) = max(z, 0) (named in meta.json)",
                                  [dict(A, where="the rectifier `ReLU(z) = max(z, 0)` (named in `meta.json`)")])
    assert not assumptions_stated("the water\u2019s sound speed", [dict(A, where="the water's sound speed")])
    assert not assumptions_stated("each crystallite: *take the predicted nucleus that contains the largest number "
                                  "of its particles*.", [A])


def test_reworded_quote_still_fails():
    # the real S6C rewrite of 2026-11-27 (doi-ed0a...): same meaning, different words -> the gate keeps failing
    text = "each true crystallite is matched to *the predicted nucleus that contains the largest number of its particles*"
    assert assumptions_stated(text, [A]) == [A["where"]]
    assert assumptions_stated("standard deviation", [dict(A, where="Gaussian additive error with std")])
    assert assumptions_stated("Other noise", [dict(A, where="Additive Gaussian noise")])


def test_quote_key_keeps_words_and_math():
    assert quote_key("`z = e + s\u00b7\u03b4\u00b7y`") == "z = e + s\u00b7\u03b4\u00b7y"
    assert quote_key("a \u2212 b") == "a - b" and quote_key("Sigma_w") == "sigmaw"


def test_quote_block_lists_only_stated_quotes():
    spec_a = [A, dict(assumption="noise", stated=False, where="recovered from data: residual variance"),
              dict(assumption="bad", stated=True, where="  ")]
    assert stated_quotes(spec_a) == [" ".join(A["where"].split())]
    blk = quote_block(spec_a)
    assert "take the predicted nucleus that contains the largest number of its particles" in blk
    assert "recovered from data" not in blk and "word for word" in blk
    assert quote_block([]) == "" and quote_block(None) == ""


def _item(tmp_path, blocking):
    (tmp_path / "gates").mkdir()
    (tmp_path / "gates" / "attempt-1.json").write_text(json.dumps(dict(
        gates={"assumptions_stated": False}, blocking=blocking,
        details={"assumptions_stated": [A["where"]]})))
    (tmp_path / "_spec").mkdir()
    (tmp_path / "_spec" / "spec.json").write_text(json.dumps(dict(depgraph={}, generator_assumptions=[A])))
    (tmp_path / "task").mkdir()
    (tmp_path / "task" / "instruction.md").write_text("statement\n")
    saved = {}
    it = SimpleNamespace(state=dict(repair_from="gates:" + ",".join(blocking)), item_id="doi-x",
                         p=lambda *a: tmp_path.joinpath(*a), save=lambda: None,
                         goto=lambda *a: saved.setdefault("goto", a), finish=lambda *a, **k: saved.setdefault("finish", a))
    return it, saved


def _run_s8(tmp_path, monkeypatch, blocking):
    it, saved = _item(tmp_path, blocking)
    seen = {}

    class Client:
        def chat(self, system, user, **kw):
            seen["user"] = user
            return SimpleNamespace(text="", stop_reason="end_turn")
    monkeypatch.setattr(stages_b, "save_raw", lambda *a, **k: None)
    P = SimpleNamespace(cfg=load_config(None), client=lambda role: Client())
    stages_b.s8(P, it)
    return seen["user"], saved


def test_s8_repair_prompt_names_the_exact_quotes(tmp_path, monkeypatch):
    user, saved = _run_s8(tmp_path, monkeypatch, ["assumptions_stated"])
    assert "take the predicted nucleus that contains the largest number of its particles" in user
    assert "word for word" in user and saved["goto"][0] == "S8"     # empty patch -> rejected, as before


def test_s8_repair_prompt_without_the_gate_is_unchanged(tmp_path, monkeypatch):
    user, _ = _run_s8(tmp_path, monkeypatch, ["effort_floor_x"])
    assert "word for word" not in user


def test_s6c_prompt_names_the_exact_quotes(tmp_path, monkeypatch):
    seen = {}

    def chat_files(P, it, role, stage, user, need, **kw):
        seen["user"] = user
        return {}, []
    monkeypatch.setattr(stages_b, "chat_files", chat_files)
    (tmp_path / "_spec").mkdir()
    (tmp_path / "_spec" / "spec.json").write_text(json.dumps(dict(depgraph={}, generator_assumptions=[A])))
    (tmp_path / "thresholds.json").write_text(json.dumps(dict(thresholds={"m": dict(threshold=1.0, direction="max")})))
    (tmp_path / "S6A_measure.json").write_text(json.dumps(dict(ref={}, mid={}, naive={})))
    (tmp_path / "task" / "tests").mkdir(parents=True)
    fin = {}
    it = SimpleNamespace(state={}, item_id="doi-x", p=lambda *a: tmp_path.joinpath(*a), save=lambda: None,
                         finish=lambda *a, **k: fin.setdefault("finish", a))
    stages_b.s6c(SimpleNamespace(cfg=load_config(None)), it)
    assert "take the predicted nucleus that contains the largest number of its particles" in seen["user"]
    assert fin["finish"][1] == "s6c_missing_files"


def test_rejected_patch_archived_as_data(tmp_path, monkeypatch):
    target = tmp_path / "sentinel"
    target.write_text("original")
    patch = {str(target): "replacement"}
    monkeypatch.setattr(stages_b, "parse_files", lambda *a, **kw: patch)
    _run_s8(tmp_path, monkeypatch, ["oracle"])
    assert target.read_text() == "original"
    assert json.loads((tmp_path / "repair/round-1/rejected.json").read_text()) == patch


def test_environment_repair_invalidates_receipt(tmp_path, monkeypatch):
    it, saved = _item(tmp_path, ["oracle"])
    it.state.update(image_kind="task", image_digest="old")
    env = it.p("task", "environment")
    env.mkdir()
    (env / "requirements.txt").write_text("old")
    it.p("S6I_image.json").write_text('{"ok": true}')
    monkeypatch.setattr(stages_b, "parse_files", lambda *a, **kw: {"environment/requirements.txt": "new"})
    monkeypatch.setattr(stages_b, "save_raw", lambda *a: None)
    client = SimpleNamespace(chat=lambda *a, **kw: SimpleNamespace(text="", stop_reason="end_turn"))
    stages_b.s8(SimpleNamespace(cfg=load_config(None), client=lambda role: client), it)
    assert saved["goto"][0] == "S6I"
    assert not it.state.get("image_digest") and not it.p("S6I_image.json").exists()


def test_resume_accepted_environment_patch(tmp_path, monkeypatch):
    import pytest
    it, saved = _item(tmp_path, ["oracle"])
    env = it.p("task/environment")
    env.mkdir()
    req = env / "requirements.txt"
    req.write_text("old")
    it.p("S6I_image.json").write_text("{}")
    calls = []
    def chat(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(text="", stop_reason="end_turn")
    cfg = load_config(None)
    cfg["gates"]["max_repair_rounds"] = 1
    p = SimpleNamespace(cfg=cfg, client=lambda role: SimpleNamespace(chat=chat))
    monkeypatch.setattr(stages_b, "parse_files", lambda *a, **kw: {"environment/requirements.txt": "new"})
    monkeypatch.setattr(stages_b, "save_raw", lambda *a: None)
    apply = stages_b.repair.apply
    def interrupted(dest, patch):
        if dest == it.p("task"):
            raise InterruptedError()
        return apply(dest, patch)
    monkeypatch.setattr(stages_b.repair, "apply", interrupted)
    with pytest.raises(InterruptedError):
        stages_b.s8(p, it)
    monkeypatch.setattr(stages_b.repair, "apply", apply)
    stages_b.s8(p, it)
    assert saved.get("goto", (None,))[0] == "S6I"
    assert calls == [1] and req.read_text() == "new" and not it.p("S6I_image.json").exists()
