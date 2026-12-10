from pathlib import Path
import copy
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tbsgen import codeagent, lessons, prompts_code, stages_a
from tbsgen.budget import BudgetStop, Ledger
from tbsgen.config import load_config
from tbsgen.models import ModelError
from tbsgen.state import Store
from test_s5g_spec_check import _image_spec


def test_default_contract():
    assert hashlib.sha256(prompts_code.S5G_AUTHOR.encode()).hexdigest() == "ec3b112c4d666014693183188b34afade60b2a4f702a9c528a3156544cd16865"
    assert hashlib.sha256(prompts_code.LEGACY_AUTHOR.encode()).hexdigest() == "54d3363b6838609fe823aa143d512f7b4be4f598fedaa0c58d0b2aab91594b91"


@pytest.mark.parametrize("error", [BudgetStop("daily"), ModelError("server", "503"), None])
def test_repair_preserves_contract(tmp_path, error):
    store = Store(tmp_path)
    item = store.item("item")
    candidate = _image_spec()
    version = prompts_code.CODE_PROMPT_VERSION
    stages_a.prepare_authored_spec(candidate, version, True, True)
    spec = copy.deepcopy(candidate)
    spec["depgraph"]["nodes"].pop()
    candidate["metrics"][0]["name"] = "changed"

    def chat(*args, stage, **kw):
        if error:
            raise error
        return SimpleNamespace(text=json.dumps(candidate), stop_reason="end_turn", usage={}, usd=0, model="test")

    p = SimpleNamespace(client=lambda role: SimpleNamespace(chat=chat), cfg=load_config(), store=store,
                        ledger=Ledger(tmp_path / "ledger.sqlite", load_config()))
    args = (p, item, spec, ["no deliverable node"], tmp_path, {}, version, True, True)
    if error:
        with pytest.raises(stages_a.RepairPaused if isinstance(error, ModelError) else type(error)):
            stages_a._repair_authored_spec(*args)
    else:
        assert stages_a._repair_authored_spec(*args) is None


def test_stop_lint_blocks(tmp_path):
    checker = tmp_path / "self_check.py"
    checker.write_text(lessons.self_check_script())
    tests = tmp_path / "task/tests"
    tests.mkdir(parents=True)
    (tests / "grader.py").write_text('subprocess.run(["python", entry], start_new_session=False)\n')
    script = codeagent.STOP_HOOK_SCRIPT.format(need="[]", image_outputs="True", lint_check="")
    script = script.replace("/app/out", str(tmp_path)).replace("/work/contract", str(tmp_path))
    script = script.replace("/tmp/.tbsgen_stop_blocks", str(tmp_path / "counter"))
    result = subprocess.run([sys.executable, "-c", script], input="{}", capture_output=True, text=True, check=True)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block" and "S3" in decision["reason"]


def test_author_defaults():
    cfg = load_config()
    assert cfg["code"]["spec_repair"] is False
    assert cfg["code"]["stop_hook"] is False
    assert cfg["gates"]["skip_advisory_on_blocking_fail"] is False


@pytest.mark.parametrize("images,enabled", [(False, True), (True, False), (True, True)])
def test_staged_author_opt_ins(tmp_path, monkeypatch, images, enabled):
    from test_codeagent import _agent_item
    from tbsgen.state import read_json

    p, it, _ = _agent_item(tmp_path, monkeypatch, {}, stage="S5G")
    p.cfg["taskimage"]["enabled"] = images
    p.cfg["code"].update(context_hygiene=enabled, stop_hook=enabled)
    p.step(it)
    rec = read_json(it.p("S5G/run.json"))
    tree = it.p("S5G/task")
    active = images and enabled
    assert (tree / "environment/work/contract/stop_check.py").is_file() == active
    assert ("Context and token hygiene" in (tree / "instruction.md").read_text()) == active
    version = "cg-v10.1-lessons-context" if active else (
        prompts_code.CODE_PROMPT_VERSION if images else prompts_code.LEGACY_CODE_PROMPT_VERSION)
    assert rec["prompt_version"] == version
    assert version in (tree / "environment/work/contract/check_spec.py").read_text()


def test_default_staged_task_matches_base(tmp_path):
    import types

    # Execute the pinned base task writer on identical inputs, then compare every staged file.
    base = types.ModuleType("tbsgen.base_codeagent")
    base.__package__ = "tbsgen"
    # pinned copy of the base writer (CI checks out a shallow clone, so `git show 2bc9be9:...` is unavailable)
    source = (Path(__file__).parent / "fixtures" / "base_2bc9be9_codeagent.py.txt").read_bytes()
    exec(compile(source, "base_codeagent.py", "exec"), base.__dict__)
    item = Store(tmp_path / "run").item("example")
    item.save()
    item.p("fulltext.txt").write_text("paper")
    item.p("S4c").mkdir()
    item.p("S4c/setup.sh").write_text("diagnostic")
    item.p("S4c/HOWTO.md").write_text("setup instructions")
    cfg = load_config(overrides={"taskimage": {"enabled": True}})
    def stage(module, target):
        work = tmp_path / "inputs"
        module.stage_inputs(cfg, item, work, with_contract=True)
        module.build_agent_task(cfg, "S5G", item.item_id, work, target, "instruction",
                                ["spec.json"], 30, image_outputs=True)
        return {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file()}
    assert stage(codeagent, tmp_path / "actual") == stage(base, tmp_path / "base")


@pytest.mark.parametrize("edit", ["node", "edge", "replay", "price", "uncertain", "received"])
def test_spec_repair_scope_and_restart(tmp_path, edit, monkeypatch):
    store = Store(tmp_path)
    item = store.item("example")
    good = _image_spec()
    version = prompts_code.CODE_PROMPT_VERSION
    stages_a.prepare_authored_spec(good, version, True, True)
    spec = copy.deepcopy(good)
    spec["depgraph"]["nodes"] = [n for n in spec["depgraph"]["nodes"] if n.get("kind") != "deliverable"]
    if edit == "node":
        next(n for n in good["depgraph"]["nodes"] if n["kind"] != "deliverable")["description"] = "different task"
    elif edit == "edge":
        spec["depgraph"]["edges"].append(["missing", "missing"])
        good["depgraph"]["edges"].pop(0)
    calls = []
    def chat(*args, **kwargs):
        calls.append(kwargs)
        if edit == "uncertain" and len(calls) == 1:
            raise KeyboardInterrupt
        return SimpleNamespace(text=json.dumps(good), stop_reason="end_turn", usage={}, usd=1, model="test")
    p = SimpleNamespace(client=lambda role: SimpleNamespace(chat=chat), cfg=load_config(), store=store,
                        ledger=Ledger(tmp_path / "ledger.sqlite", load_config()))
    args = (p, item, spec, stages_a.validate_spec(spec, p.cfg), tmp_path, {"job_name": "j"}, version, True, True)
    source = tmp_path / "_spec/spec.json"
    source.parent.mkdir()
    source.write_bytes(json.dumps(spec, indent=1).replace("\n", "\r\n").encode())
    if edit in ("received", "uncertain"):
        with monkeypatch.context() as m:
            if edit == "received":
                def crash(*args):
                    raise KeyboardInterrupt
                m.setattr(stages_a, "extract_json", crash)
            with pytest.raises(KeyboardInterrupt):
                stages_a._repair_authored_spec(*args)
        result = stages_a._repair_authored_spec(*args)
        assert result
        assert len(calls) == (1 if edit == "received" else 2)
        return
    result = stages_a._repair_authored_spec(*args)
    if edit in ("node", "edge"):
        assert result is None
    elif edit == "price":
        assert calls[0]["require_price"]
    else:
        assert result and stages_a._repair_authored_spec(*args) == result
        assert len(calls) == 1
        receipt = json.loads(item.p("S5G_spec_repair.json").read_text())
        assert receipt["identity"]["original_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        source.write_text(json.dumps(spec))
        with pytest.raises(stages_a.RepairPaused, match="job allowance"):
            stages_a._repair_authored_spec(*args)
        assert len(calls) == 1


def test_two_transient_spec_errors_retryable(tmp_path, monkeypatch):
    from tbsgen import pipeline, retry
    cfg = load_config(overrides={"run": {"root": str(tmp_path)}, "code": {"spec_repair": True}})
    p = pipeline.Pipeline(cfg)
    it = p.store.item("example")
    it.goto("S5G", "repair")
    def fail(*args):
        raise ModelError("server", "503")
    monkeypatch.setitem(pipeline.HANDLERS, "S5G", fail)
    for _ in range(2):
        assert p.step(it.load()) == "error"
    assert retry.classify_item(it.load(), cfg) == "model_error"
    start = 1_700_000_000
    retry.sweep(p, now=start, force=True)
    retry.sweep(p, now=start + 601, force=True)
    assert it.load().state["status"] == "active"
    assert "err:S5G" not in it.state["attempts"]


@pytest.mark.parametrize("stage", ["S5G", "S6I"])
def test_disabled_repair_preserves_retry_policy(stage):
    from tbsgen import retry
    assert retry.policy_for(stage, "parked", f"model_error:{stage}:server", load_config()) is None
