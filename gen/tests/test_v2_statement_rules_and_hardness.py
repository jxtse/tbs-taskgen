"""Tests for V2 statement rules (hidden thresholds, no solving recipes, word limit),
frontier-hardness lessons (D6/D7/T5), and S6B exact-zero threshold headroom."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tbsgen import fakes, gates, lessons, package, prompts, prompts_code, spec, stages_b, statement
from tbsgen.config import load_config


# ------------------------------------------------------------------ thresholds_hidden
def test_thresholds_leaked_catches_numeric_pass_lines_and_masks_values():
    th = {
        "hidden_rmse": {"threshold": 0.042, "direction": "<="},
        "hidden_recall": {"threshold": 0.91, "direction": ">="},
        "coverage": {"threshold": 1.0, "direction": ">="},
    }
    bad = (
        "# Task\n"
        "## Pass criteria\n"
        "- `hidden_rmse` <= 0.042\n"
        "- `hidden_recall` must reach at least 91%\n"
        "- `coverage` >= 1.0\n"
    )
    leaked = statement.thresholds_leaked(bad, th)
    assert len(leaked) == 3, leaked
    assert all("0.042" not in x and "91" not in x and "1.0" not in x for x in leaked)
    assert all("<NUMBER>" in x for x in leaked)


def test_thresholds_leaked_allows_clean_definitions_and_physical_constants():
    th = {
        "hidden_rmse": {"threshold": 0.042, "direction": "<="},
        "hidden_recall": {"threshold": 0.91, "direction": ">="},
        "coverage": {"threshold": 1.0, "direction": ">="},
    }
    clean = (
        "# Task\n"
        "The instrument records 1.0 s exposures with baseline offset 0.042 mV and requires at least 1 row per ID.\n"
        "## Evaluation metrics\n"
        "- `hidden_rmse` (lower is better): root-mean-square error against hidden truth.\n"
        "- `hidden_recall` (higher is better): fraction of true events recovered.\n"
        "- `coverage` (higher is better): fraction of valid finite predictions.\n"
    )
    assert statement.thresholds_leaked(clean, th) == []


def test_verifier_time_note_never_triggers_thresholds_leaked():
    cfg = load_config()
    packed = package.instruction_text(cfg, {"form": "PROG"}, "# Task\nEstimate the drift.\n")
    th = {"hidden_runtime_sec": {"threshold": 780.0, "direction": "<="}}
    assert statement.thresholds_leaked(packed, th) == []


def test_fake_instruction_passes_thresholds_hidden():
    th = {"amp_median_rel_error": {"threshold": 0.012, "direction": "<="},
          "rate_p90_rel_error": {"threshold": 0.15, "direction": "<="},
          "coverage": {"threshold": 0.98, "direction": ">="}}
    ins = fakes.instruction(th)
    assert statement.thresholds_leaked(ins, th) == []
    assert statement.statement_recipe_issues(ins) == []
    assert statement.statement_length_issues(ins) == []


# ------------------------------------------------------------------ statement_no_recipe & length
def test_statement_recipe_issues_catches_recipes_advice_and_lib_restrictions():
    bad = (
        "# Task\n"
        "Step 1: Whiten the trace using a band-pass filter.\n"
        "We recommend using ridge regression with cross-validation.\n"
        "Your script may use only the Python standard library, numpy and scipy.\n"
    )
    found = statement.statement_recipe_issues(bad)
    rules = {f["rule"] for f in found}
    assert rules == {"step_recipe", "solving_advice", "library_restriction"}, found

    # Contiguous 3-step procedural recipe without explicit "Step N"
    proc3 = (
        "# Task\n"
        "1. Filter the raw traces to remove baseline drift.\n"
        "2. Normalize each channel by its median absolute deviation.\n"
        "3. Fit a joint nonlinear model across all channels.\n"
    )
    assert [f["rule"] for f in statement.statement_recipe_issues(proc3)] == ["step_recipe"] * 3

    # Procedural steps under a Method heading
    under_method = (
        "# Task\n"
        "## Method\n"
        "1. Whiten each spectrum before peak detection.\n"
    )
    assert [f["rule"] for f in statement.statement_recipe_issues(under_method)] == ["step_recipe"]


def test_statement_recipe_issues_allows_numbered_task_objectives_and_scoring():
    clean = (
        "# Task\n"
        "Given the raw scans in `/app/data`, perform two analyses:\n"
        "1. Estimate the rigid transform mapping the source scan onto the target scan.\n"
        "2. Estimate the common drift velocity of the particles.\n"
        "## Scoring\n"
        "1. First compute the verifier metric on `/app/output/predictions.csv`.\n"
    )
    assert statement.statement_recipe_issues(clean) == []


def test_statement_word_count_strips_harness_notes_and_footer():
    body = " ".join(["science"] * 695)
    cfg = load_config()
    packed = package.instruction_text(cfg, {"form": "PROG"}, f"<!-- canary -->\n{body}\n\n{statement._CI_FOOTER}\n")
    assert statement.statement_word_count(packed) == 695
    assert statement.statement_length_issues(packed, max_words=700) == []
    too_long = " ".join(["science"] * 705)
    assert statement.statement_length_issues(too_long, max_words=700) == ["705 words exceeds 700-word limit"]


# ------------------------------------------------------------------ gate policy & S8 slim hints
def test_gate_policy_blocks_thresholds_hidden_and_recipe_advises_length():
    cfg = load_config()
    assert {"thresholds_hidden", "statement_no_recipe"} <= gates.REVIEW_GATES
    pol_leaked = gates.gate_policy(cfg, {"thresholds_hidden": False})
    assert pol_leaked["blocking"] == ["thresholds_hidden"] and not pol_leaked["ok"]
    pol_recipe = gates.gate_policy(cfg, {"statement_no_recipe": False})
    assert pol_recipe["blocking"] == ["statement_no_recipe"] and not pol_recipe["ok"]
    # statement_length is advisory by default so long tasks are reported without dropping
    pol_len = gates.gate_policy(cfg, {"statement_length": False})
    assert pol_len["blocking"] == [] and pol_len["nonblocking"] == ["statement_length"] and pol_len["ok"]
    # opt-in blocking via gates.blocking works too
    cfg_strict = load_config(None, {"gates": {"blocking": cfg["gates"]["blocking"] + ["statement_length"]}})
    pol_strict = gates.gate_policy(cfg_strict, {"statement_length": False})
    assert pol_strict["blocking"] == ["statement_length"] and not pol_strict["ok"]


def test_slim_includes_fix_hints_for_new_statement_gates():
    rep = {
        "gates": {"thresholds_hidden": False},
        "blocking": ["thresholds_hidden"],
        "nonblocking": [],
        "details": {"thresholds_leaked": ["- `rmse` <= <NUMBER>"]},
    }
    slim = stages_b._slim(rep)
    assert slim["details"]["thresholds_leaked"] == ["- `rmse` <= <NUMBER>"]
    assert "numeric pass" in slim["fix_hint"]


# ------------------------------------------------------------------ lessons-v2 & prompt contract
def test_lessons_v2_and_prompts_updated(tmp_path):
    assert lessons.LESSONS_VERSION == "lessons-v2"
    assert {"D6", "D7", "T5"} <= set(lessons.BY_ID)
    assert prompts.PROMPT_VERSION.startswith("v2.11")
    assert "WITHOUT writing any numeric" in prompts.S6C_TESTS
    assert "[T5]" in prompts.S6C_TESTS and "[T5]" in prompts.S8_REPAIR
    assert "[D6]" in prompts_code.S5G_AUTHOR and "[D7]" in prompts_code.S5G_AUTHOR
    assert prompts_code.CODE_PROMPT_VERSION == "cg-v10-lessons-v2"
    assert prompts_code.LEGACY_CODE_PROMPT_VERSION == "cg-v6.1-lessons-v2"
    # Standalone self_check.py still executes and surfaces T5 advisories
    script = tmp_path / "self_check.py"
    script.write_text(lessons.self_check_script())
    out = tmp_path / "out"
    (out / "task" / "tests").mkdir(parents=True)
    (out / "task" / "tests" / "test_outputs.py").write_text("from _metrics import run_solution\n")
    (out / "task" / "instruction.md").write_text(
        "Step 1: Normalize the signal. We recommend ridge regression. "
        "Write /app/output/solution_cli.py (600 s limit).\n"
    )
    r = subprocess.run([sys.executable, str(script), str(out)], capture_output=True, text=True)
    assert r.returncode == 0
    findings = json.loads(r.stdout.rsplit("\n", 2)[0])
    assert any(f["lesson"] == "T5" for f in findings), findings


# ------------------------------------------------------------------ S6B exact-zero headroom guard
def test_s6b_exact_zero_ref_gets_real_headroom_against_macro_naive():
    cfg = load_config()
    sp = {"metrics": [{"name": "hidden_err", "direction": "<="}, {"name": "hidden_sep", "direction": "<="}]}
    meas = {
        "ref": {"0": {"hidden_err": 0.0, "hidden_sep": 0.05}},
        "mid": {"0": {"hidden_err": 0.0, "hidden_sep": 0.40}},
        "naive": {"0": {"hidden_err": 0.50, "hidden_sep": 0.60}},
    }
    th = spec.set_thresholds(sp, meas, cfg)
    assert th["status"] == "ok", th
    err = th["thresholds"]["hidden_err"]
    # Halfway between ref=0.0 and naive=0.50 -> 0.25 (real headroom, still rejects naive=0.50), not 1e-9!
    assert err["threshold"] == pytest.approx(0.25)
    assert err["naive_capped"] is True and err["ref_passes"] is True
    assert "noise_scale_warning" not in err
    # Disabling the guard restores the legacy 1e-9 behavior and flags noise_scale_warning
    cfg_off = load_config(None, {"thresholds": {"zero_ref_naive_headroom": False}})
    err_off = spec.set_thresholds(sp, meas, cfg_off)["thresholds"]["hidden_err"]
    assert err_off["threshold"] == pytest.approx(1e-9)
    assert err_off.get("noise_scale_warning") is True


# ------------------------------------------------------------------ deterministic S6C fast-path
def test_deterministic_s6c_renders_valid_pytest_and_skips_llm(tmp_path, monkeypatch):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from tbsgen.state import write_json

    (tmp_path / "_spec").mkdir(parents=True)
    write_json(tmp_path / "_spec/spec.json", {"depgraph": {"mid_drop": ["C1"], "naive_drop": ["C1", "C2"]}})
    th = {
        "hidden_rmse": {"threshold": 0.042, "direction": "<="},
        "hidden_recall": {"threshold": 0.91, "direction": ">="},
    }
    write_json(tmp_path / "thresholds.json", {"thresholds": th})
    write_json(tmp_path / "S6A_measure.json", {"ref": {}, "mid": {}, "naive": {}})
    task = tmp_path / "task"
    (task / "tests").mkdir(parents=True)
    (task / "baselines").mkdir(parents=True)
    (task / "instruction.md").write_text("# Clean instruction\n")
    (task / "tests/measure.py").write_text("def compute(): return {'hidden_rmse': 0.01, 'hidden_recall': 0.99}\n")
    (task / "baselines/exploit_const.py").write_text("print('shortcut')\n")

    advanced = []
    it = SimpleNamespace(
        state={}, item_id="doi-fast",
        p=lambda *a: tmp_path.joinpath(*a),
        save=lambda: None,
        advance=lambda *a: advanced.append(a),
        finish=lambda *a: (_ for _ in ()).throw(AssertionError(f"unexpected finish {a}")),
    )

    def fail_if_llm_called(*a, **kw):
        raise AssertionError("deterministic S6C must NOT invoke chat_files LLM!")

    monkeypatch.setattr(stages_b, "chat_files", fail_if_llm_called)
    cfg = load_config(None, {"gen": {"deterministic_s6c": True}})
    stages_b.s6c(SimpleNamespace(cfg=cfg), it)

    assert advanced == [("S6C", "S7")]
    assert it.state["s6c_mode"] == "deterministic"
    rendered = (task / "tests/test_outputs.py").read_text()
    ast.parse(rendered)
    assert "from measure import compute" in rendered
    assert "check('hidden_rmse', m['hidden_rmse'], 0.042, '<=')" in rendered
    assert "check('hidden_recall', m['hidden_recall'], 0.91, '>=')" in rendered
    # Statement untouched (zero quote drift)
    assert (task / "instruction.md").read_text() == "# Clean instruction\n"

    # Without an exploit baseline, falls back to LLM S6C cleanly
    (task / "baselines/exploit_const.py").unlink()
    assert stages_b._can_deterministic_s6c(cfg, task) is False


# ------------------------------------------------------------------ staged 2+2 ds4 early-stop & turbo config
def test_ds4_staged_batch_size_saves_half_students_on_easy():
    from tbsgen import calib

    limits = dict(agent_sec=28800.0, cpus=4, memory_mb=8192)
    cfg = load_config(None, {
        "calib": dict(
            policy="ds4",
            ds4_student_runs=4,
            ds4_student_batch_size=2,
            ds4_medium_min=2,
            ds4_keep_medium=False,
            ds4_student_early_stop=True,
        ),
        "package": dict(agent_hours=8, task_cpus=4, task_memory_mb=8192),
    })

    def g(*outs):
        return [dict(who="glm", outcome=o, minutes=30, policy="ds4", limits=limits) for o in outs]

    # Wave 1: launches only 2 students (not 4)
    assert calib.ds4_plan([], cfg) == ("run", "glm", 2)
    # While 2 are pending, wait
    assert calib.ds4_plan(g(None, None), cfg) == ("wait", None, 0)
    # 2/2 pass -> immediately settles as medium (dropped) without ever launching #3 and #4!
    assert calib.ds4_plan(g("pass", "pass"), cfg) == ("label", "medium", 0)
    # 1/2 pass -> launches Wave 2 (the remaining 2 students)
    assert calib.ds4_plan(g("pass", "fail"), cfg) == ("run", "glm", 2)
    # 0/2 pass -> launches Wave 2 (the remaining 2 students)
    assert calib.ds4_plan(g("fail", "fail"), cfg) == ("run", "glm", 2)
    # Invalid batch size rejected
    with pytest.raises(ValueError, match="ds4_student_batch_size"):
        load_config(None, {"calib": {"ds4_student_batch_size": 0}})


def test_tbs_prod_turbo_config_overlay_loads_cleanly():
    from pathlib import Path

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "tbs-prod-turbo.toml"
    cfg = load_config(cfg_path)
    assert cfg["sandbox"]["local_mounts"] is True
    assert cfg["gates"]["parallel_workers"] == 4
    assert cfg["gates"]["hidden_ref_cache"] is True
    assert cfg["gates"]["skip_advisory_on_blocking_fail"] is True
    assert cfg["code"]["spec_repair"] is True
    assert cfg["code"]["stop_hook"] is True
    assert cfg["code"]["context_hygiene"] is True
    assert cfg["code"]["image_lint_contract"] is True
    assert cfg["code"]["dockerfile_lint_repair"] is True
    assert cfg["gen"]["deterministic_s6c"] is True
    assert cfg["calib"]["ds4_student_batch_size"] == 2
    assert cfg["review"]["dedup_pass_student_traces"] is True
