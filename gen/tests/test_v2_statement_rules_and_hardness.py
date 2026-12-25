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
