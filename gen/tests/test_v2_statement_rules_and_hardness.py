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
    # Deterministic S6C requires content-digest provenance (s5g_authored_digests) and zero-arg def compute()
    import hashlib as _hl
    digests = {
        "instruction.md": _hl.sha256((task / "instruction.md").read_bytes()).hexdigest(),
        "tests/measure.py": _hl.sha256((task / "tests/measure.py").read_bytes()).hexdigest(),
        "baselines/exploit_const.py": _hl.sha256((task / "baselines/exploit_const.py").read_bytes()).hexdigest(),
    }
    it = SimpleNamespace(
        state={"s5g_authored_exploits": ["exploit_const.py"], "s5g_authored_digests": digests}, item_id="doi-fast",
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
    # P2-8: rendered tests must NOT trigger review.rebinds_check()
    from tbsgen import review
    assert review.rebinds_check(rendered) is False
    # Statement untouched (zero quote drift)
    assert (task / "instruction.md").read_text() == "# Clean instruction\n"

    # Round 2 P1-1 / P1-5 / P2-2: digest mismatch after edit, empty statement, or required-arg compute(x) -> False
    assert stages_b._can_deterministic_s6c(cfg, it, task) is True
    (task / "baselines/exploit_const.py").write_text("print('edited')\n")
    assert stages_b._can_deterministic_s6c(cfg, it, task) is False
    (task / "baselines/exploit_const.py").write_text("print('shortcut')\n")
    (task / "instruction.md").write_text("   \n\n")
    assert stages_b._can_deterministic_s6c(cfg, it, task) is False
    (task / "instruction.md").write_text("# Clean instruction\n")
    (task / "tests/measure.py").write_text("def compute(out_dir): return {}\n")
    assert stages_b._can_deterministic_s6c(cfg, it, task) is False
    (task / "tests/measure.py").write_text("def compute(): return {'hidden_rmse': 0.01, 'hidden_recall': 0.99}\n")
    it_no_prov = SimpleNamespace(state={})
    assert stages_b._can_deterministic_s6c(cfg, it_no_prov, task) is False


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
    # P1-2: staged batch boundary — while student #2 is still running, NEVER open batch 2 (#3/#4)
    assert calib.ds4_plan(g("pass", None), cfg) == ("wait", None, 0)
    assert calib.ds4_plan(g("fail", None), cfg) == ("wait", None, 0)
    # 2/2 pass -> immediately settles as medium (dropped) without ever launching #3 and #4!
    assert calib.ds4_plan(g("pass", "pass"), cfg) == ("label", "medium", 0)
    # 1/2 pass or 0/2 pass -> launches Wave 2 (the remaining 2 students)
    assert calib.ds4_plan(g("pass", "fail"), cfg) == ("run", "glm", 2)
    assert calib.ds4_plan(g("fail", "fail"), cfg) == ("run", "glm", 2)
    # Infra slot inside Wave 1 refills only 1 slot inside Wave 1 (does not open Wave 2)
    assert calib.ds4_plan(g("fail", "infra"), cfg) == ("run", "glm", 1)
    # Invalid batch size rejected
    with pytest.raises(ValueError, match="ds4_student_batch_size"):
        load_config(None, {"calib": {"ds4_student_batch_size": 0}})


def test_tbs_prod_turbo_config_overlay_loads_cleanly():
    from pathlib import Path
    from tbsgen import calib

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
    assert cfg["calib"]["policy"] == "ds4"
    assert cfg["calib"]["ds4_keep_medium"] is False
    assert cfg["calib"]["ds4_student_early_stop"] is True
    assert cfg["calib"]["ds4_student_batch_size"] == 2
    assert cfg["review"]["dedup_pass_student_traces"] is True
    # P2-16: verify the overlay activates hard-only staged 2+2 early-stop behavior directly
    limits = dict(agent_sec=7200.0, cpus=2, memory_mb=4096)
    runs = [dict(who="glm", outcome="pass", minutes=20, policy="ds4", limits=limits)] * 2
    assert calib.ds4_plan([], cfg) == ("run", "glm", 2)
    assert calib.ds4_plan(runs, cfg) == ("label", "medium", 0)


# ------------------------------------------------------------------ Codex review Round 1 regressions
@pytest.mark.parametrize("direction,floor_abs,naive", [
    ("<=", 0.0, 1e-10),
    (">=", 0.0, -1e-10),
    ("<=", 1e-9, 1e-9),
    ("<=", 0.01234, 0.0124),
])
def test_p1_4_exact_zero_ref_never_admits_naive(direction, floor_abs, naive):
    cfg = load_config(None, {"thresholds": {"noise_floor_abs": floor_abs}})
    sp = {"metrics": [{"name": "m", "direction": direction}]}
    meas = {"ref": {"0": {"m": 0.0}}, "mid": {"0": {"m": 0.0}}, "naive": {"0": {"m": naive}}}
    t = spec.set_thresholds(sp, meas, cfg)["thresholds"]["m"]
    thr = t["threshold"]
    assert t["naive_capped"] is True and t["ref_passes"] is True
    assert (naive > thr) if direction == "<=" else (naive < thr), (direction, floor_abs, naive, t)


def test_p1_5_and_p2_11_12_14_15_statement_edge_cases():
    th = {
        "hidden_err": {"threshold": 0.042, "direction": "<="},
        "hidden_recall": {"threshold": 0.91, "direction": ">="},
        "coverage": {"threshold": 1.0, "direction": ">="},
    }
    # P1-5: pass-criteria section, textual percent, wrapped cutoff, 100% trivial threshold
    assert statement.thresholds_leaked("## Pass criteria\n- hidden_err: 0.042\n", th)
    assert statement.thresholds_leaked("Pass if hidden_recall >= 91 percent.\n", th)
    assert statement.thresholds_leaked("To pass, hidden_err must be <=\n0.042\n", th)
    assert statement.thresholds_leaked("coverage must be 100%.\n", th)
    # P2-11: indented percentage redaction masks the number (no offset mismatch!)
    redacted = statement.thresholds_leaked("    hidden_recall >= 91%\n", th)
    assert redacted == ["hidden_recall >= <NUMBER>%"]
    # P2-12: data-filtering inequality & non-library "use only" stay clean; bounded metric & library allowed caught
    assert statement.thresholds_leaked("Only include observations above 0.042 mV.\n", th) == []
    assert statement.statement_recipe_issues("The estimate must use only data from the past.\n") == []
    assert [f["rule"] for f in statement.statement_recipe_issues("Step 1: Normalize the symmetric matrix.\n")] == ["step_recipe"]
    assert [f["rule"] for f in statement.statement_recipe_issues("Step 2: Fit a geometric model.\n")] == ["step_recipe"]
    assert [f["rule"] for f in statement.statement_recipe_issues("Only NumPy and SciPy are allowed.\n")] == ["library_restriction"]
    # P2-14: lessons.statement_lint matches S7 on 3-step recipe, scoring line, and 695w + CI footer
    proc3 = "1. Filter traces.\n2. Normalize channels.\n3. Fit the model.\n"
    assert any(f["lesson"] == "T5" for f in lessons.statement_lint(proc3, False))
    assert lessons.statement_lint("1. First compute the verifier metric on predictions.csv.\n", False) == []
    w695 = " ".join(["science"] * 695) + "\n\n" + statement._CI_FOOTER + "\n"
    assert not any(f["lesson"] == "T5" for f in lessons.statement_lint(w695, False))
    # P2-15: _slim accumulates multiple hints instead of overwriting
    slim = stages_b._slim({
        "gates": {"thresholds_hidden": False, "statement_no_recipe": False},
        "blocking": ["thresholds_hidden", "statement_no_recipe"],
        "nonblocking": [],
        "details": {"thresholds_leaked": ["x"], "statement_no_recipe": [{"rule": "step_recipe", "excerpt": "y"}]},
    })
    assert "numeric pass" in slim["fix_hint"] and "procedural recipe" in slim["fix_hint"]


def test_p1_3_gate_policy_version_invalidates_pre_pr_reports():
    assert gates.PROBE_POLICY_VERSION == "s7-probes-v4"
    assert gates.current_probe_report({"probe_policy_version": "s7-probes-v3"}) is False
    assert gates.current_probe_report({"probe_policy_version": "s7-probes-v4"}) is True


# ------------------------------------------------------------------ Codex review Round 2 regressions
def test_r2_statement_headings_redaction_filters_and_lessons_parity():
    th = {
        "hidden_err": {"threshold": 0.042, "direction": "<="},
        "hidden_recall": {"threshold": 0.91, "direction": ">="},
        "coverage": {"threshold": 1.0, "direction": ">="},
    }
    # P1-2: Markdown headings, explicit assignment, case-insensitive metric, wrapped bold number
    assert statement.thresholds_leaked("## Pass criteria: hidden_err <= 0.042\n", th)
    assert statement.thresholds_leaked("### hidden_recall >= 91%\n", th)
    assert statement.thresholds_leaked("To pass: hidden_err = 0.042\n", th)
    assert statement.thresholds_leaked("## Pass: HIDDEN_ERR = 0.042\n", th)
    assert statement.thresholds_leaked("Passing criteria: hidden_err = 0.042\n", th)
    assert statement.thresholds_leaked("To pass: HIDDEN_ERR =\n**0.042**\n", th)
    assert statement.thresholds_leaked("Coverage must be 100%.\n", th)
    assert statement.thresholds_leaked("To pass, hidden_err must be <=\n**0.042**\n", th)
    # P2-5: Mixed-line redaction masks BOTH private thresholds
    mixed = statement.thresholds_leaked("Pass if hidden_err <= 0.042 and hidden_recall = 91%.\n", th)
    assert mixed and "0.042" not in mixed[0] and "91" not in mixed[0], mixed
    # P2-6: Symbolic data filter stays clean
    assert statement.thresholds_leaked("Filter rows with signal >= 0.042 mV.\n", th) == []
    # P2-7: Imperative "Use only NumPy" caught; non-package "available" stays clean
    assert [f["rule"] for f in statement.statement_recipe_issues("Use only NumPy and SciPy.\n")] == ["library_restriction"]
    assert statement.statement_recipe_issues("You must use only the data available at inference time.\n") == []
    # P2-8: Narrow scoring exemption + blank-line-separated 3-step procedural recipe
    assert [f["rule"] for f in statement.statement_recipe_issues("Step 1: Fit a model maximizing J.\n")] == ["step_recipe"]
    assert [f["rule"] for f in statement.statement_recipe_issues("Step 1: Fit the data using a robust score function.\n")] == ["step_recipe"]
    spaced = "1. Filter traces.\n\n2. Normalize channels.\n\n3. Fit the model.\n"
    assert len(statement.statement_recipe_issues(spaced)) == 3
    # P2-9: Packaged PROG time note stripped identically by statement.py and lessons.statement_lint
    cfg = load_config()
    body695 = " ".join(["science"] * 695)
    packed = package.instruction_text(cfg, {"form": "PROG"}, body695 + "\n")
    assert statement.statement_word_count(packed) == 695
    assert not any(f["lesson"] == "T5" for f in lessons.statement_lint(packed, True))


def test_r2_p2_10_below_floor_mid_does_not_count_as_decisive_failure():
    cfg = load_config(None, {"thresholds": {"noise_floor_abs": 1e-9}})
    sp = {"metrics": [{"name": "m", "direction": "<="}]}
    meas = {"ref": {"0": {"m": 0.0}}, "mid": {"0": {"m": 9e-10}}, "naive": {"0": {"m": 1.05e-9}}}
    res = spec.set_thresholds(sp, meas, cfg)
    assert res["thresholds"]["m"]["separating"] is False
    assert res["thresholds"]["m"]["threshold"] < 1.05e-9
    # Mid (9e-10) is within noise_floor_abs of ref (0.0) -> must NOT count as a decisive mid failure
    assert res["mid_fail"] == {"0": 0} and res["status"] == "not_separable"


def test_r2_p1_4_locked_format_note_threshold_stops_without_burning_repairs(tmp_path):
    from types import SimpleNamespace
    finished = []
    it = SimpleNamespace(
        state={"thresholds_locked": True, "repair_from": "gates:thresholds_hidden"},
        item_id="doi-readme",
        p=lambda *a: tmp_path.joinpath(*a),
        finish=lambda st, r: finished.append((st, r)),
    )
    gate_log = {"blocking": ["thresholds_hidden"],
                "details": {"thresholds_leaked": ["environment/data/README.md: rmse <= <NUMBER>"]}}
    P = SimpleNamespace(cfg=load_config(None, {"review": {"allow_human": True}}),
                        client=lambda *a: (_ for _ in ()).throw(AssertionError("must not call LLM")))
    stages_b._s8_locked_statement_repair(P, it, gate_log)
    assert finished and finished[0][0] == "parked" and "locked_format_note_threshold" in finished[0][1]


def test_thresholds_leaked_within_direction_and_ranges():
    # Real smoke finding (doi-efbffee2940a76b9): non-range proximity "within 0.5 s of origin time"
    # is strictly an upper-bound (<=) cue and must NOT falsely collide with a >= 0.5 pass threshold.
    th_ge = {
        "public_cc_accuracy": {"threshold": 0.5, "direction": ">="},
        "hidden_mag_mae_max": {"threshold": 0.017, "direction": "<="},
    }
    matching_line = (
        "## Scoring\n"
        "Detections are matched one-to-one, closest first, to injected events of their family "
        "within 0.5 s of origin time.\n"
    )
    assert statement.thresholds_leaked(matching_line, th_ge) == []
    assert statement.thresholds_leaked("Peak spacing is within 0.5 s across stations.\n", th_ge) == []
    assert statement.thresholds_leaked("Detections are matched within\n**0.5** s of origin time.\n", th_ge) == []
    assert statement.thresholds_leaked(
        "Detections are matched one-to-one, closest first,\nto injected events of their family\nwithin 0.5 s of origin time.\n",
        th_ge,
    ) == []
    # Upper-bound (<=) thresholds remain caught without exception (zero bypass surface)
    th_le = {"hidden_dt_err": {"threshold": 0.5, "direction": "<="}}
    assert statement.thresholds_leaked("Predicted origin times must be within 0.5 s of ground truth.\n", th_le)
    assert statement.thresholds_leaked("Full marks are given if detections are matched within 0.5 s.\n", th_le)
    assert statement.thresholds_leaked("To pass, minimize | Δt | so that detections\nare matched within 0.5 s.\n", th_le)
    assert statement.thresholds_leaked("Detections are matched by ID, with success defined as median latency within 0.5 s.\n", th_le)
    assert statement.thresholds_leaked("hidden_dt_err within 0.5 s.\n", th_le)
    assert statement.thresholds_leaked("## Pass criteria\n- matched within 0.5 s\n", th_le)
    assert statement.thresholds_leaked("Estimate errors within 0.5 s of truth.\n", th_le)
    # Explicit percentage/decimal/math range thresholds & semicolon pass rules must NOT be suppressed
    th_ge_rec = {"hidden_recall": {"threshold": 0.91, "direction": ">="}}
    assert statement.thresholds_leaked("To pass, detect all large events; recover ≥ 91% of small events.\n", th_ge_rec)
    assert statement.thresholds_leaked("To pass, hidden_recall must be within 91%–100%.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within 91% to 100%.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within 91% to\n100%.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within 91%\n- 100%.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit for recall within 91%\nto 100%.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within 0.91–.99.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within 91%−100%.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within $0.91$−$1.0$.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within `0.91`–`1.0`.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within 9.1 × 10^-1 to 1.0.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within 0.91 … 1.0.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within 0.91 ... 1.0.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within 91% and 100%.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within 91% (or higher).\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within 91% (inclusive) to 100%.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within 91%\nor higher.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within **91%** or higher.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within 91% or **higher**.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within 91% or  higher.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within $0.91$\nor higher.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within 9.1 × 10^-1\nor higher.\n", th_ge_rec)
    assert statement.thresholds_leaked("Full credit requires recall within 9.1 × 10^{-1}\n- 1.0.\n", th_ge_rec)
    assert statement.thresholds_leaked("Recall is within\n$0.91$–$1.0$.\n", th_ge_rec)
    th_rate = {"hidden_rate": {"threshold": 50.0, "direction": ">="}}
    assert statement.thresholds_leaked("Throughput stays within 50 MB/s to 100 MB/s.\n", th_rate)
    assert statement.thresholds_leaked("Full credit requires throughput within 50 requests per second to 100 requests per second.\n", th_rate)
    assert statement.thresholds_leaked("Full credit requires throughput within 50 MB/s (minimum) to 100 MB/s.\n", th_rate)
    assert statement.thresholds_leaked("Full credit requires throughput within 50 MB/s or faster.\n", th_rate)
    assert statement.thresholds_leaked("Full credit requires throughput within 50 MB/s up to 100 MB/s.\n", th_rate)
    assert statement.thresholds_leaked("Full credit requires throughput within 50 MB/s\n- 100 MB/s.\n", th_rate)
    assert statement.thresholds_leaked("Full credit requires throughput within **50** MB/s\n- 100 MB/s.\n", th_rate)
    assert statement.thresholds_leaked("Full credit requires throughput within $50$ MB/s\n- 100 MB/s.\n", th_rate)
    th_freq = {"hidden_min_freq": {"threshold": 50.0, "direction": ">="}}
    assert statement.thresholds_leaked("The dominant frequency has to lie within 50 Hz\n- 100 Hz to pass.\n", th_freq)
    assert statement.thresholds_leaked("The dominant frequency has to lie within 50 Hz ... 100 Hz to pass.\n", th_freq)
    assert statement.thresholds_leaked("The dominant frequency has to lie within **50** Hz\n- 100 Hz.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 sec. – 100 sec. to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 sec.\n- 100 sec. to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50\nsec.\n- 100 sec. to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 s\n- about 100 s to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 s\n- approximately 100 s to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 s\n- **about 100 s** to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 s\n- ~100 s to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 sec. or more to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 sec. OR MORE to pass.\n", th_freq)
    assert statement.thresholds_leaked("Keep the duration within 50 sec. TO 100 sec. to pass.\n", th_freq)
    assert statement.thresholds_leaked("Detections are matched within 0.5 s. Process each file separately.\n", th_ge) == []
    assert statement.thresholds_leaked("Detections are matched within 0.5 s. IDs are unique.\n", th_ge) == []
    assert statement.thresholds_leaked("Peaks are matched within 50 Hz of the high-frequency reference.\n", th_freq) == []
    assert statement.thresholds_leaked("Peaks are matched within 50 Hz of the channel-2 reference.\n", th_freq) == []
    assert statement.thresholds_leaked("Peaks are matched within 50 Hz of the band-2 reference.\n", th_freq) == []
    assert statement.thresholds_leaked("Peaks are matched within 50 Hz of the S1-2 reference.\n", th_freq) == []
    assert statement.thresholds_leaked("Peaks are matched within 50 Hz of the reference to remove duplicates.\n", th_freq) == []
    assert statement.thresholds_leaked("Peak spacing is within\n0.91 s across stations.\n", th_ge_rec) == []
    assert statement.thresholds_leaked("To pass, hidden_recall must be within\n91%–100%.\n", th_ge_rec)
    # Directionless threshold dict stays fail-safe for "within"
    assert statement.thresholds_leaked("Estimate errors within 0.5 of truth.\n", {"m": {"threshold": 0.5}})
