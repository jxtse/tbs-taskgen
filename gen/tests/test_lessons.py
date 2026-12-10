"""lessons.py: the catalogue reaches the S5G / S6C / S8 / S9R prompts, the self-check script runs standalone, and the
verifier lint finds the known unsafe patterns (copytree / walk / chmod over the agent's output, subprocess without a
session) without flagging the safe forms."""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

from tbsgen import lessons, prompts, prompts_code


def _tests(tmp_path, src: str) -> Path:
    d = tmp_path / "tests"
    d.mkdir(parents=True, exist_ok=True)
    (d / "test_outputs.py").write_text(textwrap.dedent(src))
    (d / "_metrics.py").write_text("import shutil\nshutil.copytree('/app/output', '/tmp/x')\n")   # helper: ignored
    return d


def test_ids_unique_and_rendered_everywhere():
    ids = [x.id for x in lessons.LESSONS]
    assert len(ids) == len(set(ids))
    s5g = prompts_code.S5G_AUTHOR.format(item="i", minutes=60, forms=["PROG"], hours_lo=2, hours_hi=6)
    for x in lessons.LESSONS:
        assert f"[{x.id}]" in s5g
    assert "self_check.py" in s5g
    for name in ("S1", "G2", "T3"):
        assert f"[{name}]" in prompts.S6C_TESTS and f"[{name}]" in prompts.S8_REPAIR
    assert "[D1]" not in prompts.S6C_TESTS          # difficulty is fixed before the tests are written
    assert "k. **Known failure patterns.**" in lessons.review_section()


def test_prompts_still_format():
    prompts.S6C_TESTS.format(spec="{}", measure="{}", thresholds="{}", mid_drop=[], naive_drop=[], hours=8)
    prompts.S8_REPAIR.format(gates="{}", depgraph="{}", files="", **{k: "" for k in _s8_extra_keys()})


def _s8_extra_keys():
    import string
    keys = {f for _, f, _, _ in string.Formatter().parse(prompts.S8_REPAIR) if f}
    return keys - {"gates", "depgraph", "files"}


def test_review_prompt_has_lessons(tmp_path):
    from tbsgen import review
    item = tmp_path / "doi-x"
    (item / "calib").mkdir(parents=True)
    (item / "calib" / "runs.json").write_text("[]")
    (item / "thresholds.json").write_text(json.dumps({"thresholds": {}}))
    text = review.instruction({"review": {}}, item, {"calib_label": "hard"}, 1, {})
    assert "Known failure patterns" in text and "[S1]" in text and "[G2]" in text


def test_lint_flags_known_unsafe_patterns(tmp_path):
    d = _tests(tmp_path, """
        import os, shutil, subprocess
        OUT = "/app/output"
        def stage():
            shutil.copytree(OUT, "/tmp/stage")                  # follows links into /tests/truth
            for root, dirs, files in os.walk("/app/output"):    # default walk, no link pruning shown
                os.chmod(root, 0o755)
            os.chmod(os.path.join(OUT, "x"), 0o644)
            subprocess.run(["python3", "/app/output/solution_cli.py"])
    """)
    found = {(f["lesson"], f["call"]) for f in lessons.verifier_lint(d)}
    assert ("S1", "copytree") in found
    assert ("S1", "walk") in found
    assert ("S2", "chmod") in found
    assert ("S3", "subprocess.run") in found


def test_lint_accepts_safe_forms(tmp_path):
    d = _tests(tmp_path, """
        import os, subprocess
        from _metrics import run_solution
        OUT = "/app/output"
        def ok(kw):
            out_dir, sec, rc = run_solution(600, "/tests/hidden/a")
            for root, dirs, files in os.walk(OUT, followlinks=False):
                dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(root, x))]
            subprocess.run(["true"], start_new_session=True, timeout=5)
            subprocess.Popen(["true"], start_new_session=True, **kw)
            os.chmod("/tmp/work", 0o755)
    """)
    assert lessons.verifier_lint(d) == []


def test_statement_lint():
    f = lessons.statement_lint("Fit it with the EM algorithm. You have about 2 hours.", True)
    assert {x["lesson"] for x in f} == {"D1", "T1"}
    ok = lessons.statement_lint("Write /app/output/solution_cli.py; the verifier runs it with a 600 s limit.", True)
    assert ok == []


def test_self_check_script_runs_standalone(tmp_path):
    script = tmp_path / "self_check.py"
    script.write_text(lessons.self_check_script())
    out = tmp_path / "out"
    task = out / "task"
    _tests(task, "import shutil\nshutil.copytree('/app/output', '/tmp/s')\n")
    (task / "instruction.md").write_text("Write /app/output/solution_cli.py (limit 600 seconds).\n")
    r = subprocess.run([sys.executable, str(script), str(out)], capture_output=True, text=True)
    assert r.returncode == 1 and '"S1"' in r.stdout
    (task / "tests" / "test_outputs.py").write_text("from _metrics import run_solution\n")
    r = subprocess.run([sys.executable, str(script), str(out)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stdout


def test_gate_is_blocking():
    from tbsgen import gates
    assert "verifier_safety" in gates.REVIEW_GATES
    pol = gates.gate_policy({"gates": {"blocking": ["oracle"]}}, {"verifier_safety": False})
    assert pol["blocking"] == ["verifier_safety"] and not pol["ok"]


def test_legacy_authoring_prompt_has_the_lessons_too():
    """taskimage.enabled = false selects LEGACY_AUTHOR: it carries the same catalogue and self-check step."""
    text = prompts_code.LEGACY_AUTHOR.format(item="i", minutes=60, forms=["PROG"], hours_lo=2, hours_hi=6)
    for x in lessons.LESSONS:
        assert f"[{x.id}]" in text
    assert "self_check.py" in text


def test_lint_does_not_trust_dynamic_subprocess_kwargs(tmp_path):
    d = _tests(tmp_path, """
        import subprocess
        def run(cmd, **kwargs):
            return subprocess.run(cmd, **kwargs)                 # may omit start_new_session
        def safe(cmd, **kwargs):
            return subprocess.run(cmd, start_new_session=True, **kwargs)
        """)
    hits = [h for h in lessons.verifier_lint(d) if h["lesson"] == "S3"]
    assert [h["line"] for h in hits] == [4]


def test_lint_reads_a_kwargs_dict_built_in_the_file(tmp_path):
    d = _tests(tmp_path, """
        import subprocess
        def a(cmd):
            kwargs = {"text": True, "start_new_session": True}
            return subprocess.Popen(cmd, **kwargs)
        def b(cmd):
            kw = dict(text=True, start_new_session=True)
            return subprocess.run(cmd, **kw)
        def c(cmd):
            opts = {"text": True, "start_new_session": False}
            return subprocess.run(cmd, **opts)
        """)
    assert [h["line"] for h in lessons.verifier_lint(d) if h["lesson"] == "S3"] == [11]


def test_lint_exempts_fixed_system_tools_but_not_interpreters(tmp_path):
    d = _tests(tmp_path, """
        import subprocess, sys
        def f(work, cli):
            subprocess.run(["chmod", "-R", "a+rwX", work], check=False)
            subprocess.run(["timeout", "5", sys.executable, cli])
            subprocess.run([sys.executable, cli])
            subprocess.run(["bash", "-c", "x"])
        """)
    assert [h["line"] for h in lessons.verifier_lint(d) if h["lesson"] == "S3"] == [5, 6, 7]
