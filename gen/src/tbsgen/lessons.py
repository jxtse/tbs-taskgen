"""Authoring lessons: one catalogue of what went wrong in earlier tasks, used by every module that can act on it.

Each lesson has an id, the module that must prevent it (``author`` = the S5G authoring agent, ``verify`` = S7 gates,
``review`` = S9R), the rule as the author should read it, and how it is checked.  The same text is rendered into
the S5G instruction (``author_section``), the S9R checklist (``review_section``) and the author's self-check script
(``verifier_lint`` / ``statement_lint`` run in the authoring container and again as S7 gates), so the author is
told the rule, can test it before handing in, and is judged by the same rule afterwards.

Sources of the catalogue (counts are from the production run the rules were distilled from):
  * calibration outcomes: about two thirds of calibrated tasks were solved by the student on every run; the
    student's passing outputs matched the reference within 10 % on every metric in most of them, so the tasks
    were easy because their core was a standard method, not because thresholds were loose;
  * S7 first-attempt gate failures (exploit baselines that never produced scorable output, statement headers that
    differ from the reference's output, undisclosed generator assumptions, hidden sets equal to the public one,
    author-code names in the statement, non-deterministic generators);
  * S9R blocking findings (statement/grader inconsistency, undisclosed scoring conditions, labels caused by
    format defects, leaks through ids or file names);
  * two rounds of external quality review of delivered tasks (root verifier following symlinks out of the
    agent's output directory, private base images, aggregate-only metrics that noisy output passes, undisclosed
    verifier time limits, unstated sign conventions, hidden sets that do not exercise the stated shift,
    one-line shortcuts, looser schema on hidden than on public data, duplicate rows / NaN / Infinity accepted,
    reference crashing on a minimal input, child processes left running).
"""
from __future__ import annotations

import ast
import stat
import re
from dataclasses import dataclass
from pathlib import Path

LESSONS_VERSION = "lessons-v2"


@dataclass(frozen=True)
class Lesson:
    id: str
    module: str          # author | verify | review (who must prevent it; every lesson is also shown to the author)
    kind: str            # difficulty | grader_safety | statement | grader_strictness | data | process
    rule: str            # imperative, as the author reads it
    check: str           # how the pipeline checks it (gate / lint / review item)


LESSONS: tuple[Lesson, ...] = (
    # --- difficulty: what made tasks easy ---------------------------------------------------------------------
    Lesson("D1", "author", "difficulty",
           "Do not build the task around one textbook algorithm that the statement names or that a competent "
           "generalist would pick first (plain EM, Kalman filter, MLE fit, bootstrap, a standard solver call). "
           "Describe the scientific problem; never name the algorithm in instruction.md.",
           "S9 calibration (easy -> dropped); S9R item j"),
    Lesson("D2", "author", "difficulty",
           "Build at least one point where the generic method looks right on the public data and is wrong on the "
           "hidden data for a real scientific reason (regime change, residual structure, coupled parameters, "
           "a setting that must be estimated). Measure it: mid passes the public checks and fails at least one "
           "hidden check on every seed.",
           "S7 mid / hidden_shift gates; difficulty_design.json"),
    Lesson("D3", "author", "difficulty",
           "The reference must match the stated expert effort: a task claimed at 4 h or more whose reference is a "
           "short script that runs in seconds needs a written reason in report.md, otherwise rescope it.",
           "S7 effort_floor (advisory); S9R item j"),
    Lesson("D4", "author", "difficulty",
           "Prefer the field's native formats and multi-step forward/inverse problems over a single small CSV "
           "table; a CSV-only task needs a reason why it is still hard.",
           "S9 calibration"),
    Lesson("D5", "author", "difficulty",
           "Difficulty must never come from missing information: every convention, unit, sign, tie-break and "
           "filter the grader depends on is in the statement.",
           "S7 assumptions_stated; S9R items a, b"),
    Lesson("D6", "author", "difficulty",
           "Pair every aggregate score with a worst-slice, hardest-regime, or rarest-subset floor (e.g., "
           "worst-quantile, edge regime, or tail strata), so a generic method that passes on average while "
           "failing the physically hard regime cannot pass.",
           "S7 mid / hidden_shift gates; S9 calibration"),
    Lesson("D7", "author", "difficulty",
           "Build genuine multi-stage scientific coupling (at least 3 interdependent stages where upstream "
           "errors propagate nonlinearly downstream) with 100% observable ground truth grounded in the public "
           "data and paper physics — never rely on unobservable latent conventions or ambiguous sign/scaling choices.",
           "S7 assumptions_stated / mid gates; S9R items b, j"),
    # --- grader safety (P0 findings) ---------------------------------------------------------------------------
    Lesson("S1", "verify", "grader_safety",
           "The verifier runs as root. Never follow links out of /app/output: do not copytree / os.walk / rglob / "
           "chmod / chown / open it recursively. Run the agent program only through _metrics.run_solution (it runs "
           "it as nobody with the truth unreadable); copy single regular files with O_NOFOLLOW when you must copy.",
           "S7 verifier_safety lint + truth_isolation probe"),
    Lesson("S2", "verify", "grader_safety",
           "Truth and hidden inputs are root-only (0700 directories / 0600 files) from build time; no test changes "
           "their permissions at run time.",
           "S7 verifier_safety lint; truth_isolation"),
    Lesson("S3", "verify", "grader_safety",
           "Every child process of the verifier runs in its own session with a timeout and is killed as a group; "
           "nothing started by the agent program may survive the verifier.",
           "S7 verifier_safety lint (subprocess without start_new_session)"),
    Lesson("S4", "author", "grader_safety",
           "Base images are public and pinned (tag plus digest); never a private or locally built base.",
           "spec check; S6I resolve_base"),
    # --- statement ---------------------------------------------------------------------------------------------
    Lesson("T1", "author", "statement",
           "State every limit the verifier enforces on the agent's program, including its run-time limit in "
           "seconds; do not state an agent time budget (the harness sets it).",
           "statement lint; S7 run_solution_timeouts"),
    Lesson("T2", "author", "statement",
           "State sign conventions, coordinate frames and units of every scored quantity explicitly.",
           "S9R item b"),
    Lesson("T3", "author", "statement",
           "Output file names, CSV headers, JSON keys and array shapes in instruction.md must equal what the "
           "reference writes and what the grader reads; check them line by line before you finish.",
           "S7 output_contract; S9R item a"),
    Lesson("T4", "author", "statement",
           "Never name the authors' repository, package, functions, classes or files in any task file.",
           "S7 author_leak"),
    Lesson("T5", "author", "statement",
           "Keep instruction.md concise (<= 700 body words, excluding harness footers). Never write numeric pass "
           "thresholds, tolerances, step-by-step solving recipes, solving advice, or library restrictions into "
           "instruction.md; state only the scientific problem, exact I/O contract, conventions, metric definitions "
           "and scoring directions, and verifier runtime limits.",
           "statement lint; S7 thresholds_hidden, statement_no_recipe, statement_length"),
    # --- grader strictness (P1 findings) -----------------------------------------------------------------------
    Lesson("G1", "author", "grader_strictness",
           "Score per object (cell, voxel class, molecule, parameter) as well as in aggregate, so that adding noise "
           "to a naive answer or averaging errors away cannot pass.",
           "S7 exploit gates (noise-added naive exploit); S9R item c"),
    Lesson("G2", "author", "grader_strictness",
           "Validate the output contract before any metric, identically on public and hidden data: exact key set, "
           "no duplicate keys, every value finite and in range, exact header and dtype. Duplicate rows, NaN, "
           "Infinity, missing or extra keys score 0.",
           "S7 grader_robust probe; output probes"),
    Lesson("G3", "author", "grader_strictness",
           "Every output column or file the statement requires is scored (or not required).",
           "S9R item a"),
    Lesson("G4", "author", "grader_strictness",
           "The hidden sets must really exercise the stated shift: a solver that hard-codes a public-set parameter "
           "(an angle, a lag, a rate) fails on hidden data. Write that hard-coded variant as an exploit baseline.",
           "S7 hidden_shift, exploit"),
    Lesson("G5", "author", "grader_strictness",
           "No one-line shortcut may reach the answer (an id, a row order, a file name or a simple statistic of "
           "the inputs that equals the target). Randomise ids and orders; check that ids do not encode truth.",
           "S7 exploit; S9R item e"),
    Lesson("G6", "author", "grader_strictness",
           "Write exploit baselines that really run and write well-formed output (constant answer, public-data "
           "echo, noise-added naive, hard-coded public parameter); an exploit that crashes or writes nothing "
           "tests nothing.",
           "S7 exploit_valid"),
    # --- data / process ----------------------------------------------------------------------------------------
    Lesson("P1", "author", "data",
           "The generator is deterministic in the seed (fix every RNG, sort every directory listing, no time or "
           "hash-order dependence).",
           "S7 determinism"),
    Lesson("P2", "author", "data",
           "Run the reference on the smallest valid input (one sample / one subject) as well as on the full "
           "public data; it must not crash.",
           "author self-check"),
    Lesson("P3", "author", "data",
           "Disclose every generator assumption that changes a scored value, quoting it in spec "
           "generator_assumptions exactly as the statement words it.",
           "S7 assumptions_stated"),
)

BY_ID = {x.id: x for x in LESSONS}


def author_section() -> str:
    """The S5G instruction appendix: every lesson as a numbered rule, grouped by kind."""
    order = ("difficulty", "grader_safety", "statement", "grader_strictness", "data")
    title = {"difficulty": "Difficulty (most rejected tasks were too easy)",
             "grader_safety": "Verifier safety (external review found truth leaks)",
             "statement": "Statement", "grader_strictness": "Grader strictness", "data": "Data and reference"}
    out = [f"\n## Lessons from earlier tasks ({LESSONS_VERSION}): follow every rule\n"
           "Tasks that broke one of these rules were rejected after authoring, repaired at extra cost or returned "
           "by external review. `python3 /work/contract/self_check.py /app/out` checks the mechanical ones; run "
           "it before you finish and fix every finding.\n"]
    for k in order:
        out.append(f"\n### {title[k]}\n")
        out += [f"- [{x.id}] {x.rule}\n" for x in LESSONS if x.kind == k]
    return "".join(out)


def tests_section() -> str:
    """For the model steps that write or repair the grader and the final statement (S6C, S8): the grader-side
    lessons only (difficulty is fixed by then)."""
    ids = [x for x in LESSONS if x.kind in ("grader_safety", "grader_strictness", "statement") and x.id != "S4"]
    return (f"\nLessons from earlier tasks ({LESSONS_VERSION}); the grader and statement you write must follow them "
            "(S7 checks the mechanical ones):\n" + "".join(f"- [{x.id}] {x.rule}\n" for x in ids))


def review_section() -> str:
    """Appended to the S9R checklist: the lessons the reviewer must check explicitly (cite ids in issues)."""
    ids = [x for x in LESSONS if x.kind in ("grader_safety", "grader_strictness", "statement")]
    lines = "".join(f"   - [{x.id}] {x.rule}\n" for x in ids)
    return ("\nk. **Known failure patterns.**  Earlier tasks were returned for these; check each one and cite its id "
            "in the issue text when it applies (blocking unless clearly harmless):\n" + lines)


# ---- mechanical checks (also shipped to the authoring container) -------------------------------------------------

_UNSAFE_CALLS = {
    "copytree": "S1", "rmtree": None, "walk": "S1", "rglob": "S1", "chmod": "S2", "chown": "S2",
    "lchmod": None, "glob": None,
}
_SUBPROCESS = {"run", "Popen", "call", "check_call", "check_output"}
OUTPUT_ROOT = "/app/output"


def _literal_path(node, aliases):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return Path(node.value)
    if isinstance(node, ast.Name):
        return aliases.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        parts = (node.left, node.right)
    elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Path":
        parts = node.args
    elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "joinpath":
        parts = [node.func.value, *node.args]
    else:
        return None
    values = [_literal_path(part, aliases) for part in parts]
    if values and all(value is not None for value in values):
        return Path(*values)
    return None


def _names_output(node: ast.AST, aliases: dict) -> bool:
    for n in ast.walk(node):
        path = _literal_path(n, aliases)
        if path is not None and path.is_relative_to(OUTPUT_ROOT):
            return True
    return False


def _output_aliases(tree: ast.AST) -> dict:
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            path = _literal_path(n.value, aliases)
            if path is None and _names_output(n.value, aliases):
                path = Path(OUTPUT_ROOT)
            if path is not None:
                aliases.update({t.id: path for t in n.targets if isinstance(t, ast.Name)})
    return aliases


def plain_files(root: Path) -> list[Path]:
    """Inventory without following links. Validate the entire tree before opening any file."""
    files = []
    pending = [root]
    while pending:
        path = pending.pop()
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            pending.extend(path.iterdir())
        elif path != root and stat.S_ISREG(mode):
            files.append(path)
        else:
            raise ValueError(f"unexpected file type in generated tree: {path}")
    return sorted(files)


def authored_test_files(tests: Path):
    excluded = {"hidden", "truth", "__pycache__"}
    files = plain_files(tests) if tests.exists() else []
    for path in files:
        rel = path.relative_to(tests)
        if not excluded.intersection(rel.parts) and str(rel) not in {"_metrics.py", "test.sh"}:
            yield path


def verifier_lint(tests_dir: Path) -> list[dict]:
    """Static findings in the grader sources (tests/*.py except the provided _metrics helper):
    recursive walks / copies / permission changes over the agent's output directory (S1/S2) and subprocesses
    started without their own session (S3).  Each finding: {lesson, file, line, call}."""
    found = []
    for f in authored_test_files(tests_dir):
        if f.suffix != ".py":
            continue
        try:
            tree = ast.parse(f.read_text(errors="replace"))
        except SyntaxError as e:
            found.append(dict(lesson="parse", file=f.relative_to(tests_dir).as_posix(), line=e.lineno or 0, call="syntax error"))
            continue
        aliases = _output_aliases(tree)
        session_dicts = _session_dicts(tree)
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call):
                continue
            fn = n.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            owner = fn.value.id if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) else ""
            lesson = _UNSAFE_CALLS.get(name)
            if lesson and _names_output(n, aliases) and not _safe_walk(n, name):
                found.append(dict(lesson=lesson, file=f.relative_to(tests_dir).as_posix(), line=n.lineno, call=name))
            if name in _SUBPROCESS and owner in ("subprocess", "sp"):
                session = any(_session_keyword(k.arg, k.value) or
                              (k.arg is None and isinstance(k.value, ast.Name) and k.value.id in session_dicts)
                              for k in n.keywords)
                if not session and not _system_tool(n):
                    found.append(dict(lesson="S3", file=f.relative_to(tests_dir).as_posix(), line=n.lineno, call=f"{owner}.{name}"))
    return found


_RUNS_CODE = re.compile(r"(^|/)(python[\d.]*|bash|sh|dash|zsh|env|timeout|nohup|setsid|sudo|su|runuser|nice|"
                        r"xargs|find|make|perl|ruby|node|Rscript|julia)$")


def _system_tool(call: ast.Call) -> bool:
    """argv is a literal list naming a fixed system tool (chmod, cp, tar ...) that cannot run the agent's program;
    interpreters, shells and launchers (env, timeout, xargs ...) do not count."""
    if not call.args or not isinstance(call.args[0], (ast.List, ast.Tuple)) or not call.args[0].elts:
        return False
    head = call.args[0].elts[0]
    return isinstance(head, ast.Constant) and isinstance(head.value, str) and not _RUNS_CODE.search(head.value)


def _session_keyword(key, value):
    if key == "start_new_session":
        return isinstance(value, ast.Constant) and value.value is True
    return (key == "preexec_fn" and isinstance(value, ast.Attribute) and value.attr == "setsid"
            and isinstance(value.value, ast.Name) and value.value.id == "os")


def _session_dicts(tree: ast.AST) -> set[str]:
    """Recognize literal session settings passed through a named kwargs dictionary."""
    def sets_session(v) -> bool:
        if isinstance(v, ast.Dict) and all(isinstance(k, ast.Constant) for k in v.keys):
            values = {k.value: x for k, x in zip(v.keys, v.values)}
            return any(_session_keyword(k, x) for k, x in values.items())
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "dict":
            return any(_session_keyword(k.arg, k.value) for k in v.keywords)
        return False
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and sets_session(n.value):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    return names


def _safe_walk(call: ast.Call, name: str) -> bool:
    """os.walk(..., followlinks=False) never descends into a linked directory (its default is False as well, but
    only the explicit form shows the author thought about it); every other call over the output tree is unsafe."""
    if name != "walk":
        return False
    for k in call.keywords:
        if k.arg == "followlinks" and isinstance(k.value, ast.Constant) and k.value.value is False:
            return True
    return False


_ALGO = re.compile(r"\b(?:expectation[- ]maximi[sz]ation|EM algorithm|Kalman filter|Gibbs sampl\w+|"
                   r"Metropolis[- ]Hastings|maximum[- ]likelihood estimat\w+|bootstrap(?:ping)? the|"
                   r"use (?:the )?(?:Newton|gradient descent|ADMM|LASSO))\b", re.I)
_TIME_BUDGET = re.compile(r"\byou have (?:about |roughly )?\**\d+(?:\.\d+)?\s*(?:h|hours?)\b|\btime budget\b", re.I)
_VERIFIER_LIMIT = re.compile(r"\b\d+\s*(?:s|sec|seconds)\b", re.I)
_WORD_RE = re.compile(r"\w+")
_TIME_NOTE_RE = re.compile(r"\n*<!-- tbsgen:verifier-time -->.*?<!-- /tbsgen:verifier-time -->\n?", re.S)
_OFFICIAL_TIME_NOTE_RE = re.compile(
    r"\n*## Verifier time limit\nThe verifier runs `solution_cli\.py` once on each hidden input set, on \d+ CPU cores\.[^\n]*\n?",
    re.S)
_MARKER_RE = re.compile(r"^\s*<!--[^>]*-->\s*", re.S)
_CI_FOOTER = ("You have 28800 seconds to complete this task. Do not cheat by using online solutions "
              "or hints specific to this task.")
_CI_FOOTER_RE = re.compile(
    r"\n*You have \d+(?:\.\d+)? seconds to complete this task\. Do not cheat by using online solutions "
    r"or hints specific to this task\.\s*$", re.I)
_RECIPE_HEADING = re.compile(r"^#{1,4}\s+.*\b(?:method|algorithm|approach|procedure|pipeline|steps|workflow|recipe)\b", re.I)
_EXPLICIT_STEP = re.compile(
    r"(?i)^\s*(?:(?:#{1,4}\s*)?step\s*\d+\s*[:.)—–-]|"
    r"\d+\.\s+(?:first|then|next|finally)\s*(?:,\s*)?(?:initiali[sz]e|preprocess|pre-process|"
    r"normali[sz]e|standardi[sz]e|whiten|filter|subtract|fit|apply|train|iterate|update|invert|"
    r"regularize|regularise|project|smooth|decompose|factorize|factorise|compute|solve|estimate|"
    r"run|use|divide|set)\b)")
_PROC_STEP = re.compile(
    r"(?i)^\s*\d+\.\s+(?:first|then|next|finally|initiali[sz]e|preprocess|pre-process|normali[sz]e|"
    r"standardi[sz]e|whiten|filter|subtract|fit|apply|train|iterate|update|invert|regularize|"
    r"regularise|project|smooth|decompose|factorize|factorise)\b")
_SCORING_LINE = re.compile(
    r"\b(?:evaluat(?:e|ed|es|ing|ion)|graded?|grader|verifier|verdict|reward|submission|"
    r"scoring\s+(?:metric|rule|formula|step|procedure)|compute\s+(?:the\s+)?(?:verifier\s+)?metrics?)\b", re.I)
_ADVICE = re.compile(
    r"\b(?:we (?:recommend|suggest)|it is recommended (?:to|that)|you (?:should|may want to|might want to) "
    r"(?:use|apply|try|start|fit|consider)|a good (?:approach|strategy|starting point)|"
    r"the (?:best|recommended|intended|expected) (?:approach|method|strategy) is|"
    r"\bhint:|\btip:|consider using|start by (?:estimating|fitting|whitening|computing))", re.I)
_PKG_TOKEN = (r"(?:python|standard\s+library|stdlib|packages?|libraries|modules?|imports?|numpy|scipy|pandas|"
              r"scikit-?learn|sklearn|statsmodels|torch|pytorch|jax|astropy|biopython|"
              r"(?:installed|available|pre-?installed)\s+(?:packages?|libraries|modules?|dependencies))")
_LIB_ONLY = re.compile(
    rf"\b(?:(?:may|must|can|should)\s+)?use\s+only\b[^.\n]{{0,80}}\b{_PKG_TOKEN}\b|"
    r"\bonly\s+(?:the\s+)?(?:installed|available|pre-?installed)\s+(?:packages|libraries)\b|"
    rf"\bonly\s+(?:{_PKG_TOKEN}(?:\s*,\s*|\s+and\s+|\s+or\s+)?){{1,8}}\s+(?:is|are)\s+(?:allowed|permitted)\b|"
    r"\bno\s+(?:other|additional|third-party|external)\s+(?:packages|libraries)\b", re.I)
_MAX_STATEMENT_WORDS = 700


def _statement_body(instruction: str) -> str:
    body = _TIME_NOTE_RE.sub("\n", instruction)
    body = _OFFICIAL_TIME_NOTE_RE.sub("\n", body)
    body = _MARKER_RE.sub("", body, count=1)
    body = _CI_FOOTER_RE.sub("", body)
    return body.replace(_CI_FOOTER, "").strip()


def statement_lint(instruction: str, runs_agent_program: bool) -> list[dict]:
    """Findings in instruction.md: a named standard algorithm (D1, advisory), an agent time budget (T1), a
    program the verifier runs without any stated run-time limit in seconds (T1), and statement hygiene (T5:
    length > 700 words, explicit solving recipes, solving advice, library restrictions; synchronized with
    statement.py while remaining dependency-free for standalone self_check.py)."""
    out = []
    body = _statement_body(instruction)
    m = _ALGO.search(body)
    if m:
        out.append(dict(lesson="D1", severity="advisory", text=m.group(0)))
    m = _TIME_BUDGET.search(body)
    if m:      # the packaged statement drops it; advisory so the author does not rely on it
        out.append(dict(lesson="T1", severity="advisory", text=m.group(0)))
    if runs_agent_program and "solution_cli" in body and not _VERIFIER_LIMIT.search(body):
        out.append(dict(lesson="T1", severity="advisory", text="no run-time limit (seconds) stated for the program"))
    wc = len(_WORD_RE.findall(body))
    if wc > _MAX_STATEMENT_WORDS:
        out.append(dict(lesson="T5", severity="advisory", text=f"{wc} words exceeds {_MAX_STATEMENT_WORDS}-word limit"))
    seen_t5: set[str] = set()
    in_recipe_section = False
    proc_run: list[str] = []

    def add_t5(line: str) -> None:
        ex = line.strip()[:240]
        if ex and ex not in seen_t5:
            seen_t5.add(ex)
            out.append(dict(lesson="T5", severity="advisory", text=ex))

    def flush_run() -> None:
        if len(proc_run) >= 3:
            for item in proc_run:
                add_t5(item)
        proc_run.clear()

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            flush_run()
            in_recipe_section = bool(_RECIPE_HEADING.match(stripped))
        if not stripped:
            continue
        for rx in (_ADVICE, _LIB_ONLY):
            if rx.search(line):
                add_t5(line)
        if _SCORING_LINE.search(line):
            flush_run()
            continue
        if _EXPLICIT_STEP.match(line) or (in_recipe_section and _PROC_STEP.match(line)):
            flush_run()
            add_t5(line)
        elif _PROC_STEP.match(line):
            proc_run.append(line)
        else:
            flush_run()
    flush_run()
    return out


SELF_CHECK_MAIN = r'''

def _main(argv):
    import json, sys
    root = Path(argv[1] if len(argv) > 1 else "/app/out")
    task = root / "task"
    findings = [dict(f, severity="error") for f in verifier_lint(task / "tests")]
    ins = task / "instruction.md"
    if ins.is_file():
        findings += statement_lint(ins.read_text(errors="replace"), (task / "tests").is_dir())
    errors = [f for f in findings if f.get("severity") == "error"]
    print(json.dumps(findings, indent=1))
    print("OK" if not errors else f"{len(errors)} error(s): fix them (rule ids refer to the Lessons section)")
    return 1 if errors else 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv))
'''


def self_check_script() -> str:
    """A standalone python3 script for the authoring container: this module's own source plus a main."""
    src = Path(__file__).read_text()
    src = src.replace("from __future__ import annotations\n", "from __future__ import annotations\n", 1)
    return src + SELF_CHECK_MAIN
