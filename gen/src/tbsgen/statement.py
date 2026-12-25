"""Mechanical checks of the solver-facing statement."""
import math
import re

from .package import strip_time_note
from .spec import assumption_quote

# Scientific homonyms stay allowed: "patch" (sky patch, tissue patch), "internal standard", "baseline-free" (structural
# health monitoring) all occur in real task statements; only their process senses are flagged.
# Bare "gate" (gate voltage, logic gate), "hardening" (strain hardening), "lever" (lever arm), "audit" (convergence
# audit) and "revision" (data revision) are science too: only their editorial / pipeline phrasings are flagged.
PROCESS_WORDS = (r"audit\s+(?:copy|revision|note|round|fix|finding)s?", r"(?:task|statement|audit|review)\s+revision",
                 r"revision\s+(?:note|history|round)s?", r"reviewer(?:'s)?\s+(?:note|comment|request)s?",
                 r"review\s+round", r"S9R", r"S[5-9][A-Z]?\s+(?:gate|stage|repair|review)", r"(?:quality|S7|leak)\s+gates?",
                 r"tbsgen", r"TODO", r"FIXME", r"XXX", r"internal\s+(?:note|review|use|only)",
                 r"hardening\s+(?:round|lever|pass)s?", r"difficulty\s+levers?", r"round-\d+",
                 r"(?:hot)?fix\s+log", r"patch(?:ed)?\s+(?:notes?|version|round)")
_PROCESS = re.compile(r"\b(?:" + "|".join(PROCESS_WORDS) + r")\b", re.I)
_HEADING_WORDS = re.compile(r"\bexploit\b", re.I)
_BASELINE = re.compile(r"\b(?:mid|naive)[ -]+baseline\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))(?:\.\d+)?(?:[eE][-+]?\d+)?")
_CUTOFF = re.compile(r"(?:[<>]=?|[≤≥]|\\(?:leq?|geq?)\b|\bat (?:least|most)|\b(?:less|greater) than|\b(?:above|below|under|over)|"
                     r"\bthreshold(?:\s+(?:of|is))?)\s*[:=`$* ]*$", re.I)

# Statement rules (Richard 2026-12-21 / 12-22):
# - instruction.md body <= 700 words (excluding harness verifier-time notes, leading HTML comment, CI footer)
# - no numeric pass thresholds in public text (keep metric names/definitions and scoring directions)
# - no numbered solving recipes, solving advice, or library restrictions
MAX_INSTRUCTION_WORDS = 700
_MARKER_RE = re.compile(r"^\s*<!--[^>]*-->\s*", re.S)
_CI_FOOTER = ("You have 28800 seconds to complete this task. Do not cheat by using online solutions "
              "or hints specific to this task.")
_WORD_RE = re.compile(r"\w+")
_CRITERION_BEFORE = re.compile(
    r"(?:[<>]=?|[≤≥]|\\(?:leq?|geq?)\b|\bat (?:least|most)|\b(?:less|greater) than|\b(?:above|below|under|over)|"
    r"\bwithin|\bno (?:more|less|worse) than|\bexceed(?:ing|s)?|\bthreshold(?:\s+(?:of|is))?|"
    r"\btolerance(?:\s+(?:of|is))?|\bcutoff(?:\s+(?:of|is))?|\bfloor(?:\s+(?:of|is))?|\bcap(?:\s+(?:of|is))?|"
    r"\bminimum(?:\s+(?:of|is))?|\bmaximum(?:\s+(?:of|is))?|\bbound(?:\s+(?:of|is))?|"
    r"\btarget(?:\s+(?:of|is))?|\bmust (?:be|reach))\s*[:=`$*±~| ]*$", re.I)
_CRITERION_AFTER = re.compile(
    r"^\s*(?:%|\b[a-zA-Zµμ/²³-]{1,8}\b)?\s*(?:or (?:less|more|better|higher|lower|fewer|greater)|"
    r"(?:max(?:imum)?|min(?:imum)?|threshold|tolerance|cutoff|floor|cap|limit|bound)\b|"
    r"(?:below|above|under|over)\b)", re.I)
_TABLE_CRIT = re.compile(
    r"(?:<=|>=|≤|≥|\bat (?:least|most)|\bthreshold|\btoleran|\bpass|\btarget|\bcutoff|\bfloor|\bcap\b|\bmust\b)", re.I)
_TRIVIAL_OP = re.compile(r"(?:<=|>=|≤|≥|==|\bat (?:least|most)|\bthreshold|\bpass(?:es|ing)?\b)", re.I)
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
_SCORING_LINE = re.compile(r"\bscor|metric|\bJ\b|\bF1\b|verdict|grader|verifier|submission|reward", re.I)
_ADVICE = re.compile(
    r"\b(?:we (?:recommend|suggest)|it is recommended (?:to|that)|you (?:should|may want to|might want to) "
    r"(?:use|apply|try|start|fit|consider)|a good (?:approach|strategy|starting point)|"
    r"the (?:best|recommended|intended|expected) (?:approach|method|strategy) is|"
    r"\bhint:|\btip:|consider using|start by (?:estimating|fitting|whitening|computing))", re.I)
_LIB_ONLY = re.compile(
    r"\b(?:may|must|can|should)\s+use\s+only\b|\bonly (?:the )?(?:installed|available|pre-?installed) "
    r"(?:packages|libraries)\b|\bno (?:other|additional|third-party|external) (?:packages|libraries)\b", re.I)


# any file-like token: name.ext, including multi-part extensions (input.csv.gz) and <output_dir>/ prefixes
FILE_TOKEN = re.compile(r"(?<![\w./<>-])(?:<\w+>/)?[\w./-]*\w\.[A-Za-z][\w]*(?:\.[A-Za-z][\w]*)*(?![\w-])")
_OUT_PREFIX = re.compile(r"^(?:\./|/app/output/|output/|<output_dir>/)")


def output_relative_path(tok: str) -> str:
    return _OUT_PREFIX.sub("", tok.strip())


def declared_outputs(spec, statement):
    """Output paths explicitly named by the spec or statement. An empty set means unknown."""
    declared = set()

    def add_entries(entries):
        if isinstance(entries, str):
            if FILE_TOKEN.fullmatch(entries.strip()):
                declared.add(output_relative_path(entries))
        elif isinstance(entries, list):
            for entry in entries:
                add_entries(entry)
        elif isinstance(entries, dict):
            for key, value in entries.items():
                if key in ("files", "deliverables", "outputs", "path", "file", "filename", "name"):
                    add_entries(value)
                elif FILE_TOKEN.fullmatch(key):
                    declared.add(output_relative_path(key))

    for key in ("output_contract", "deliverables", "output_files", "outputs"):
        add_entries(spec.get(key))
    graph = spec.get("depgraph") or {}
    add_entries(graph.get("deliverables"))
    for node in graph.get("nodes", []):
        if node.get("kind") == "deliverable":
            add_entries(node.get("carrier"))
    in_outputs = False
    for line in statement.splitlines():
        if line.lstrip().startswith("#"):
            in_outputs = bool(re.search(r"\b(?:outputs?|deliverables?)\b", line, re.I))
        list_end = None
        input_clause = False
        prev_end = 0
        for match in FILE_TOKEN.finditer(line):
            for cue in re.finditer(r"\b(from|using|given|read|write|generate|produce|submit|save)\b|[.;]", line[prev_end:match.start()], re.I):
                input_clause = cue[0].lower() in ("from", "using", "given", "read")
            prev_end = match.end()
            if input_clause:
                list_end = None
                continue
            path = match[0]
            explicit_path = path.startswith(("/app/output/", "<output_dir>/", "output/"))
            relative = not path.startswith(("/", "data/"))
            declaration = re.search(r"\b(?:write|generate|produce|submit|save|deliverables?:|outputs?:)\s+[`*]*$",
                                    line[:match.start()], re.I)
            continuation = list_end is not None and re.fullmatch(
                r"[`*]*\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or)\s+)[`*]*", line[list_end:match.start()], re.I)
            if explicit_path or (relative and (in_outputs or declaration or continuation)):
                declared.add(output_relative_path(path))
                list_end = match.end() if declaration or continuation or explicit_path else None
            else:
                list_end = None
    return declared


def statement_clean(text: str) -> list[str]:
    text = strip_time_note(text)
    return [line for line in text.splitlines() if "<!--" in line or _PROCESS.search(line) or _BASELINE.search(line)
            or (line.lstrip().startswith("#") and _HEADING_WORDS.search(line))]


MAX_THRESHOLD_DIGITS = 6     # a threshold (known value or a number right after a cutoff word) as written
MAX_ANY_DIGITS = 12          # any literal: 13+ significant digits is a printed float, not a physical constant
                             # (GM = 398600.4418, J2 = 1.08262668e-3 are legitimate and stay allowed)


def threshold_format(text: str, thresholds: dict | None = None) -> list[str]:
    """Flag float-repr literals anywhere, and over-precise thresholds at known values or explicit cutoffs."""
    values = {abs(t["threshold"]) for t in (thresholds or {}).values() if t.get("threshold") is not None}
    bad = []
    for line in strip_time_note(text).splitlines():
        for m in _NUMBER.finditer(line):
            literal = m[0]
            mantissa = re.split("[eE]", literal)[0].lstrip("+-−").replace(",", "")
            whole, dot, fraction = mantissa.partition(".")
            digits = mantissa.replace(".", "").lstrip("0") or fraction
            if not dot and not re.search("[eE]", literal):
                # Trailing zeros of an integer carry no precision: "n >= 1,000,000" is a round cutoff.
                digits = whole.lstrip("0").rstrip("0") or "0"
            if len(digits) <= MAX_THRESHOLD_DIGITS:
                continue
            value = abs(float(literal.replace(",", "").replace("−", "-")))
            suffix = line[m.end():].lstrip()
            power = re.match(r"(?:[×x·]|\\times)\s*10\s*\^\s*\{?([-+−]?\d+)\}?", suffix)
            if power:
                value *= float("1e" + power[1].replace("−", "-"))
                suffix = suffix[power.end():].lstrip()
            scales = [value, value / 100] if suffix.startswith("%") else [value]
            if len(digits) > MAX_ANY_DIGITS or _CUTOFF.search(line[:m.start()]) or any(
                    math.isclose(v, t, rel_tol=1e-6) for v in scales for t in values):
                bad.append(literal)
    return list(dict.fromkeys(bad))


_MARKUP = re.compile(r"[*_`]+")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2212": "-",
                         "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def quote_key(text: str) -> str:
    """Comparison form of a statement quote: Markdown emphasis / code marks (* _ `) dropped, typographic quotes and
    dashes folded to ASCII, case folded (a quote that starts a sentence is capitalized), whitespace collapsed.  A
    quote rendered in bold or code font in the statement still counts as present; any change of words does not."""
    return " ".join(_MARKUP.sub("", text.translate(_QUOTES)).split()).casefold()


def assumptions_stated(text: str, assumptions: list, require_long_quote: bool = True) -> list[str]:
    plain = " ".join(strip_time_note(text).split())
    keyed = quote_key(plain)
    missing = []
    for a in assumptions:
        quote = assumption_quote(a["where"], require_long_quote)
        if a["stated"] and (not quote or (quote not in plain and quote_key(quote) not in keyed)):
            missing.append(a["where"])
    return missing


def stated_quotes(assumptions: list | None) -> list[str]:
    """Whitespace-normalized statement quotes the S7 assumptions_stated gate looks for (spec generator_assumptions
    with stated=true)."""
    return [" ".join(a["where"].split()) for a in assumptions or []
            if isinstance(a, dict) and a.get("stated") and isinstance(a.get("where"), str) and a["where"].strip()]


def quote_block(assumptions: list | None) -> str:
    """Prompt block for a stage that (re)writes instruction.md: the exact quotes S7 requires, one per line."""
    quotes = stated_quotes(assumptions)
    if not quotes:
        return ""
    lines = "\n".join(f"- {json_quote(q)}" for q in quotes)
    return ("\nThe S7 gate assumptions_stated requires each of these exact statement quotes (from the spec's "
            "generator_assumptions[].where) to appear word for word in instruction.md.  Keep every one verbatim in "
            "the sentence that discloses that assumption (Markdown emphasis may be added around it; do not reword, "
            "split, abbreviate or re-punctuate it):\n" + lines + "\n")


def json_quote(q: str) -> str:
    import json
    return json.dumps(q, ensure_ascii=False)


def statement_body(text: str) -> str:
    """Author-written body of instruction.md with harness-generated notes/markers/footer stripped."""
    body = strip_time_note(text)
    body = _MARKER_RE.sub("", body, count=1)
    return body.replace(_CI_FOOTER, "").strip()


def statement_word_count(text: str) -> int:
    return len(_WORD_RE.findall(statement_body(text)))


def statement_length_issues(text: str, max_words: int = MAX_INSTRUCTION_WORDS) -> list[str]:
    n = statement_word_count(text)
    if max_words > 0 and n > max_words:
        return [f"{n} words exceeds {max_words}-word limit"]
    return []


def _parse_number_scales(line: str, m: re.Match) -> list[float]:
    try:
        value = abs(float(m[0].replace(",", "").replace("−", "-")))
    except ValueError:
        return []
    suffix = line[m.end():].lstrip()
    power = re.match(r"(?:[×x·]|\\times)\s*10\s*\^\s*\{?([-+−]?\d+)\}?", suffix)
    if power:
        value *= float("1e" + power[1].replace("−", "-"))
        suffix = suffix[power.end():].lstrip()
    return [value, value / 100.0] if suffix.startswith("%") else [value]


def _matches_threshold(scales: list[float], target: float) -> bool:
    return any(math.isclose(v, target, rel_tol=1e-6, abs_tol=1e-12) for v in scales)


def thresholds_leaked(text: str, thresholds: dict | None = None) -> list[str]:
    """Return masked excerpts for lines in instruction.md that expose numeric pass thresholds.

    Non-trivial threshold values (not 0 or 1) are flagged whenever they appear in a criterion/pass-line
    context (operator, cutoff word, or markdown table cell); trivial thresholds (0 or 1) are flagged only
    when the exact metric name and a cutoff operator appear on the same line.  Matched threshold numbers
    are masked as <NUMBER> so repair logs never echo private pass lines.
    """
    if not thresholds:
        return []
    nontrivial = {abs(float(t["threshold"])) for t in thresholds.values()
                  if t.get("threshold") is not None and not math.isclose(abs(float(t["threshold"])), 0.0, abs_tol=1e-12)
                  and not math.isclose(abs(float(t["threshold"])), 1.0, abs_tol=1e-12)}
    trivial_by_metric = {k: abs(float(t["threshold"])) for k, t in thresholds.items()
                         if t.get("threshold") is not None and (
                             math.isclose(abs(float(t["threshold"])), 0.0, abs_tol=1e-12)
                             or math.isclose(abs(float(t["threshold"])), 1.0, abs_tol=1e-12))}
    metric_names = list(thresholds.keys())
    body = statement_body(text)
    out, seen = [], set()
    for line in body.splitlines():
        if not line.strip():
            continue
        is_table_crit = ("|" in line) and (
            bool(_TABLE_CRIT.search(line))
            or any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", line) for name in metric_names)
        )
        hit_values: set[float] = set()
        for m in _NUMBER.finditer(line):
            scales = _parse_number_scales(line, m)
            if not scales:
                continue
            matched_nt = [t for t in nontrivial if _matches_threshold(scales, t)]
            if matched_nt:
                before = line[max(0, m.start() - 60):m.start()]
                after = line[m.end():min(len(line), m.end() + 40)]
                if _CRITERION_BEFORE.search(before) or _CRITERION_AFTER.search(after) or is_table_crit:
                    hit_values.update(matched_nt)
            if trivial_by_metric and _TRIVIAL_OP.search(line):
                for name, tval in trivial_by_metric.items():
                    if _matches_threshold(scales, tval) and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", line):
                        hit_values.add(tval)
        if not hit_values:
            continue
        masked = _NUMBER.sub(
            lambda nm: "<NUMBER>" if any(_matches_threshold(_parse_number_scales(line, nm), hv)
                                         for hv in hit_values) else nm[0],
            line.strip(),
        )[:240]
        if masked not in seen:
            seen.add(masked)
            out.append(masked)
    return out


def statement_recipe_issues(text: str) -> list[dict]:
    """Flag solving recipes, explicit solving advice, and library restrictions in instruction.md.

    Numbered high-level task objectives (e.g. '1. Estimate the rigid transform...') are allowed;
    step-by-step recipes are flagged on explicit 'Step N' / '1. First/Then/Next/Finally' cues,
    under method/procedure headings, or in a contiguous 3+ line procedural algorithm sequence.
    """
    body = statement_body(text)
    lines = body.splitlines()
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(rule: str, line: str) -> None:
        excerpt = line.strip()[:240]
        key = (rule, excerpt)
        if excerpt and key not in seen:
            seen.add(key)
            out.append(dict(rule=rule, excerpt=excerpt))

    in_recipe_section = False
    proc_run: list[str] = []

    def flush_run() -> None:
        if len(proc_run) >= 3:
            for item in proc_run:
                add("step_recipe", item)
        proc_run.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            flush_run()
            in_recipe_section = bool(_RECIPE_HEADING.match(stripped))
        if not stripped:
            flush_run()
            continue
        for rx, rule in ((_ADVICE, "solving_advice"), (_LIB_ONLY, "library_restriction")):
            if rx.search(line):
                add(rule, line)
        if _SCORING_LINE.search(line):
            flush_run()
            continue
        if _EXPLICIT_STEP.match(line) or (in_recipe_section and _PROC_STEP.match(line)):
            flush_run()
            add("step_recipe", line)
        elif _PROC_STEP.match(line):
            proc_run.append(line)
        else:
            flush_run()
    flush_run()
    return out
