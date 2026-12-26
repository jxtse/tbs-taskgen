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
_CI_FOOTER_RE = re.compile(
    r"\n*You have \d+(?:\.\d+)? seconds to complete this task\. Do not cheat by using online solutions "
    r"or hints specific to this task\.\s*$", re.I)
_OFFICIAL_TIME_NOTE_RE = re.compile(
    r"\n*## Verifier time limit\nThe verifier runs `solution_cli\.py` once on each hidden input set, on \d+ CPU cores\.[^\n]*\n?",
    re.S)
_WORD_RE = re.compile(r"\w+")
_CRITERION_BEFORE = re.compile(
    r"(?:[<>]=?|[≤≥]|\\(?:leq?|geq?)\b|\bat (?:least|most)|\b(?:less|greater) than|\b(?:above|below|under|over)|"
    r"\bwithin|\bno (?:more|less|worse) than|\bexceed(?:ing|s)?|\bthreshold(?:\s+(?:of|is))?|"
    r"\btolerance(?:\s+(?:of|is))?|\bcutoff(?:\s+(?:of|is))?|\bfloor(?:\s+(?:of|is))?|\bcap(?:\s+(?:of|is))?|"
    r"\bminimum(?:\s+(?:of|is))?|\bmaximum(?:\s+(?:of|is))?|\bbound(?:\s+(?:of|is))?|"
    r"\btarget(?:\s+(?:of|is))?|\bmust (?:be|reach))\s*[:=`$*±~|_ ]*$", re.I)
_FILTER_INEQ_BEFORE = re.compile(
    r"(?:[<>]=?|[≤≥]|\b(?:above|below|over|under|greater than|less than))\s*[:=`$*±~|_ ]*$", re.I)
_WITHIN_BEFORE = re.compile(r"\bwithin\s*[:=`$*±~|_ ]*$", re.I)
_DATA_FILTER_CTX = re.compile(
    r"\b(?:include|exclude|filter|keep|retain|select|drop|ignore|discard|mask|observations?|samples?|"
    r"records?|rows?|events?|pixels?|voxels?|points?|reads?|entries)\b", re.I)
_MATCH_DEF_CTX = re.compile(
    r"\b(?:(?:are|is)\s+(?:matched|paired|associated)|"
    r"(?:matched|paired|associated)\s+(?:one-to-one|closest\s+first|nearest|"
    r"to\s+(?:injected|true|ground[- ]truth|catalog|reference|observed)\b)|"
    r"count(?:ed|s)?\s+as\s+(?:a\s+)?(?:true\s+positive|hit|match|detection))\b", re.I)
_EVAL_CTX = re.compile(
    r"\b(?:pass(?:es|ed|ing)?|scor(?:e|ed|es|ing)|metrics?|error|rmse|mae|nrmse|accuracy|recall|precision|"
    r"f1|auc|correlation|threshold|toleran\w*|cutoff|verdict|grader|verifier|must\s+(?:be|reach))\b", re.I)
_PASS_REQ_CTX = re.compile(
    r"\b(?:pass(?:es|ed|ing)?|to\s+pass|must\b|should\b|only\s+if|succeed(?:s|ed|ing)?|success\w*\b|"
    r"valid\b|invalid\b|accept(?:ed|s|ance)?\b|require[ds]?\b|credit\b|award(?:ed|s)?\b|earn(?:s|ed|ing)?\b|"
    r"point[s]?\b|verdict|threshold|cutoff|criteri(?:on|a)\b|qualif(?:y|ies|ied)\b|satisf(?:y|ies|ied)\b|"
    r"score[ds]?\b|scoring\b|reward\b|fail(?:s|ed|ing|ure)?\b|otherwise\b|reject(?:ed|s)?\b|"
    r"penal(?:ty|i[sz]\w*)\b|disqualif\w*\b|solution|submission|grader|verifier|error|rmse|mae|nrmse)\b", re.I)
_RANGE_AFTER = re.compile(
    r"^\s*[*_` ]*(?:%|percent\b|per\s+cent\b)?\s*[*_` ]*(?:[-–—−~]|to\b|through\b)\s*[*_` ]*[-+−]?(?:\d|\.\d)",
    re.I)
_SENT_END_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT = re.compile(
    r"(?<=[.!?;])\s+|,?\s+\b(?:and|but|while|whereas|otherwise|or\s+else)\b\s+|,\s*(?:with|where|if|when|unless)\b\s*",
    re.I)
_LIST_START = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)")
_MD_TABLE_ROW = re.compile(r"^(?:\|[^|]+\|[^|]+\|\s*$|.*\s\|\s.*)$")
_RANGE_CONT_LINE = re.compile(r"^\s*[-–—−~]\s*[*_` ]*[-+−]?(?:\d|\.\d)")
_PREV_ENDS_NUM = re.compile(r"(?:\d|%|percent|per\s+cent)[*_` ]*$", re.I)
_CRITERION_AFTER = re.compile(
    r"^\s*(?:%|percent\b|per\s+cent\b|\b[a-zA-Zµμ/²³-]{1,8}\b)?\s*(?:or (?:less|more|better|higher|lower|fewer|greater)|"
    r"(?:max(?:imum)?|min(?:imum)?|threshold|tolerance|cutoff|floor|cap|limit|bound)\b|"
    r"(?:below|above|under|over)\b)", re.I)
_PASS_HEADING = re.compile(
    r"^#{1,4}\s+.*\b(?:pass(?:ing)?|acceptance|success|grading|scoring)\s+(?:criteria|thresholds?|targets?|rules?|requirements?)\b",
    re.I)
_PASS_ASSIGN = re.compile(
    r"\b(?:to\s+pass|pass(?:es|ed|ing)?(?:\s+(?:if|criteria|line|threshold|target|rule))?|must\s+(?:be|reach)|acceptance)\b",
    re.I)
_TABLE_CRIT = re.compile(
    r"(?:<=|>=|≤|≥|\bat (?:least|most)|\bthreshold|\btoleran|\bpass|\btarget|\bcutoff|\bfloor|\bcap\b|\bmust\b)", re.I)
_TRIVIAL_OP = re.compile(
    r"(?:<=|>=|≤|≥|==|=|\bat (?:least|most)|\bthreshold|\bpass(?:es|ing)?\b|\bmust\s+(?:be|reach|equal)\b|\brequired\b|100\s*(?:%|percent\b|per\s+cent\b))",
    re.I)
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
    body = _OFFICIAL_TIME_NOTE_RE.sub("\n", body)
    body = _MARKER_RE.sub("", body, count=1)
    body = _CI_FOOTER_RE.sub("", body)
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
    if suffix.startswith("%") or re.match(r"^(?:percent|per\s+cent)\b", suffix, re.I):
        return [value, value / 100.0]
    return [value]


def _slice_around(text: str, pos: int, splitter: re.Pattern) -> str:
    """Return the segment of `text` delimited by `splitter` containing offset `pos`."""
    start = 0
    for m in splitter.finditer(text):
        if m.start() < pos:
            start = m.end()
        else:
            return text[start:m.start()]
    return text[start:]


def _paragraph_context(stripped_lines: list[str]) -> list[tuple[str, int]]:
    """Map each line index to `(joined_paragraph, line_start_offset)` across soft line wraps.

    Blank lines, Markdown headings, table rows, and list-item starts begin a fresh paragraph so
    multi-line sentences stay intact while distinct bullets and sections never bleed together.
    """
    n = len(stripped_lines)
    res: list[tuple[str, int]] = [("", 0)] * n
    i = 0
    while i < n:
        s = stripped_lines[i]
        if not s:
            i += 1
            continue
        if s.startswith("#") or _MD_TABLE_ROW.match(s):
            res[i] = (s, 0)
            i += 1
            continue
        j = i + 1
        while j < n:
            nxt = stripped_lines[j]
            if not nxt or nxt.startswith("#") or _MD_TABLE_ROW.match(nxt):
                break
            if _LIST_START.match(nxt) and not (_RANGE_CONT_LINE.match(nxt) and _PREV_ENDS_NUM.search(stripped_lines[j - 1])):
                break
            j += 1
        parts: list[str] = []
        offsets: list[int] = []
        off = 0
        for k in range(i, j):
            offsets.append(off)
            parts.append(stripped_lines[k])
            off += len(stripped_lines[k]) + 1
        para = " ".join(parts)
        for idx, k in enumerate(range(i, j)):
            res[k] = (para, offsets[idx])
        i = j
    return res


def _matches_threshold(scales: list[float], target: float) -> bool:
    return any(math.isclose(v, target, rel_tol=1e-6, abs_tol=1e-12) for v in scales)


def thresholds_leaked(text: str, thresholds: dict | None = None) -> list[str]:
    """Return masked excerpts for lines in public text that expose numeric pass thresholds.

    Non-trivial threshold values (not 0 or 1) are flagged when governed by a pass/cutoff cue
    (including wrapped lines, textual percentages, markdown tables, and pass-criteria sections),
    while skipping pure data-filtering inequalities like 'Only include observations above 0.042 mV'.
    Trivial thresholds (0 or 1) are flagged when the exact metric name and an operator or requirement
    cue (including '100%') appear on the same line or under a pass-criteria heading.
    Matched threshold numbers are masked as <NUMBER> so repair logs never echo private pass lines.
    """
    if not thresholds:
        return []
    nontrivial_entries = [
        (abs(float(t["threshold"])), str(t.get("direction") or "").strip())
        for t in thresholds.values()
        if t.get("threshold") is not None
        and not math.isclose(abs(float(t["threshold"])), 0.0, abs_tol=1e-12)
        and not math.isclose(abs(float(t["threshold"])), 1.0, abs_tol=1e-12)
    ]
    nontrivial = {v for v, _ in nontrivial_entries}
    nontrivial_upper = {v for v, d in nontrivial_entries if d not in (">=", ">")}
    trivial_by_metric = {k: abs(float(t["threshold"])) for k, t in thresholds.items()
                         if t.get("threshold") is not None and (
                             math.isclose(abs(float(t["threshold"])), 0.0, abs_tol=1e-12)
                             or math.isclose(abs(float(t["threshold"])), 1.0, abs_tol=1e-12))}
    metric_names = list(thresholds.keys())
    all_threshold_vals = nontrivial | set(trivial_by_metric.values())
    body = statement_body(text)
    stripped_lines = [ln.strip() for ln in body.splitlines()]
    para_ctx = _paragraph_context(stripped_lines)
    out, seen = [], set()
    in_pass_section = False
    prev_stripped = ""
    for line_idx, stripped in enumerate(stripped_lines):
        if not stripped:
            prev_stripped = ""
            continue
        para_text, para_off = para_ctx[line_idx]
        if stripped.startswith("#"):
            in_pass_section = bool(_PASS_HEADING.match(stripped))
        has_metric = any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", stripped, re.I) for name in metric_names)
        is_table_crit = ("|" in stripped) and (bool(_TABLE_CRIT.search(stripped)) or has_metric)
        is_pass_kv = in_pass_section and (has_metric or bool(_TABLE_CRIT.search(stripped)) or ":" in stripped)
        is_pass_assign = bool(_PASS_ASSIGN.search(stripped)) and (has_metric or "=" in stripped)
        prev_has_metric = bool(prev_stripped and any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", prev_stripped, re.I) for name in metric_names))
        prev_ends_within = bool(prev_stripped and _WITHIN_BEFORE.search(prev_stripped))
        prev_ends_crit = bool(prev_stripped and (
            _CRITERION_BEFORE.search(prev_stripped)
            or (re.search(r"[:=]\s*[*_` ]*$", prev_stripped) and (bool(_PASS_ASSIGN.search(prev_stripped)) or prev_has_metric))
        ))
        hit_values: set[float] = set()
        for m in _NUMBER.finditer(stripped):
            scales = _parse_number_scales(stripped, m)
            if not scales:
                continue
            matched_nt = [t for t in nontrivial if _matches_threshold(scales, t)]
            if matched_nt:
                before = stripped[max(0, m.start() - 60):m.start()]
                after = stripped[m.end():min(len(stripped), m.end() + 40)]
                p_start = para_off + m.start()
                p_end = para_off + m.end()
                after_full = para_text[p_end:min(len(para_text), p_end + 48)]
                leading_before = stripped[:m.start()].lstrip("*_` ")
                crit_before = bool(_CRITERION_BEFORE.search(before))
                wrapped_within = bool(leading_before == "" and prev_ends_within)
                wrapped_crit = bool(leading_before == "" and prev_ends_crit and not wrapped_within)
                within_only = bool((crit_before and _WITHIN_BEFORE.search(before)) or (not crit_before and wrapped_within))
                # Pure data-filter phrases ("Only include observations above 0.042 mV" or
                # "Filter rows with signal >= 0.042 mV") are not pass thresholds
                if (crit_before and _FILTER_INEQ_BEFORE.search(before)
                        and _DATA_FILTER_CTX.search(stripped) and not has_metric
                        and not _EVAL_CTX.search(stripped) and not in_pass_section):
                    crit_before = False
                sentence = _slice_around(para_text, p_start, _SENT_END_SPLIT)
                clause = _slice_around(para_text, p_start, _CLAUSE_SPLIT)
                sent_has_metric = any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", sentence, re.I) for name in metric_names)
                is_within_range = bool(_RANGE_AFTER.match(after_full))
                has_pass_req = bool(_PASS_REQ_CTX.search(sentence))
                # Event-matching window definitions ("Detections are matched ... within 0.5 s of origin time")
                # define TP/FP association, not a numeric pass threshold. Exemption is scoped to the
                # semicolon-bounded clause, while pass/metric vetoes apply across the full logical sentence.
                within_active = crit_before or wrapped_within
                if (within_only and within_active and not is_within_range and _MATCH_DEF_CTX.search(clause)
                        and not sent_has_metric and not has_pass_req and not in_pass_section):
                    crit_before = False
                    within_active = False
                assign_before = bool(is_pass_assign and re.search(r"[:=]\s*[*_` ]*$", before))
                other_cue = bool(_CRITERION_AFTER.search(after) or is_table_crit or is_pass_kv
                                 or assign_before or wrapped_crit)
                # Non-range proximity "within X" without explicit metric/pass requirement is strictly an
                # upper-bound (<=) cue and must not collide with a >= threshold (e.g. cc_accuracy >= 0.5).
                if within_active and within_only and not other_cue:
                    if is_within_range or sent_has_metric or has_pass_req or in_pass_section:
                        hit_values.update(matched_nt)
                    else:
                        matched_for_cue = [t for t in matched_nt if t in nontrivial_upper]
                        if matched_for_cue:
                            hit_values.update(matched_for_cue)
                elif crit_before or other_cue:
                    hit_values.update(matched_nt)
            if trivial_by_metric and (_TRIVIAL_OP.search(stripped) or is_pass_kv or is_pass_assign or (stripped[:m.start()].lstrip("*_` ") == "" and prev_ends_crit)):
                for name, tval in trivial_by_metric.items():
                    if _matches_threshold(scales, tval) and (
                        re.search(rf"(?<!\w){re.escape(name)}(?!\w)", stripped, re.I)
                        or (stripped[:m.start()].lstrip("*_` ") == "" and prev_ends_crit and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", prev_stripped, re.I))
                    ):
                        hit_values.add(tval)
        prev_stripped = stripped
        if not hit_values:
            continue
        # Redact every matching threshold number on the leaking line (never leak a second threshold on mixed lines)
        masked = _NUMBER.sub(
            lambda nm: "<NUMBER>" if any(_matches_threshold(_parse_number_scales(stripped, nm), tv)
                                         for tv in all_threshold_vals) else nm[0],
            stripped,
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
            # Preserve numbered procedural runs across Markdown blank-line list spacing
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
