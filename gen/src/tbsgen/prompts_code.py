"""Instructions for the code-grounded agent jobs (S4c runnability, S5G task authoring).  Versioned like prompts.py."""

from .prompts import ASSUMPTION_RULES, GRADING_RULES

# cg-v6.1: the cg-v6 legacy (no task image) contract plus the lessons catalogue; still < cg-v7 (no image prompt)
LEGACY_CODE_PROMPT_VERSION = "cg-v6.1-lessons-v2"
CODE_PROMPT_VERSION = "cg-v10-lessons-v2"

S4C_RUNNABILITY = """# Runnability check of a paper's published code ({item})

You are preparing the authors' own code of a scientific paper so that a later step can build a benchmark task on it.
Work in this container (you are root; network access is allowed while you install things).

## Inputs (read-only copies)
- `/work/paper.txt` — the paper's full text; `/work/candidate.json` — title / DOI / abstract.
- `/work/repo/` — the authors' repository (or unpacked archive), pinned: `/work/code.json` (commit / archive sha256,
  languages, dependency files, licence file).

## Your job (time limit about {minutes} minutes; be efficient)
1. Read the README / docs / dependency files.  Decide the language(s) and how the authors intend the code to be run.
2. Install what is needed **inside this container** (apt, pip, conda/mamba, R `install.packages` / `BiocManager`,
   Julia `Pkg`, cargo, make / cmake ...).  Any language is fine.  Use CPU only: never install CUDA.
   MATLAB code: try GNU Octave (`apt-get install octave`) first.
3. Run **one** real example of the authors' code end to end **through the receipt wrapper**:
   `/work/tbsgen-run.sh <command>` (it records the command, exit code and log under /app/out/runs/; S4c accepts
   "runnable" only with such a receipt of exit code 0 whose command equals "entry" below).  The example: their example / demo / test suite / main entry point on
   the data shipped with the repository or on small synthetic input you create.  It counts only if the authors'
   own code computes a numerical result (an import that succeeds is not enough).  Keep the run under 15 minutes on
   4 CPUs; reduce sizes / iterations if the documented example is bigger.
4. Write the results:
   - `/app/out/runnability.json`:
     `{{"runnable": true|false, "reason": "<one of: ok, needs_gpu, needs_commercial_license, needs_mathematica,
       matlab_octave_incompatible, build_failed, install_failed, missing_data, crashes, too_slow, no_entry_point,
       other>", "language": "...", "entry": "<command you ran>", "seconds": <runtime of the example>,
       "install": ["<shell commands that set up the environment, in order>"],
       "outputs": "<what the run produced: files / printed numbers>", "notes": "..."}}`
   - `/app/out/run.log` — the full log of the successful (or last failed) run.
   - `/app/out/HOWTO.md` — for the next agent: how to install and run the authors' code, the main functions /
     classes and what they compute (file:line), the inputs they expect (formats, shapes, units), where real or
     example data lives in the repo, simulators / data generators the authors provide, runtime of a typical call,
     pitfalls you hit.  Be concrete; this is the only memory the next step gets.
   - `/app/out/setup.sh` — a shell script that reproduces the installation from a fresh `python:3.11-slim`
     container (the commands you actually used; it may download packages).
5. Not runnable (`runnable: false`) when: it needs a GPU, MATLAB without a working Octave fallback, Mathematica, a
   commercial licence or solver, data you cannot obtain, or it still fails after reasonable effort.  Say why.

Do not modify `/work/repo` in place (copy it to /app/repo if you need to patch something, and list the patches in
HOWTO.md).  Do not upload anything anywhere.

Process hygiene: this agent itself runs as a process in the container.  Never kill by pattern (`pkill -f`, `killall`,
`ps | grep ... | xargs kill`): record the PID of each background job you start (`cmd & echo $! >> /app/work/pids`) and
kill only those PIDs.  A pattern kill once matched the agent and ended the job without its results.
"""

_S5G_TEMPLATE = """# Build a benchmark task from a paper and its authors' code ({item})

You are an expert task author for a scientific-computing benchmark (Terminal-Bench Science style).  You write a task
that a strong AI agent must solve in an offline container **without** access to the authors' code.  You have the
paper, the authors' code (installed and runnable here) and the harness contract.  Work in this container (root;
network allowed for installing).  Time limit about {minutes} minutes; spend it on getting a task that truly
separates a correct expert solution from simpler approaches.

## Inputs (read-only)
- `/work/paper.txt`, `/work/candidate.json` — the paper.
- `/work/repo/` — the authors' code, pinned (`/work/code.json`; `.tbsgen-remote-repo` names the pin).  `/work/HOWTO.md`, `/work/runnability.json` — how to
  install and run it (from the previous step: follow `install` / `setup.sh` there first).
- `/work/contract/S5_SPEC.txt` and `/work/contract/S6A_GEN.txt` — the harness contract the pipeline uses everywhere
  (`{{...}}` are template slots: ignore them).  Your files must satisfy it exactly: the same locations
  (/app/data, /app/output, /tests/truth, /tests/hidden, solution_cli.py for PROG), the same spec JSON keys, the same
  baselines rules, `tests/measure.py` with `compute()` using only `_metrics` helpers (`/work/contract/METRICS_API.txt`,
  helper source `/work/contract/_metrics_template.py`).
- Allowed forms: {forms}.  Expert time {hours_lo}-{hours_hi} hours.

## Deliverable: `/app/out/` with exactly this layout
```
/app/out/_spec/spec.json           the S5 spec JSON (all keys of S5_SPEC; "method_names" must list the paper's
                                   method name AND the authors' repository / package names)
/app/out/_spec/author_code.json    {{"repo": "...", "pin": "...", "package_names": [...], "main_functions": [...],
                                    "reference_uses": "<which author functions the reference calls or ports>",
                                    "data_from": "<repo data / author simulator / own generator>",
                                    "notes": "..."}}
/app/out/task/instruction.md       the statement the solver sees
/app/out/task/generator/generate.py
/app/out/task/solution/solve.py
/app/out/task/tests/measure.py
/app/out/task/baselines/mid.py
/app/out/task/baselines/naive.py
@LAYOUT@/app/out/report.md                 what you built, the measured reference / mid / naive metric values per seed
```

## Grounding in the authors' code (this is the point of this pipeline)
- The **reference solution** should call or port the authors' implementation of the paper's method (port = copy the
  needed functions into `solution/solve.py`, self-contained; credit the source file in a comment).  It must run in
@RUNTIME@
- **Data**: prefer the real data shipped with the repository or the authors' own simulator / data generator; vary
  seeds / parameters for the hidden (PROG) inputs.  Synthetic data from your own generator is the fallback.
- `generator/generate.py <seed>` must be deterministic in the seed and run with the same pinned stack (it runs in a
  network-less container with only that stack; it cannot call the authors' code).

@FORMATS@

## No leaks of the authors' implementation
- `instruction.md` must not name the repository, the package, the authors' function / class names, or their file
  names.  Describe the method scientifically (as the paper does), not by pointing at code.
@ENVIRONMENT@

## Iterate until it works (you can run everything here)
Run, from `/app/out/task`: `python generator/generate.py 0` and `1`, the reference and both baselines on the
generated data (copy environment/data to /app/data, outputs to /app/output, truth to /tests/truth exactly as the
harness does), then `tests/measure.py`.  Required: the reference beats naive on every metric; mid fails 1-2
criteria and naive fails >= 2 at thresholds halfway (log scale) between reference and mid / naive; the reference
finishes in < 15 min on 2 CPUs; the generator in < 5 min.  If they do not separate, change the task (metrics,
mid_drop, hidden shift), not the numbers.  Record the measured values in report.md.

Do not write thresholds; the pipeline measures and sets them.  Do not upload anything.

Process hygiene: this agent itself runs as a process in the container.  Never kill by pattern (`pkill -f`, `killall`,
`ps | grep ... | xargs kill`): record the PID of each background job you start (`cmd & echo $! >> /app/work/pids`) and
kill only those PIDs.  A pattern kill once matched the agent and ended the job without its results.
"""


_S5G_TEMPLATE += "\n" + ASSUMPTION_RULES + "\n" + GRADING_RULES

LEGACY_AUTHOR = _S5G_TEMPLATE.replace("@LAYOUT@", "").replace("@FORMATS@", """Prefer original scientific formats (FITS, HDF5/NetCDF, FASTA/FASTQ/BAM-like text, mzML, CIF/PDB,
DICOM, VTK, raw instrument logs). Preserve missing values, mixed units/formats, outliers and instrument
artefacts when the paper handles them. List data_formats and any extra_pip reader pins (name==version,
at most eight, available as wheels or pure Python and already installed in the configured sandbox image).""").replace("@RUNTIME@", """  the task image: python 3.11 with exactly numpy 2.1.3, scipy 1.14.1, pandas 2.2.3, scikit-learn 1.5.2,
  statsmodels 0.14.4 (offline; additional format readers require matching pins in the sandbox image) -- **never** the authors' repository or package (the solver
  must not get it).  Test that in a fresh venv with only those pins.  If the authors' code is not Python or needs
  other packages, use it at **build time only**: run it here to produce ground truth / reference outputs for fixed
  inputs, store them under `generator/assets/` (small, < 20 MB, with `generator/assets/PROVENANCE.md`: exact
  commands, commit), have `generate.py` read them, and write the reference as a faithful Python re-implementation
  checked against those assets.""").replace(
    "@ENVIRONMENT@", """- Do not write `task/environment/` (the pipeline builds the task image itself and discards that directory).  The
  solver's environment never gets `/work/repo` or the authors' package.""")

S5G_AUTHOR = _S5G_TEMPLATE.replace(
    "@LAYOUT@", "/app/out/task/environment/Dockerfile and its dependency manifests\n").replace(
    "@FORMATS@", """Use the field's standard tools and native formats when applicable, unless a single tool call would
trivially solve the task. Examples include BAM/CRAM with samtools or pysam, FITS with astropy, NetCDF with xarray,
mzML, PDB/mmCIF, DICOM/NIfTI and GeoTIFF with rasterio. Package hosts are allowlisted in this authoring container:
install the tools here to test. Preserve realistic units, missing values, outliers and instrument artefacts.
List the file extensions present in the generated public data in spec.data_formats (for example, ["bam", "bai"]).""").replace("@RUNTIME@", """  the task image with the packages declared in the spec.
  Port the method into the reference. Never install the paper's package, repository or an end-to-end solver.""").replace(
    "@ENVIRONMENT@", """- Deliver task/environment/Dockerfile. Prefer a maintained domain base from Docker Hub, quay.io or ghcr.io
  (condaforge/miniforge3, rocker/r-ver, Bioconductor), or python:3.11-slim plus field packages.
  For every FROM write a specific tag, never latest; the pipeline pins the linux/amd64 manifest digest on the build host.
  An already verified digest is also accepted. Target linux/amd64. Keep the image under the configured size cap.
  Install only exact pip name==version, conda name=version or apt pkg=version pins. You can COPY pinned requirements
  or a conda @EXPLICIT lock with hashed URLs (each manifest <=1 MB, total context <=5 MB). Verify downloads with
  an explicit output filename per URL and a literal SHA-256 check per file in the same RUN. No entrypoint, CMD, EXPOSE or VOLUME. Finish as root. Include python >=3.10,
  pytest, bash and nobody. The verifier's Python and its import and executable paths must be read-only for nobody.
  S6I sets /app as WORKDIR. PKG adds generated data. Do not copy data, tests, solution,
  generator or other source files. Remove all generated data from the delivered environment/ after testing.
- The generator, solver and verifier must run offline. Prefer the paper's real data, native formats and realistic
  sizes within the configured public-data cap. There is no Docker-in-Docker. Test the reference in a clean
  venv/conda environment with the same pins. The pipeline builds the real image later. Record your exact commands
  in report.md, identify all installed packages relevant to the method and explain why none solves it end to end.
- Add image to spec.json with base (exact reference in the final FROM), packages (Python import names to smoke-test
  offline, e.g. sklearn rather than scikit-learn) and notes (other tools and why you chose this environment).""") + """
## Check the spec before you finish (required)
The pipeline runs `/work/contract/check_spec.py` (the same validation code) on your `_spec/spec.json` and drops the
whole job on any error it reports.  Run `python3 /work/contract/check_spec.py /app/out/_spec/spec.json` after your
last edit of spec.json (and after any Dockerfile change), fix every reported error, and finish only when it prints
`OK`.  Write image.packages as bare import names (`numpy`, not `numpy==2.1.3`); versions belong in the Dockerfile.
"""
# what earlier tasks got wrong, with the self-check script that tests the mechanical rules (lessons.py)
_LESSONS = __import__("tbsgen.lessons", fromlist=["author_section"]).author_section()
S5G_AUTHOR += _LESSONS

CONTEXT_HYGIENE = """
## Context and token hygiene (keep sessions fast and concise)
- Redirect verbose install, build, and test logs (`pip`, `apt-get`, `conda`, `R`, `pytest`, long runs) to a file
  such as `/tmp/cmd.log` and inspect only the exit code and `tail -n 50 /tmp/cmd.log`.
- Never `Read` images (PNG/PDF), archives, or large data files (>50 KB) into context; summarize them with short
  Python scripts instead.
- Read `/work/paper.txt` selectively (outline section headings or grep for method/equations/experiments) rather
  than printing the entire paper at once.
- Batch related inspection or validation commands into one Bash call to minimize round-trips, and avoid single
  blocking commands longer than ~4 minutes where possible so prompt cache stays warm.
"""


def author_version(cfg, images):
    """Recorded S5G prompt version: the base version unless an opt-in section is appended (code.context_hygiene,
    code.image_lint_contract); each opt-in section gets its own minor version, both share the same numeric gates."""
    if not images:
        return LEGACY_CODE_PROMPT_VERSION
    c = cfg["code"]
    return author_prompt_version(images, c.get("image_lint_contract", False), c.get("context_hygiene", False))

LEGACY_AUTHOR += _LESSONS          # the authoring job without task images (taskimage.enabled = false) gets them too

IMAGE_LINT_SECTION = """
## Image dependency setup and lint
- If `/work/setup.sh` exists (from S4c runnability), inspect and reuse its verified system/Python package versions
  instead of rediscovering dependencies from scratch.
- If delivering `task/environment/Dockerfile`, run `python3 /work/contract/lint_image.py /app/out/task/environment /app/out/_spec/spec.json`
  and fix every reported error before finishing.
"""

FRONTIER_AUTHORING = """
## Frontier-grade difficulty & anti-brute-force contract (target: 8-hour frontier reasoning agents)
This task will be evaluated by frontier reasoning agents (Gemini 4 Neon / Claude Opus 5.5) with up to 8 hours of
compute and full Python/SciPy/PyTorch/R ecosystems.  Standard single-pass synthetic textbook tasks are solved in
20–60 minutes by iterative debugging.  Design this task so that a strong frontier solver genuinely fails unless it
derives and implements the paper's true scientific method:

1. **Strong, independent `baselines/mid.py` (never a crippled ablation)**:
   - `baselines/mid.py` MUST represent a **competent, well-engineered frontier-agent first attempt** (a tuned generic
     modern estimator, standard library optimizer/ML/statistical solver, or clean decoupled two-stage pipeline tuned
     properly on the public data) — NOT a trivially broken copy of `solution/solve.py` with one obvious constant or
     step deleted.
   - `mid.py` should look plausible on public diagnostics yet fail 1–2 scientifically decisive hidden/coupled criteria
     by a wide margin because the generic/decoupled family hits a structural ceiling that only the paper's principled
     method overcomes.
2. **Real empirical data & non-trivial scientific structure over clean toy simulators**:
   - Strongly prefer **real empirical / experimental / multi-source / noisy datasets shipped in `/work/repo/`** (or
     coupled multi-regime data preserving realistic missingness, censoring, artefacts, heteroscedasticity, or
     ill-conditioning) over clean synthetic toy data that an agent can brute-force fit over 2 hours.
   - Build **genuine multi-stage scientific coupling** (2–3 interdependent stages where upstream approximation error
     propagates nonlinearly into downstream targets, or structural identifiability / conservation / boundary
     invariants) where iterative public-data curve-fitting cannot substitute for the paper's derivation.
   - Mental check before finalizing: *"If I gave a brilliant scientist 8 hours with Python/SciPy/PyTorch and full
     public data, why would a strong generic iterative pipeline fail while the paper's principled method succeeds
     cleanly?"*  Document that reasoning in `report.md` and `difficulty_design.json`.
3. **Strict fairness (no artificial traps)**:
   - Never rely on `1e-6` numerical-floor tolerances, ambiguous statements, undocumented conventions, or hidden
     format quirks.  Every requirement and disclosed hidden regime shift must be crystal clear and fair.
"""

FRONTIER_EMPIRICAL_HOLDOUT = """
## Empirical holdout & converged-truth contract (mandatory anti-false-hard rules)
1. **NEVER use an unconverged iterative solver output as ground truth**:
   - Ground truth (`tests/truth/`) MUST be either:
     (a) **Real empirical / experimental / observational holdout measurements** shipped in `/work/repo/` (preferred:
         held-out samples, patients, tissues, proteins, astronomical targets, experimental replicates, sites, or
         time windows whose measured ground truth exists independently of any solver), OR
     (b) **Exact analytical / closed-form / provably converged ground truth** whose optimality/residual/conservation
         error is verified `< 1e-8` AND strictly invariant when run at 2x finer grid / 2x iteration budget.
   - **Convergence-monotonicity self-audit (record in `report.md`)**: verify explicitly that a solver converging
     10x tighter than the reference achieves an *equal or strictly better* score on every metric — never worse.
     An iterative solver stopped early (e.g., an unconverged proximal/MCMC/GD iterate that violates constraints or
     differs from the true optimum) is strictly forbidden as ground truth.
2. **Real-world blind generalization over synthetic solver-matching**:
   - Whenever `/work/repo/` ships real empirical data, construct **disclosed public calibration/development strata**
     and **held-out blind test strata** (cross-batch, cross-donor, cross-instrument, cross-site, cross-structure, or
     out-of-distribution regime holdouts) where genuine scientific modeling, confounding/artefact correction, or
     domain physics from the paper generalizes to unseen empirical truth while generic public-set tuning fails.
   - Avoid tasks where the sole hidden difficulty is matching a synthetic forward simulator's exact tuning knob.
3. **Statement hygiene (zero false S7/S8 gate drops)**:
   - Keep raw high-precision numeric constants (e.g., 6-7 digit Julian Dates like `2457532`, raw physical constants
     with >= 4 significant digits, or long numeric sample IDs) inside the input data/metadata files rather than as
     bare literals in `instruction.md` so automated threshold-leakage checks never false-trigger on domain epochs.
   - Every item listed in `spec.generator_assumptions` must appear verbatim in `instruction.md`.
"""

FRONTIER_HARDEN_EXTRA = """
## Frontier hardening bar (against 8-hour reasoning agents)
A frontier reasoning agent with an 8-hour budget can iterate for 1–3 hours and will smash minor parameter tweaks or
surface adjustments.  In this hardening round:
- Read `/work/student_feedback.json` carefully and identify the exact generic/shortcut mechanism the previous solver
  used.
- Upgrade `baselines/mid.py` so it matches or beats the previous solver's generic strategy, and introduce a genuinely
  harder **disclosed** scientific axis from the paper (deeper multi-stage coupling, a harder ill-conditioned or
  out-of-regime hidden stress suite, real-data heterogeneity / worst-stratum fidelity, or structural model
  identifiability) on which that upgraded `mid.py` provably fails while the paper's principled reference clears every
  metric with wide margin.
"""


def author_prompt_version(images, lint_contract, context_hygiene=False):
    if not images:
        return LEGACY_CODE_PROMPT_VERSION
    if lint_contract and context_hygiene:
        return "cg-v10.1-lessons-v2-context-image-lint"
    if lint_contract:
        return "cg-v10.1-lessons-v2-image-lint"
    if context_hygiene:
        return "cg-v10.1-lessons-v2-context"
    return CODE_PROMPT_VERSION


# appended to S5G_AUTHOR when difficulty.profile_path is set (difficulty.py)
S5G_DIFFICULTY = """
## Target the solver's known weak points (difficulty design)
`/work/weakness_profile.md` (profile `{profile_id}`) lists mechanisms by which the AI agents this benchmark is
calibrated on tend to fail, each with a legitimate authoring lever, how to show the lever works, and the forbidden
shortcuts.  Use it like this:
1. **First** read the paper and the authors' code and list the difficulties this scientific problem really has
   (what the paper says is hard, what the authors' code handles specially: residual structure, a richer model than
   the obvious one, coupled estimation, a regime / boundary / stability treatment, an estimator for an unknown
   setting, a discriminating diagnostic, ...).
2. **Then** pick 1-3 profile entries whose lever matches one of those real difficulties, and build the task so that
   the scored metrics depend on getting that point right.{preferred}  Do not force a lever the paper does not support; do not
   make the task harder in any way the profile forbids (ambiguous wording, hidden requirements, conventions that
   cannot be inferred, format traps, thresholds at the reference's edge, pure time pressure).
3. Make `mid_drop` / the naive baseline the approach that misses the lever (e.g. the generic method, the first
   plausible model without the residual-driven extension, the public-data-tuned setting), and **measure** it: the
   reference must pass and mid or naive must fail on the lever's metrics on every seed.  Put the measured values in
   report.md.
4. The statement must stay complete and fair: everything a careful expert needs is in the statement, the data notes
   or standard practice; a solver who investigates anomalies, validates independently and models from the paper's
   principles can pass.  Never mention the profile, weak points, ids or "traps" in any task file.

Also write `/app/out/_spec/difficulty_design.json` (internal; never shipped to solvers):
```
{{"profile": "{profile_id}",
 "levers": [{{"weakness_id": "<id from the profile>", "lever": "<what in this task exercises it>",
             "paper_evidence": "<section / equation / figure>", "code_evidence": "<authors' file:line / function>",
             "why_naive_fails": "...", "why_mid_fails": "...", "reference_handles": "...",
             "metrics": ["<spec metric names on which the lever shows>"]}}],
 "artificial_difficulty_check": "<why none of the forbidden shortcuts is used>"}}
```
The pipeline checks the design against the measured reference / mid / naive values; a lever that does not show in
the measurements sends the task back.
"""

# appended in a hardening round (the student solved the previous version on its first attempt)
# filled in by stages_a._s5g when the profile front matter lists `preferred:` ids (empty otherwise)
S5G_PREFERRED = """
   Preferred levers for this solver: {ids}.  Use one of them when the paper has a real difficulty of that kind
   (never invent one); otherwise use another entry."""
S5G_HARDEN_PREFERRED = """**This round must use at least one preferred lever ({ids})**, on a difficulty the paper really has; the
pipeline checks it in difficulty_design.json and in the measured separation.
"""

S5G_HARDEN = """
## Hardening round {round} of at most {max_rounds}: the previous version was too easy
The calibration student solved the previous version of this task on its first attempt.  You get:
- `/work/previous_version/` — the previous task (`task/`: statement, generator, reference, metric script,
  baselines), its `spec.json`, `difficulty_design.json` (if any), `thresholds.json` (as derived from the reference /
  mid / naive measurements), `S6A_measure.json` and the previous `report.md`.
- `/work/student_feedback.json` — the student's own final summary of its method, its elapsed minutes and, per scored
  metric, its value, the threshold and the relative margin.  (`/work/earlier_rounds.json`: earlier rounds, if any.)
{preferred}Make the task harder **scientifically**, using the profile: find where the student's method got through (large
margins = the metric does not depend on the hard part; a generic method that passed = the task does not need the
paper's principle) and change the task so that the decisive part needs what the paper really does (a regime where
the generic method breaks, residual structure that matters for the score, a disclosed hidden shift, a per-object /
per-parameter criterion on the scientifically hard object, a setting that must be estimated, ...).  Rules:
- Keep it the same paper and the same core scientific problem; keep the statement complete and fair.
- **Edit the previous version, do not rewrite it.**  Start from `/work/previous_version/task/` and change only what
  the new difficulty needs.  Every other sentence of `instruction.md`, the input / output schema (file names,
  column names, units), the definitions of the scored quantities and the data notes stay as they were unless the
  change itself requires them to change; when one must change, change it in every place it appears (statement,
  generator, reference, metric script).
- `/work/previous_version/review_issues.json` (if present) lists what earlier reviews of this task found and what
  was fixed.  Every one of those fixes must still hold in the new version: do not reintroduce an issue.
- Before you finish, check the final `instruction.md` line by line against what the generator writes (columns,
  files, units), what the reference computes and what the metric script scores; fix any mismatch.
- **Not allowed**: only tightening thresholds or moving them towards the reference (thresholds are derived by the
  pipeline from your measured reference / mid / naive values, with the usual separation rules), making the wording
  vaguer, hiding requirements, format traps, shortening the time limit, inflating data sizes without a scientific
  reason.
- Rebuild and re-measure everything (reference, mid, naive, on seeds 0 and 1) as in a normal authoring job.
- In `difficulty_design.json` add `"hardening": {{"changes": "<what you changed>",
  "why_previous_solution_fails_now": "<why the student's method (as summarised) would now fail, with the measured
  evidence from your own baselines>"}}`.
"""

S5G_VARIANT = """
## S9b variant round {round} of at most {max_rounds}: the previous version was still too easy
The calibration labelled the previous version of this task `easy`: the student passed **every decisive run** of it
(two out of two), not only a first attempt.  This is a chance to keep the task at a real difficulty instead of
discarding it.  You get the same inputs as a hardening round:
- `/work/previous_version/` — the previous task (`task/`: statement, generator, reference, metric script,
  baselines), its `spec.json`, `difficulty_design.json` (if any), `thresholds.json`, `S6A_measure.json` and the
  previous `report.md`.  If earlier rounds exist they are visible there too (each round's diff and record).
- `/work/student_feedback.json` — the student's own final summary of the method that solved it (the decisive run),
  its elapsed minutes and, per scored metric, its value, the threshold and the relative margin.
  (`/work/earlier_rounds.json`: the margins of earlier rounds, if any.)
{preferred}The student solved it twice: read the margins as a map of what its generic method already handles and change the
task so that the decisive part needs what the paper really does (a regime where the generic method breaks, residual
structure that matters for the score, a disclosed hidden shift, a per-object / per-parameter criterion on the
scientifically hard object, a setting that must be estimated, ...).  Rules:
- Keep it the same paper and the same core scientific problem; keep the statement complete and fair.
- **Edit the previous version, do not rewrite it.**  Start from `/work/previous_version/task/` and change only what
  the new difficulty needs.  Every other sentence of `instruction.md`, the input / output schema (file names,
  column names, units), the definitions of the scored quantities and the data notes stay as they were unless the
  change itself requires them to change; when one must change, change it in every place it appears (statement,
  generator, reference, metric script).
- `/work/previous_version/review_issues.json` (if present) lists what earlier reviews of this task found and what
  was fixed.  Every one of those fixes must still hold in the new version: do not reintroduce an issue.
- Before you finish, check the final `instruction.md` line by line against what the generator writes (columns,
  files, units), what the reference computes and what the metric script scores; fix any mismatch.
- **Not allowed**: only tightening thresholds or moving them towards the reference (thresholds are derived by the
  pipeline from your measured reference / mid / naive values, with the usual separation rules), making the wording
  vaguer, hiding requirements, format traps, shortening the time limit, inflating data sizes without a scientific
  reason.
- Rebuild and re-measure everything (reference, mid, naive, on seeds 0 and 1) as in a normal authoring job.
- In `difficulty_design.json` add `"hardening": {{"changes": "<what you changed>",
  "why_previous_solution_fails_now": "<why the student's method (as summarised) would now fail, with the measured
  evidence from your own baselines>"}}`.
"""
