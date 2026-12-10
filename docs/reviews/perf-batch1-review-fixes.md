| Finding | Reproduced? | Commit | Regression tests | Failed before / passes after | Notes |
|---|---|---|---|---|---|
| P0 Host chmod follows sandbox links | Yes | `8ea3b15` | `test_cache_rejects_link`, `test_cache_tree_fully_inspected`, `test_done_marker_open_is_nofollow` | Yes / yes | Walks the whole cache before reading the completion record. Rejects links, special files, inaccessible directories and multiply linked files. Opens the record with `O_NOFOLLOW` and uses no-follow chmod. The external target retains mode 0600. |
| P1 Lost pool marker and swallowed publication errors | Yes | `08491ac` | `test_prune_preserves_publication`, `test_marker_failure_forces_scan` | Yes / yes | A child process publishes after the scanner stats the old marker. Prune takes the publication lock and checks freshness and canonical records again. A marker I/O failure creates `.pool-active/.invalid`, which keeps readers on full scans. If invalidation also fails, publication fails before replacing the job record. |
| P1 Temporary repair failure drops finished S5G work or charges S5 | Yes | `49b2e97` | `test_repair_preserves_contract`, `test_s5g_spec_repair_saves_structurally_invalid_spec` | Yes / yes | Budget and provider exceptions reach the existing stage handlers. The scripted successful repair expects the S5G ledger stage. |
| P1 Schema repair can replace valid scientific fields | Yes | `49b2e97` | `test_repair_preserves_contract` | Yes / yes | Maps supported validator messages to depgraph nodes, edges or drop lists and compares the remaining JSON before normalization. Rejects an otherwise valid response that changes a metric. Unmapped validation errors take the original invalid-spec path without a repair call. |
| P1 New spend, hooks and skipped advisory evidence with unchanged config | Yes | `49b2e97`, `525c0c0` | `test_author_defaults`, `test_staged_author_opt_ins`, `test_robust_probe_parallel_and_skip_advisory` | Yes / yes | Repair, the image-author Stop hook and advisory skipping require explicit opt-ins, including at missing-key lookups. Legacy authoring never installs the hook. |
| P1 Cached probes can change S7 grading | Yes | `5e0e89f` | `test_cache_admission`, `test_cache_needs_verifier_match`, `test_verifier_compares_reference_bytes`, `test_unmounted_cache_ignored` | Yes / yes | Cache reuse requires a passing packaged-verifier run with matching reference output trees for every hidden set. Identity controls execute the reference. Resource tasks bypass precomputation. A cache-shaped path in an image cannot activate the wrappers. |
| P1 Bounded poll passes starve a free pool | Yes | `8130e56` | `test_bounded_free_pool` | Yes / yes | Keeps base scheduling by default. Even with priority enabled, a pass whose step budget cannot cover the queue keeps its rotation. |
| P1 Released spec edits leave stale diversity clusters | Yes | `dea98b2` | `test_released_spec_refresh` | Yes / yes | Signs released IDs and the candidate, spec and provenance files, along with the manifest. The reproducer edits only the released spec. |
| P1 Prompt cache changes first calls and S8 ordering | Yes | `8c29315` | `test_stage_request`, `test_s8_continuations_reuse_prefix` | Yes / yes | Captures Messages API request bodies at a fake transport through S6A, S6M, S6C and S8. First calls keep the base user text and request shape. Enabled S6C continuations cache the original request prefix. Enabled later S8 rounds place stable context ahead of changing feedback. |
| P2 S5G prompt provenance | Yes | `525c0c0` | `test_default_contract`, `test_staged_author_opt_ins` | Yes / yes | Default image text retains SHA-256 `ec3b112c4d666014693183188b34afade60b2a4f702a9c528a3156544cd16865` and version `cg-v10-lessons-v1`. Opt-in guidance appends a section and records `cg-v10.1-lessons-context` in the job and staged checker. Both versions satisfy the same numeric spec gates. The full legacy text retains SHA-256 `54d3363b6838609fe823aa143d512f7b4be4f598fedaa0c58d0b2aab91594b91` and version `cg-v6.1-lessons-v1`. |
| P2 Stop checker receives the wrong directory | Yes | `525c0c0` | `test_stop_lint_blocks` | Yes / yes | Runs the hook and real checker as subprocesses. Passing the output root makes a verifier subprocess-lint violation return a block decision with lesson S3. |
| P2 Shared-mount container can survive an uncertain exit | Yes | `87fcdd3` | `test_uncertain_exit_cleanup` | Yes / yes | A fake SSH runner confirms forced removal on 124, 137, 255 and −9 while preserving the original return code. The −9 case already passed on the reviewed branch. |
| P2 Parallel arms interfere with gated timing and the speed reference | Yes | `5e0e89f` | `test_timed_gate_serial`, `test_speed_bench_serial` | Yes / yes | Gated/resource verifier and measurement arms run serially. The S6A machine-speed benchmark completes before the independent solution arms enter the pool. |
| P2 Warm-index status crashes on invalid state | Yes | `2fb5eaa` | `test_status_skips_corrupt_marker` | Yes / yes | Filters the already validated `Store.items()` snapshot, avoiding a second load and preserving its handling of missing and malformed records. |
| Additional compatibility issue, abbreviated idle loop status | Yes | `fe40b2d` | `test_idle_loop_keeps_status` | Yes / yes | The second idle loop pass now emits the base summary unless the operator enables throttling. |
| Additional compatibility issue, serial identity-control order | Yes | `c7346a3` | `test_serial_probe_control_order` | Yes / yes | Runs the first necessary control immediately after its failed trial, as on the base. Opted-in parallel scopes still use the worker pool. |

**Full offline suite** — `6 failed, 2174 passed, 36 skipped in 2589.21s (0:43:09)`

The checkout proof retained the new tests and restored the reviewed source with `git checkout -q --`. It produced 39 failures, two passes and one inapplicable combination. Restoring the fixes produced 41 passes and the same skip. The subsequent serial-control-order regression also failed before its fix and passed afterward. The final focused run, including the original PR tests and legacy contract, completed with **53 passed, 1 skipped**.

An earlier invocation using the requested pytest markers reached the network in the unmarked blocklist pipeline test and read mounted production statements in a separate fixture. I stopped that run. For the reported full run, pytest and its child processes inherited a kernel filter blocking internet sockets and a filesystem restriction confining writes to the checkout and excluding external production data. Child `python3` commands used the specified virtualenv.

Five of the six full-suite failures also failed in isolated runs on base `2bc9be9`. The sixth hit a recorded fixture timeout. The two known failures named in the review passed in this run.

| Full-suite failure | Diagnosis |
|---|---|
| `test_type_reaches_the_script_with_any_text` | The fake browser agent's usage record reports a timeout at 50.0 seconds and the paper ends in the failed state. The same test passed on the base in isolation. The tested browser implementation and fixture are byte-identical to base. |
| `test_handoff_flows_challenge_to_user_and_back` | The fake agent timed out before recording the remaining handoff actions. The same missing-finish assertion failed on base. |
| `test_handoff_is_once_per_publisher` | At the 50.1-second timeout, the two-paper fixture had not recorded both expected final states. The same assertion failed on base. |
| `test_stop_during_a_call_with_a_handoff_budget_closes_the_paper_and_cools` | The test posts STOP after two seconds. The child reported that it stopped, but its paper record was still absent. Base also failed reading `batch/papers/1.json`. |
| `test_login_handoff_that_turns_into_a_challenge_cools_on_timeout` | The 1.5-second handoff window expired before the fixture recorded the transition to a challenge. Base also retained the login state. |
| `test_four_processes_thirty_calibrations` | Python's spawn-context barrier tried to create its shared-memory file in `/dev/shm`. The clone-only write restriction denied it before workers launched. Base failed at the same allocation. The deterministic cross-process marker publication test passed. |

**Configuration keys added since `2bc9be9`**

| Key | Default | Effect when enabled |
|---|---|---|
| `code.context_hygiene` | `False` | Appends context and token guidance to image authoring and selects the matching prompt version. |
| `code.spec_repair` | `False` | Allows a low-effort S5G call to repair supported validation errors after a finished job. |
| `code.stop_hook` | `False` | Installs the bounded Stop checker in image-authoring jobs. |
| `gates.hidden_ref_cache` | `False` | Precomputes and validates reusable hidden outputs for eligible PROG probe trials in one S7 attempt. |
| `gates.parallel_workers` | `1` | Values above one allow this many independent, timing-insensitive arms to run concurrently within an item. |
| `gates.skip_advisory_on_blocking_fail` | `False` | Omits advisory robustness trials after blocking evidence fails. |
| `gen.prompt_cache` | `False` | Enables user prompt cache breakpoints on S6C continuations and subsequent ordinary or review-driven S8 repair rounds. |
| `run.prioritize_live_polls` | `False` | Prioritizes live polls on passes with sufficient step budget and short-circuits repeated queued launches on a full route. |
| `run.throttle_idle_status` | `False` | Allows loop workers to abbreviate idle summaries between five-minute full reports. Progress still triggers a full report. |
| `sandbox.local_mounts` | `False` | Uses direct host bind mounts on an SSH sandbox that shares the worker filesystem. |
