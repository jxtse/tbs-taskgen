# Round 2 integration review

Base `2bc9be9`. Review input `580aa35`. Each red run kept the regression test, backed up the edited source inside the clone, and used `git checkout -q --` on the affected source files. The green run restored the edited files. Counts below refer to the focused tests.

| Finding | Reproduced? | Commit | Tests | Failed before / passes after | Notes |
|---|---|---|---|---|---|
| A. Staging admission and calibration locks | Yes | 7888fda | `test_staging_admission_interleaving`, `test_slot_lock_glm_does_not_block_on_opus_pool_lock` | 2 red / 2 green interleavings, route isolation green | Default staging, numbering and launch share the original lock scope. Split staging publishes the SQLite reservation and slot-owning run record while locked. The persisted staging flag permits rebuilding after an interruption. |
| B. Legacy calibration intents | Yes | 4a1cc2c | `test_unresolved_legacy_intent_stays_indexed`, `test_pool_marker_review.py`, warm-index test in `test_perf_batch1.py` | 1 red / 4 green | Bootstrap indexes unresolved calibration and review records. Prune retains them when evidence is still absent. Use the default full scan while legacy writers may be active. Enable the index after the writer rollout. A versioned readiness marker forces rebuilding pre-fix indexes. |
| C. S5G spec scope, pricing, replay and repeated provider failures | Yes | ab4efb0 | `test_spec_repair_scope_and_restart`, `test_two_transient_spec_errors_retryable`, `test_s5g_spec_repair_saves_structurally_invalid_spec` | 5 red / 6 green, plus CRLF identity and disabled retry cases red then green | Repairs require a priced real model. A valid result is stored with the input fingerprint, contract, job and trial. Re-entry checks the receipt and validator before acquiring a client. The spec role participates in the model stop check. Two injected provider errors followed by a retry sweep reactivate S5G. With repairs disabled, the same parked states remain ineligible for new paid retries. |
| D. Lint provider/configuration failure | Yes | b525363 | `test_lint_repair_admission`, `test_lint_provider_failure_retains_retry` | 2 red / 6 green | Missing price pauses S6I before transport. The completed-repair flag is written after the provider returns. |
| E. Review allowance, held reservations and internal retries | Yes | 1e954c9 | `test_review_remaining_allowance`, `test_unsent_review_cap_rollout`, `test_unverified_review_agent_fails_closed` | 8 red / 8 green, including cap configuration validation | Send rechecks the held row inside BEGIN IMMEDIATE. Admission failure commits its cancellation. The actual held estimate sets the CLI allowance and unknown-cost settlement. Capped configs disable Harbor retries. |
| F. DS4 teacher rollout | Yes | 7575675 | `test_old_teacher_reservation_after_policy_change` | 2 red / 2 green | Both automatic and manual admission check the new plan under the item lock. Reserved teachers that the plan no longer needs are settled at zero. A sibling with legacy launch evidence is adopted even when submission is disabled. |
| G. S4c diagnostics and setup provenance | Yes | 1f48f7f | S4c negative/runnable tests in `test_codeagent.py`, `test_image_lint_contract_opt_in`, `test_s4c_setup_sh_staged_and_stop_hook_dockerfile_lint` | 4 red / 7 green | Failed trial diagnostics follow base behavior. Opted-in S5G staging checks the accepted trial identity and script hash. Old aggregates without receipts are omitted. |
| H. Static FROM failures | Yes | a84ec1f | `test_static_base_error_gate` | 2 red / 4 green | Invalid FROM and final base mismatch are distinguished from registry resolution errors before any registry access. |
| I. Trace names defeat deduplication | Yes | a598715 | `test_review_dedup_pass_student_traces` | 1 red / 1 green for short and truncated digests | Identical evidence from different trial directories points to the actual retained digest. |
| J. Lone S6C continuation pays cache-write premium | Yes | 0956735 | `test_stage_request` | 1 red / 16 green | A single continuation sends the ordinary string. With multiple allowed continuations, the first continuation can prime the shared prefix. |
| K. Disabled Stop hook changes staged bytes | Yes | e201218 | `test_default_staged_task_matches_base` | 1 red / 1 green | Compares every staged file, including the Dockerfile, after running the pinned base and current input-staging and task-building functions on the same item. |

All requested finding groups reproduced. The six batch-1 missing-switch claims were excluded as requested.

## Review agent and rollout

`review.review_cfg` selects `review.agent` or falls back to `calib.teacher_agent`. It independently selects the review model, launcher, Harbor root and estimate. `calib.job_config` writes an imported agent as `import_path`. Before this fix only an agent selected by the built-in name received the budget argument.

The production teacher launcher reads the job JSON and invokes the teacher Harbor environment with that config. Its Python path contains `s9t_agent:ClaudeCodeS9Teacher`. Inspection of the installed code shows the inheritance chain through `ClaudeCodeH20V2` and `ClaudeCodeH20` to Harbor's `ClaudeCode`. The subclasses customize installation and inherit command construction. The installed `claude_code.py` declares `max_budget_usd` with `Cli("--max-budget-usd")` and uses `build_cli_flags()` in the print-mode command. Both this specific imported class and the built-in Claude Code route receive the reservation amount. An unsupported configured route raises a load-time configuration error. Unsent prepared configs also undergo an agent check. Already-started jobs follow adoption. Enabling a cap cannot retroactively constrain an earlier agent process or reverse spend already incurred. The launcher also performs its own relay preflight outside the agent process. Verification covered Harbor config and CLI construction offline. No live review or billing call was made.

Production source locations inspected read-only:

- `/mnt/ecs-tb4/tbs/harbor/teacher/h20-harbor-tbs-prod-hermes.sh` selects the teacher virtual environment and passes the job config to Harbor.
- `/mnt/ecs-tb4/tbs/harbor/pylib/s9t_agent.py:35`, `tbs_h20_agent_v2.py:31`, and `tbs_h20_agent.py:43` establish the install-only inheritance chain.
- Under `/mnt/ecs-tb4/tbs/harbor/venv-teacher/lib/python3.12/site-packages/harbor/agents/installed/`, `claude_code.py:65` declares the CLI option, `base.py:835` constructs CLI flags, and `claude_code.py:1922` and `:1955` place those flags on the Claude invocation.

## Configuration added since 2bc9be9

| Key | Default | Effect when enabled or changed |
|---|---|---|
| `run.split_locks` | false | Reserve admission before lock-free staging and use per-route calibration pool locks. |
| `run.pool_index` | false | Use and reconcile the active-owner index. Enable after all writers have upgraded. |
| `run.prioritize_live_polls` | false | Prioritize live polls when the step budget covers the queue and skip repeated checks for full routes. |
| `run.throttle_idle_status` | false | Reduce repeated full status work in idle worker loops. |
| `budget.item_review_usd_cap` | null | Bound per-item review admission across days and pass the admitted allowance to the reviewer. |
| `budget.item_review_usd_cap_stages` | [S9R] | Select the stages sharing the configured review bucket. |
| `code.stop_hook` | false | Install the bounded Stop checker for S5G image authors. |
| `code.context_hygiene` | false | Include versioned context-use guidance in image-author prompts. |
| `code.spec_repair` | false | Attempt a priced, scoped repair of an invalid authored spec. |
| `code.image_lint_contract` | false | Stage the offline Dockerfile linter, accepted setup when verified, and versioned image-author instructions. |
| `code.dockerfile_lint_repair` | false | Attempt one priced S6I lint repair when the S5G reauthoring allowance is exhausted (updated in round 8). |
| `gen.prompt_cache` | false | Use provider cache breakpoints for eligible S6C continuations and S8 repair prefixes. |
| `gates.hidden_ref_cache` | false | Reuse verified hidden reference outputs for eligible probes. |
| `gates.parallel_workers` | 1 | Run independent eligible arms/probes concurrently. Resource-sensitive work stays serialized. |
| `gates.skip_advisory_on_blocking_fail` | false | Skip advisory work after a blocking gate failure. |
| `sandbox.local_mounts` | false | Bind local shared paths for loopback sandbox jobs. |
| `calib.ds4_teacher_on_medium` | true | Setting false skips the teacher wave when the students already establish medium. |
| `calib.ds4_teacher_early_stop` | false | Run teachers sequentially below medium and stop after a decisive pass. |
| `review.dedup_pass_student_traces` | false | Deduplicate equivalent passing student evidence in review bundles. |

## Full offline suite

The final command runs from `gen/` with the requested interpreter, `PYTHONPATH=$PWD/src`, clone-local `TMPDIR`, one OpenBLAS/OMP thread, `-p no:cacheprovider`, `tests --ignore=tests/test_integration.py`, and `-m 'not docker and not live'`. A seccomp filter inherited by subprocesses blocks non-Unix sockets. Base comparisons use an archive of `2bc9be9` extracted inside the clone.

Final source commit `7888fda`. **2 failed, 2233 passed, 35 skipped in 936.26s (0:15:36)**. All round-2 regression tests passed. The complete pytest output is in `.tmp/full-suite.log`.

| Failing test in `tests/test_browser_agent_launch.py` | Final run | Comparison with `2bc9be9` |
|---|---|---|
| `test_stop_during_a_call_with_a_handoff_budget_closes_the_paper_and_cools` | STOP fired after two seconds. The child reported “stopped” but the paper record lacked `closed` at line 556. | Passed in isolation on both the final branch (2.42s) and base (3.89s). The browser implementation and test file match base. The round-1 batch-2 report also records a STOP timing failure on base, where the child had not yet written the paper file. |
| `test_login_handoff_that_turns_into_a_challenge_cools_on_timeout` | The paper still recorded `login` after the status poll in a 1.5-second handoff window. | Same assertion at line 726 in the isolated base run (4.18s). |

An earlier full run exposed a separate S6I budget-resume regression: after budget restoration the stopped-model guard skipped the now-admissible repair. The S6I change was corrected, the admission tests passed in isolation, and the complete suite above passed that test. The four named environmental checks for calibration concurrency, daily paid retries, fetch time bounds, and the shared timeout budget also passed in this final run.
