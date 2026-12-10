# Batch-2 review fixes

The before runs used the new regression tests with the affected source files restored from the pre-fix commit using `git checkout -q --`. Each after run used the backed-up fix. All model and launcher tests ran offline.

| Finding | Reproduced? | Commit | Test(s) | Failed before / passes after | Notes |
|---|---|---|---|---|---|
| P1. S5G could accept a rejected second deliverable | Yes | `5e93321` | `test_rejected_second_deliverable_cannot_repair_previous_task` | Active at S6I before / rejected at S5G after | A previous Dockerfile and spec are installed. Only the S6I caller may initiate repair. |
| P1. Defaults changed paid repair, prompts, Stop lint and staged inputs | Yes | `24b1ae7`, `024b363` | `test_image_lint_contract_opt_in`, `test_lint_repair_admission`, `test_s4c_setup_sh_staged_and_stop_hook_dockerfile_lint` | Four contract cases failed before / all pass after | Paid repair and authoring assistance have independent opt-ins. Only image-authoring S5G jobs receive the optional setup script, linter, hook addition and prompt section. |
| P1. Budget refusal consumed an attempt or dropped the item, and unpriced calls could run | Yes | `024b363` | `test_lint_repair_admission` | Daily cap, item cap, missing price and missing Dockerfile failed before / all pass after | The repair client requires pricing. Its reservation callback records the attempt before transport. A refusal leaves the item retryable. The daily-cap case retries successfully after the allowance returns. |
| P1 and bot P2. Review dropped distinct evidence and pointed at the wrong trial | Yes | `34f901e` | `test_review_dedup_pass_student_traces` | Distinct body omitted before / distinct body retained and matching copy points at the prefixed file after | Passing student digests are keyed by SHA-256 of their rendered contents. Each trial keeps its own verifier outputs and summary. |
| P1. Cancelled reservation masked item review exhaustion | Yes | `0d810e7` | `test_pipeline_drops_item_on_item_review_usd_cap` | Paused before / dropped after | A real SQLite reservation is cancelled and the allowance is spent before re-admission. Unstarted-job cleanup executes, then the item drops with `item_review_usd_cap`. |
| P1. Review admission rejected oversized estimates and omitted the job budget | Yes | `c7385d4` | `test_review_remaining_allowance`, `test_budget_item_review_usd_cap_and_index` | Missing runtime budget at $7 spent, untouched item refused at $20 estimate before / both admitted within allowance after | The write transaction clamps the reservation before checking other USD limits. Both automatic and manual submission pass the remaining allowance to the built-in Claude Code agent. Custom agents with no known budget interface use admission accounting. A serial item review can exceed the cap by the final run's overshoot. |
| P2. The changed image prompt shared its predecessor's version | Yes | `24b1ae7` | `test_image_lint_contract_opt_in` | Opt-in version and default digest checks failed before / pass after | The default image prompt retains `cg-v10-lessons-v1`. The opt-in section follows the complete original prompt and uses `cg-v10.1-image-lint` in the job record and spec checker. Both satisfy the same numeric gates in `spec.py`. Full legacy, default image and opt-in image prompt hashes are pinned. |
| P2. A crash could leave a partial repair marked successful | Yes | `b921980` | `test_lint_repair_replays_partial_install` | Success recorded before the interrupted spec write / installation replays and succeeds after restart | The validated candidate is recorded atomically under the item lock. Each file is replaced atomically. S6I replays any pending candidate before building, then records success. One model call across both invocations. |
| P2. An accepted S4c trial could retain an obsolete setup script | Yes | `cd84ec8` | `test_s4c_runnable_then_s5g` | Previous script survived acceptance before / removed after | S4c installs or clears the optional script when it accepts the runnable trial. |
| P2. Enabling early stop serialized medium teachers | Yes | `f575dca` | `test_early_stop_medium_preserves_wave` | One teacher requested before / two requested after | With both teacher controls enabled, medium candidates launch the usual parallel wave. Below-medium candidates retain sequential early stop. |

**Full offline suite** (`tests --ignore=tests/test_integration.py`, marker `not docker and not live`): **5 failed, 2156 passed, 34 skipped in 2380.86s (0:39:40)**.

## Batch-2 configuration

| Key | Default | Effect |
|---|---|---|
| `code.dockerfile_lint_repair` | `False` | Enable one priced S8 repair call for an accepted task that fails Dockerfile lint at S6I. |
| `code.image_lint_contract` | `False` | Give image-authoring S5G jobs the setup script when available, an offline lint tool, the corresponding Stop check and versioned instructions. |
| `review.dedup_pass_student_traces` | `False` | Replace repeated, identical passing student digests in a review bundle with relative pointers to the first retained digest. |
| `budget.item_review_usd_cap` | `None` | Set a per-item USD admission allowance for review across days. Settled real spend and open reservations count. |
| `budget.item_review_usd_cap_stages` | `["S9R"]` | Select the stages sharing the allowance when the cap is set. |
| `calib.ds4_teacher_on_medium` | `True` | Keep the pre-existing teacher wave on medium candidates. Setting this to `False` opts into skipping that wave. |
| `calib.ds4_teacher_early_stop` | `False` | Launch one teacher at a time below medium and stop on the first decisive pass. |

A separate byte comparison with `f71fe4a` matched all 34 instruction and staged-input files across default image S5G, legacy S5G and S4c jobs, including the generated S5G Stop scripts. The comparison included an available S4c setup script. Batch-1 defaults were preserved.

## Full-suite failure details

| Test | Full-suite observation | Independent check |
|---|---|---|
| `test_browser_agent_explore.py::test_handoff_flows_challenge_to_user_and_back` | The fake browser executed the second open but missed the final finish action within the fixture's 30-second agent budget. | Same missing action on `2bc9be9`. |
| `test_browser_agent_launch.py::test_stop_during_a_call_with_a_handoff_budget_closes_the_paper_and_cools` | The fixture sent STOP after two seconds. The stopped child had not produced the paper state file. | Same missing file on `2bc9be9`. |
| `test_browser_agent_launch.py::test_login_handoff_that_turns_into_a_challenge_cools_on_timeout` | The second subprocess did not transition the handoff from login to challenge within the fixture's 1.5-second window. | Same assertion on `2bc9be9`. |
| `test_review_s9r.py::test_packaged_repro_and_oracle_in_harbor_upload_order` | The oracle subprocess exceeded the test's 10-second wait. | Passed in isolation on both this branch and `2bc9be9`. |
| `test_timeout_budget.py::test_budget_is_shared_across_hidden_sets` | The first one-second sleeper was killed inside a 1.6-second total execution budget. | Same first-run return code of −9 on this branch and `2bc9be9` in isolation. |

The two base failures identified in the request both passed in this run.
