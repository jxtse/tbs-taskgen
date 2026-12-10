# Round 6 performance review fixes

| Finding | Change | Offline regression evidence |
| --- | --- | --- |
| P1 · Repair spends the S5G fallback allowance | For an eligible reauthor, the ledger tentatively admits the real lint request and checks S5G admission with the repair estimate included. Both checks run under one SQLite write transaction. A refusal removes the tentative row before commit. | `test_lint_repair_preserves_reauthor_admission` observed an S8 send in all three cases before the fix. With $2 of item or shared daily allowance, the $1.50 repair now makes zero sends and S5G launches with $2. When the S5G daily stage cap is $1.99, S5G applies its own pause. |
| P1 · Unavailable repairs strand items | Both paid helpers return to their caller’s existing failure path on a stopped model, budget refusal, or model error. The existing job/trial send journal still governs retries. | `test_lint_repair_admission` returns directly to active S5G with $1.25 left, a stopped model, an open breaker, a call-count refusal, or a missing price. `test_stopped_spec_model_ingests_finished_job` finishes an invalid spec as `spec_invalid`. Six cases failed before the fix. |
| P1 · A malformed teacher blocks a healthy paused sibling | Budget-paused S9 items use the per-teacher polling loop when submission is frozen and the DS4 teacher policy has changed. | `test_frozen_watcher_isolates_bad_teacher[True]` left the healthy call unsettled after two watcher ticks before the fix. The same two ticks now report the malformed job, preserve its hold and the budget pause, and settle the sibling at $1.25. |
| P2 · A missing launcher books review preflight | An `OSError` returned by `execvp` clears that call’s marker before the wrapper propagates the error. A launcher that takes control retains its booking. | `test_missing_review_executable_releases_preflight` invokes a missing executable and confirms cancellation. Settlement changed from $0.01 to $0. |

Each finding was reproduced with the fixed source backed up and the source files restored from the preceding commit using `git checkout -q --`. The new tests stayed in place for both runs. Restoring the fixed source made each regression pass.

This round adds no configuration keys. Both paid helpers remain opt-in. The fallback estimate uses the recorded S5G stage spend, the current round and the item allowance. If the last job’s charge has yet to reach S5G’s spend file, the estimate can conservatively skip a repair. Admission protects the fallback from the repair’s own estimated charge. Other workers can still consume shared budget before the next S5G step.

## Full offline suite

**2,276 passed, 35 skipped, 1 failed in 879.71 seconds.** Ran `tests --ignore=tests/test_integration.py -m 'not docker and not live'` with the requested interpreter, clone-local temporary directory, single-threaded BLAS and OMP, and a seccomp filter blocking non-Unix sockets in pytest and its children.

The only failure was `test_login_handoff_that_turns_into_a_challenge_cools_on_timeout` at `gen/tests/test_browser_agent_launch.py:726`. The browser remained at `login` when the handoff timeout assertion expected `challenge`. The same assertion failed in a fresh offline run against the clone-local archive of base `2bc9be9` and passed in another base run. The test and browser implementation match base. All four finding regressions passed in the full run.
