# Round 5 performance review fixes

All five findings reproduced offline on `7db7980`. A detached checkout inside this clone kept the new tests while the fixed sources were backed up and reset with `git checkout -q --`. On the reviewed sources, 17 cases failed and six controls passed. After restoring the fixed sources, all 23 cases and the pinned base task-writer fixture passed.

| Finding | Reproduced? | Commit | Tests | Failed-before/passes-after | Notes |
|---|---|---|---|---|---|
| P1 lost response releases a repair hold | Yes | `dc7a305` | `test_lost_response_keeps_estimate_and_falls_back`, `test_lint_repair_restart_at_reservation`, `test_lint_repair_crash_at_response`, `test_s5g_spec_repair_saves_structurally_invalid_spec` | 7 failed and 5 passed before, all 12 passed after | A committed send consumes the job’s repair. A network error without usage settles at the estimate. Restart closes an interrupted send at its estimate. S5G takes the original `spec_invalid` path. S6I uses the original image retry and authoring limits. A crash before admission leaves the repair available. |
| P1 changed inputs allow another purchase | Yes | `30febd2` | `test_changed_manifest_cannot_buy_second_repair`, `test_lint_replay_preserves_newer_edit` | 5 failed before, all 5 passed after | Job and trial identify the allowance. Input hashes identify the replayable response. A changed manifest after a charged failure produces no second request. The S5G test above also exercises S6I after a successful spec repair on the same job. |
| P1 malformed teacher blocks frozen polling | Yes | `61d2b79` | `test_frozen_watcher_isolates_bad_teacher` | 1 failed before, 1 passed after | A finished teacher with `agents: [null]` retains its hold and emits an ingest error. The same tick settles its healthy sibling at $1.25 and adopts the later item’s teacher. |
| P1 review preflight charged on cancellation or released after launch | Yes | `fff770f` | `test_review_books_only_invoked_launcher` | 3 failed and 1 passed before, all 4 passed after | Automatic and manual capped launches use the same pre-exec ledger write. Both pre-launch cancellation kinds book $0. A successful ping followed by a build failure books $0.01 after remote reconciliation. A normal $0.55 agent run books $0.56. Repeated settlement and the next reservation preserve each total. |
| P2 charged repair schedules a paid retry | Yes | `b26092b` | `test_charged_failure_has_no_paid_retry` | 1 failed before, 1 passed after | The sweep has no repair retry class. A billed stream error falls through to ordinary image failure handling and has no paid retry policy. |

## Configuration and compatibility

No configuration keys or defaults changed in this round. Both paid repair switches and DS4 teacher early stopping remain off by default. The medium-teacher policy retains its base behavior by default. Review preflight applies only when the item review cap is enabled. Comparing the loaders at the same path found zero changed or removed base leaf values and the same 20 additions from earlier rounds. The task-writer compatibility test uses the checked-in `base_2bc9be9_codeagent.py.txt` fixture.

For items already paused by the previous repair logic, reactivation runs the new job-and-trial check against their existing journals and ledger rows. Restart workers running review launch and settlement together so new capped launches record preflight at the exec boundary.

The tests use offline provider and launcher substitutes. They verify ledger and item transitions. Actual provider billing and seven-worker production throughput were outside the run.

## Full offline suite

**2,269 passed, 35 skipped, 1 failed in 846.50 seconds.** Ran the requested interpreter and marker against `tests --ignore=tests/test_integration.py` on `fff770f`, with clone-local temporary files, single-threaded BLAS and OMP, and a seccomp filter blocking non-Unix sockets in pytest and its children.

The sole failure was `test_login_handoff_that_turns_into_a_challenge_cools_on_timeout` at `gen/tests/test_browser_agent_launch.py:726`. The 1.5-second handoff window left the observed state at `login` when the assertion expected `challenge`. The same assertion failed on a repeat run of a clone-local archive of `2bc9be9` and passed on other base runs. Both the test file and the browser-agent implementation match base. The STOP timing test passed.
