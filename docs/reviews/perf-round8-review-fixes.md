# Round 8 review fixes

| Finding | Fix | Offline regression evidence |
| --- | --- | --- |
| P1 · Lint repair could displace an eligible S5G reauthor | S6I takes the ordinary image-failure path while `_can_reauthor` is true. The default-off `code.dockerfile_lint_repair` switch can rescue a lint failure after the item's reauthoring jobs are exhausted. | With a $3.50 daily cap and a $1.45 sibling hold, the enabled case paused before the fix. Both switch settings now launch the $2 S5G job without sending a repair. An exhausted item can install a valid repair after one call. A rejected repair with reported usage settles at $0.1004 within its reservation. |
| P2 · An S5G admission stop marked the teacher as stopped | S5G records its own stage budget stop. The optional spec call retains its local stopped-model check. | With the S5G budget exhausted, enabling spec repair previously recorded `{'teacher'}`. Both switch settings now record `{'S5G'}`. |
| P1 · Legacy null agents blocked remote reconciliation | Partial identity checks accept a null agents field as missing. Supplied list entries still undergo object validation. | For S9 and S9R, a matching job name with null agents and no trials previously failed identity validation. The CLI now records the dead run and settles its ledger hold. Both cases also passed on base `2bc9be9`. |

S5G already handles retryable missing deliverables before spec validation in `gen/src/tbsgen/stages_a.py` (`s5g`). The new infrastructure-retry test passed on the reviewed code and after the fix. Both switch settings launched a second S5G job without a spec call.

For each finding, the fixed source was backed up inside the clone, the reviewed source was restored with `git checkout -q --`, and the regression was run with the new test in place. Restoring the fixed source made the failing cases pass.

## Offline suite

**Full suite — 2,287 passed, 35 skipped, 2 failed in 904.66 seconds.** Ran `tests --ignore=tests/test_integration.py -m 'not docker and not live'` with the requested interpreter, clone-local temporary files, single-threaded BLAS and OMP, and a seccomp filter blocking non-Unix sockets.

| Failure in `tests/test_browser_agent_launch.py` | Comparison with base `2bc9be9` |
| --- | --- |
| `test_stop_during_a_call_with_a_handoff_budget_closes_the_paper_and_cools` | Failed on both revisions. The branch run saw a paper record without the expected closed flag. The base run reached the read before the paper record existed. |
| `test_login_handoff_that_turns_into_a_challenge_cools_on_timeout` | Both revisions recorded login when the test expected challenge. |
