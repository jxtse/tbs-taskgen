# Round 7 performance review fixes

| Finding | Change | Offline regression |
| --- | --- | --- |
| P1 · Repair auth failures open the reauthor model’s breaker | Both optional repairs book their success or failure on the original model for budget purposes and leave its breaker untouched, including on model mismatch. Admission still respects an already-open breaker. | `test_repair_auth_preserves_reauthor_breaker` sends once on the S5G model. Before the fix the next step paused at `budget:breaker_open`. Afterward it reaches `S5G:agent_running`. |
| P1 · A flat estimate understates the cost of a large request | Both repairs price the actual system and user text at one input token per UTF-8 byte, allow 64 tokens for message framing, account for cache pricing on cached blocks, and reserve the full requested output limit. Lint admission still checks the eligible S5G allowance inside the same ledger transaction. | `test_repair_charge_preserves_fallback` uses a 300,000-byte lint diagnostic, a 4,000-token output limit, and a $2 reauthor allowance. Before the fix a $1.50 hold admitted a $1.60 reply. With a $3.50 cap the repair now skips without a ledger row. At $3.65 it sends once, settles $1.60, and launches S5G. |
| P2 · Missing local credentials incur a charge | Before either paid repair reserves, the teacher client runs the same required-key lookup it uses for the HTTP header. Gateway configurations without a required key remain eligible. | Both cases of `test_missing_repair_credential_skips_reservation` previously created a call row. With the fix, both return through `RepairUnavailable` with empty calls and breaker tables. |

Each regression ran with the fixed source backed up, the source restored with `git checkout -q --`, and the new test retained. All five cases failed before restoration and passed afterward. The two repair switches retain their false defaults at declaration and lookup. This round adds no config keys or ledger migrations.

## Limit of the charge guarantee

The reservation covers usage within the calculated request bound. Settlement retains reported usage. If a provider reports more tokens than the bound, these two requirements cannot guarantee the next admission under a hard shared cap. A separate offline replay with the short lint prompt reserved $0.10845875. The injected 300,000-input/4,000-output report settled at $1.60, leaving $1.90 under a $3.50 cap. The $2 fallback reached `budget:daily_total` even with one worker. Other workers can also consume shared headroom between steps.

## Offline suite

The first run had 2,281 passes, 35 skips and one failure in `test_lint_repair_admission[item_budget]`. Its paid-transport fixture still had the fake model’s zero token prices, so the new calculation correctly admitted a zero-dollar repair. The fixture now assigns paid input and output prices and retains its $1.25 cap and no-send assertions. The corrected case passed individually. This test file was added after base `2bc9be9`.

**Final full suite: 2,281 passed, 35 skipped, 1 failed in 834.08 seconds.** Ran `tests --ignore=tests/test_integration.py -m 'not docker and not live'` with the requested interpreter, clone-local temporary directory, single-threaded BLAS and OMP, and seccomp blocking non-Unix sockets in pytest and its children. All five new regression cases passed.

The sole final failure was `test_login_handoff_that_turns_into_a_challenge_cools_on_timeout` at `gen/tests/test_browser_agent_launch.py:726`. The browser reported `login` at the timeout while the assertion expected `challenge`. The same assertion failed on a fresh offline run against the clone-local archive of base `2bc9be9` and passed in another base run. The test and browser implementation match base.
