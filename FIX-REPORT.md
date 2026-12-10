# Authoring and verification fixes

All nine findings reproduced on `c6107c5` (the checkout’s `src/main`). The final regression selection includes parameterized cases for file type and package layout. Running the same tests against the base and the finished branch gave `12 failed in 1.48s` and `12 passed in 0.96s`, respectively.

| Finding | Reproduced? | Fix commit | Regression test in `gen/tests` | Before → after |
|---|---|---|---|---|
| P0-1 · S8 patch archive | Yes | `dbd28d9` | `test_rejected_patch_archived_as_data` | A rejected absolute path overwrote the sentinel → the sentinel survives and the full response mapping is in `rejected.json`. |
| P0-2 · S7 thresholds | Yes | `85e9987` | `test_reference_thresholds_on_second_seed` | A second-seed raw threshold of 2 passed against an S6B bound of 1 → `runtime_thresholds` blocks the attempt, even with an effective bound of 1. |
| P0-3 · Generated trees and public manifest | Yes | `937c76b` | `test_generated_tree_rejects_nonregular`, `test_final_public_tree_matches_manifest` | Hashing silently skipped a directory link and a FIFO, and both package layouts accepted an extra public file → both file types are rejected before hashing and both validators report the unapproved file. |
| P0-4 · S5G pre-model retries | Yes | `69e0f8a` | `test_s5g_alternating_no_model_limit` | Six alternating failures returned another retry → the sixth distinct no-model job parks the item. The limit uses the persisted job list and defaults to 6 under `code.no_model_retry_limit`. |
| P1 · S8 environment repair | Yes | `beb8aff` | `test_environment_repair_invalidates_receipt` | A requirements edit returned to S7 with the old image → S8 invalidates the receipt and image state and routes to S6I for rebuild and remeasurement. |
| P1 · S7 and PKG verifier files | Yes | `60b16a8` | `test_package_includes_authored_helpers` | PKG omitted files present in the staged S7 verifier → the packaged grader, fixture, sibling module and nested helper match their S7 bytes. |
| P1 · Official verifier data | Yes | `3c1376f` | `test_computed_public_dataset_path_in_verifier` | A computed dataset path omitted the verifier archive → conversion ships `app_data.tar` and emits its Dockerfile extraction step. |
| P1 · Verifier lint | Yes | `8ff0ada` | `test_joined_output_and_literal_session` | A recursive walk over a joined output path and an explicit false session flag produced no findings → lint reports S1 and S3. |
| P1 · Packaged verifier identity | Yes | `f41b614` | `test_packaged_verifier_requires_uid_change` | An unprivileged verifier could proceed without locking tests or dropping the child UID → sandbox preparation raises before launch. Trusted local measurement has an explicit exception. |

**TODO — hidden-shift byte ratio.** Revisit the denominator used for copied scoring-case bytes when large, explicitly shared inputs are present. The ratio is deferred.

## Full-suite verification

An initial suite invocation reached an unmarked full-text retrieval path and recorded an external redirect. That invocation was stopped. For the final run, a process-level filter denied IPv4 and IPv6 socket creation to pytest and its children. The final run used a temporary directory inside the checkout. A preceding offline run reported one missing child-process output (B.csv) in `test_resource_only_rejections_skip_control`. That test passed on an immediate isolated rerun.

```sh
cd gen && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src timeout 1750 /mnt/ecs-tb4/tbs/code/tbs-taskgen/gen/.venv/bin/pytest -q -p no:cacheprovider -m "not docker and not live" tests
```

`2031 passed, 61 skipped in 325.91s (0:05:25)`

## Round 2

All six P1 and four P2 findings reproduced on `686e8e2`. The first ten regressions ran together before the production edits. A second P1-2 regression exercised PKG routing against the same starting source. The failing pytest output is in [.tmp/r2/red.log](.tmp/r2/red.log) and [.tmp/r2/12-stage.red](.tmp/r2/12-stage.red). The combined targeted rerun reported [11 passed in 1.73s](.tmp/r2/green.log).

| Finding | Reproduced? | Fix commit | Regression test in `gen/tests` | Before → after |
|---|---|---|---|---|
| P1-1 · Nested public filenames | Yes | `ba901ed` | `test_nested_public_manifest_order` | The inventory placed `a/x.csv` before `a.csv` → S7 and PKG agree on relative POSIX string order. |
| P1-2 · Public input identity | Yes | `7d44796` | `test_public_manifest_binds_bytes`, `test_pkg_regates_changed_approved_input` | A same-name replacement passed validation and PKG advanced to S9 → PKG checks the passing environment hash and returns to S7 on drift. Assembly and validation check per-file SHA-256 digests. |
| P1-3 · Passing report currency | Yes | `e6524e5` | `test_pre_threshold_gate_report_is_stale` | A v2 pass was current → v3 makes that pass eligible for the existing regate migration. Updated the existing policy-version test’s explicit v2 expectation to v3 and retained its v1 rejection assertion. |
| P1-4 · Stale verifier after remeasurement | Yes | `c478dbd` | `test_remeasured_threshold_requests_verifier` | A changed bound left regeneration unset → unlocked S6B persists the regeneration request before replacing the old threshold signature. |
| P1-5 · Baseline threshold identity | Yes | `1696031` | `test_baseline_thresholds_on_second_seed` | A different mid-arm threshold on seed two escaped the gate → S7 checks every arm, requires complete reference coverage and allows other arms to stop early. |
| P1-6 · Official verifier fixtures | Yes | `a0c9226` | `test_official_fixture_bytes` | Official conversion inserted a comment into a label file → the verifier image, review image and staged host tests restore the archived fixture bytes. |
| P2-1 · Explicit resume after relay outage | Yes | `571b38f` | `test_resume_no_model_allowance` | Explicit resume left the item parked → resume records the current job count as the start of a fresh allowance. The historical list and automatic cap are preserved. |
| P2-2 · Nested verifier lint | Yes | `d966ad2` | `test_nested_authored_verifier_lint` | A nested helper produced no S3 finding → lint scans the authored Python inventory and identifies `criteria/helper.py`. |
| P2-3 · Long archive member names | Yes | `e6bfcc1` | `test_long_public_archive_member` | A 101-byte basename raised `ValueError: name is too long` → normalized PAX archives preserve the name and exact contents. |
| P2-4 · Interrupted accepted patch | Yes | `9419ac8` | `test_resume_accepted_environment_patch` | Restart at the round limit dropped the item before applying the accepted edit → S8 replays the archived writes, invalidates the receipt and reaches S6I after one model call. |

An earlier full run exposed a standalone self-check import error. The P2-2 commit includes the correction. Two concurrency deadline cases also failed in that run and passed on isolated rerun. The final full run used the requested pytest selection, repository-local TMPDIR and an inherited network filter.

Final full suite · [pytest output](.tmp/r2/final-head.log)

`2042 passed, 61 skipped in 299.49s (0:04:59)`
