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
