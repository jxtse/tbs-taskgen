# Round 9 performance review fixes

Review baseline `9e1a018`. Both findings were fixed by hand with a regression test that fails on the reviewed source
(`git checkout -q --` of the source file only, test kept) and passes after the fix.

| Finding | Reproduced? | Commit | Test | Failed before / passes after | Notes |
|---|---|---|---|---|---|
| P1 one authoring job can buy both repairs (trial path spelled differently by S5G and S6I) | Yes | see `git log` | `test_one_repair_per_job_across_stages_despite_trial_spelling`, `test_one_repair_per_named_job_across_stages` | S8 send recorded / no send | Purchases are deduplicated per job: by job name when both records have one, else by normalized trial path; a record without job and trial matches every record of the item (conservative). |
| P1 capped prepared review with two Harbor attempts multiplies the agent budget | Yes | see `git log` | `test_capped_review_runs_one_attempt` | `n_attempts` stayed 2 / forced to 1 | `apply_review_budget` sets `n_attempts = 1` and `n_concurrent_trials = 1` whenever the review cap binds; uncapped configs are untouched. |

No config keys added or changed.

## Round 10

| Finding | Reproduced? | Test | Failed before / passes after | Notes |
|---|---|---|---|---|
| P1 capped prepared review with a dataset (or several tasks) resolves to several Harbor trials | Yes | `test_capped_review_rejects_multi_task_configs` | did not raise / raises config error | `check_review_agent` (called by both automatic and manual launch before reservation/send) rejects nonempty `datasets` or a task count other than one when the review cap binds; the item pauses on the config error, uncapped configs are unchanged. |
