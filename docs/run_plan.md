# Run plan

The queue of experiment runs on `bcuda`, in order. Each run starts only on the user's request (or chained to the previous one when the user asks so); the cards in `docs/work_plan.md` (Part III) hold the full log of each run. Estimates are rough ($\pm25\%$), from the timings in the run logs.

Updated: 2026-11-28 12:50.

| # | Card | Run | Methods | Status | Command | Estimate | Log (`~/uncawe-devel/output/runs/`) |
|---|---|---|---|---|---|---|---|
| 0 | WP-34 | E4.4b | BayCAP-Hf, BayCAP-KDEy ($\tau$ selected inside the fit) | running since 09:34 (89/360 at 12:25, no error) | `make run-target-size-e44b ARGS="--methods BayesCAP-Hf-real-tcal BayCAP-KDEy-h-inst-cb-tcal-keep"` | ends about 18:00–19:00 | `target-size-e44b_20261128-093420.out` |
| 1 | WP-34 | E5.5 | AC | done 12:24–12:26, exit 0, 150 tasks | `make run-binform-e55 ARGS="--methods AC-LSB"` | minutes | `binform-e55_20261128-122455.out` |
| 2 | WP-34 | E4.4a | AC | done 12:28–12:33, exit 0, 75 tasks | `make run-target-size-e44a ARGS="--methods AC-LSB"` | minutes | `target-size-e44a_20261128-122853.out` |
| 3 | WP-34 | E4.4b | AC | chained: starts when run 0 ends (its tmux session is taken until then), from a clean worktree at `devel` | `make run-target-size-e44b ARGS="--methods AC-LSB"` | minutes | — |
| 4 | WP-36 | E5.5 | SQS-H-KDEy, SQS-Hbs-KDEy, PQ-KDEy | chained: starts when run 3 ends (exit 0), from a clean worktree at `devel` | `make run-binform-e55 ARGS="--methods SQS-H-KDEy SQS-Hbs-KDEy PQ-KDEy"` | about 1–2 h | — |
| 5 | WP-36 | E4.4a | SQS-H-KDEy, SQS-Hbs-KDEy, PQ-KDEy | chained: starts when run 4 ends (exit 0), from a clean worktree at `devel` | `make run-target-size-e44a ARGS="--methods SQS-H-KDEy SQS-Hbs-KDEy PQ-KDEy"` | about 2–5 h | — |
| 6 | WP-36 | E4.4b | SQS-H-KDEy, SQS-Hbs-KDEy, PQ-KDEy | chained: starts when run 5 ends (exit 0), from a clean worktree at `devel` | `make run-target-size-e44b ARGS="--methods SQS-H-KDEy SQS-Hbs-KDEy PQ-KDEy"` | about 1–2 h | — |
| 7 | WP-34 | E5.5 | BayCAP-pop, BayCAP-sample, three priors each | queued | `make run-binform-e55 ARGS="--methods BayesCAP-tcal_uniform BayesCAP-tcal_centre BayesCAP-tcal_edge BayesCAP-real-tcal_uniform BayesCAP-real-tcal_centre BayesCAP-real-tcal_edge"` | about 16–17 h | — |
| 8 | WP-34 | E4.4a | BayCAP-pop, BayCAP-sample | queued | `make run-target-size-e44a ARGS="--methods BayesCAP-tcal BayesCAP-real-tcal"` | about 4 h | — |
| 9 | WP-34 | E4.4b | BayCAP-pop, BayCAP-sample | queued | `make run-target-size-e44b ARGS="--methods BayesCAP-tcal BayesCAP-real-tcal"` | about 7–8 h | — |

## Notes

- Runs of the same experiment cannot overlap: `make run-<exp>` refuses to start while the tmux session `uncawe-<exp>` exists. Runs of different experiments can run in parallel (runs 1 and 2 ran beside run 0).
- Runs 0, 3, 6 and 9 store under `<OUT_DIR>/uncawe/target_size/` and log to `output/target_size.log`; runs 1, 4 and 7 under `<OUT_DIR>/uncawe/binform_e55/` (log `output/binform_e55.log`).
- The BayCAP runs (0, 7, 8, 9) use the NumPyro pool (32 workers); AC and the SQS methods (1–6) the regular pool (64 workers).
- Since run 1 the shared environment of `bcuda` has cap-ml `1dcd121` (KDEyML densities computed once in `RQBS` and `PrediQuant.fit`), which runs 4–6 need for their speed; the BayCAP methods do not use it.
- `make run-*` pushes the working tree, including uncommitted changes: launch from a clean tree (or a clean worktree at `devel`) when another session has uncommitted edits.
