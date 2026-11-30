# Run plan

The queue of experiment runs on `bcuda`, in order. Each run starts only on the user's request (or chained to the previous one when the user asks so); the cards in `docs/work_plan.md` (Part III) hold the full log of each run. Estimates are rough ($\pm25\%$), from the timings in the run logs.

Updated: 2026-11-30 12:30.

| # | Card | Run | Methods | Status | Command | Estimate | Log (`~/uncawe-devel/output/runs/`) |
|---|---|---|---|---|---|---|---|
| 0 | WP-34 | E4.4b | BayCAP-Hf, BayCAP-KDEy ($\tau$ selected inside the fit) | done 09:34–16:41, exit 0, 360/360 tasks, no error | `make run-target-size-e44b ARGS="--methods BayesCAP-Hf-real-tcal BayCAP-KDEy-h-inst-cb-tcal-keep"` | about 7 h | `target-size-e44b_20261128-093420.out` |
| 1 | WP-34 | E5.5 | AC | done 12:24–12:26, exit 0, 150 tasks | `make run-binform-e55 ARGS="--methods AC-LSB"` | minutes | `binform-e55_20261128-122455.out` |
| 2 | WP-34 | E4.4a | AC | done 12:28–12:33, exit 0, 75 tasks | `make run-target-size-e44a ARGS="--methods AC-LSB"` | minutes | `target-size-e44a_20261128-122853.out` |
| 3 | WP-34 | E4.4b | AC | done 16:43–16:44 (chained), exit 0, 180/180 tasks, no error | `make run-target-size-e44b ARGS="--methods AC-LSB"` | minutes | `target-size-e44b_20261128-164313.out` |
| 4 | WP-36 | E5.5 | SQS-Hbs-KDEy  | done 16:45–22:10 (chained), exit 0, 105 tasks (the other 45 of the 150 stored on 2026-11-27, kept), no error | `make run-binform-e55 ARGS="--methods SQS-Hbs-KDEy"` | about 5.5 h | `binform-e55_20261128-164539.out` |
| 5 | WP-36 | E4.4a | SQS-Hbs-KDEy | done 22:11–07:58 (chained), exit 0, 75/75 tasks, no error | `make run-target-size-e44a ARGS="--methods SQS-Hbs-KDEy"` | about 10 h | `target-size-e44a_20261128-221133.out` |
| 6 | WP-36 | E4.4b | SQS-Hbs-KDEy | done 07:58–10:34 (chained), exit 0, 180/180 tasks, no error | `make run-target-size-e44b ARGS="--methods SQS-Hbs-KDEy"` | about 2.5 h | `target-size-e44b_20261129-075856.out` |
| 7 | WP-36 | `main` (E6.2 with KDEy) | PQ-KDEy-rho0.1, -rho0.3, -rho0.5, -rho0.7, -rho0.9 | done 10:35–11:09 (chained), exit 0, 325/325 tasks (the others stored on 2026-11-26), no error; 225 files (75 pairs × 3 metrics) for each $\rho$ | `make run-main-classic ARGS="--methods PQ-KDEy-rho0.1 PQ-KDEy-rho0.3 PQ-KDEy-rho0.5 PQ-KDEy-rho0.7 PQ-KDEy-rho0.9"` | about 1 h (old cap-ml: fit of PQ-KDEy about 29 min per task on average, now about $35\times$ faster) | `main-classic_20261129-103515.out` |
| 8 | WP-34 | E5.5 | BayCAP-pop, BayCAP-sample, three priors each | done 2026-11-29 11:13–23:54 (user's request), exit 0, 900 tasks (two passes of 450), no error | `make run-binform-e55 ARGS="--methods BayesCAP-tcal_uniform BayesCAP-tcal_centre BayesCAP-tcal_edge BayesCAP-real-tcal_uniform BayesCAP-real-tcal_centre BayesCAP-real-tcal_edge"` | about 16–17 h | `binform-e55_20261129-111316.out` |
| 9 | WP-34 | E4.4a | BayCAP-pop, BayCAP-sample | done 2026-11-29 23:55–2026-11-30 01:59 (chained), exit 0, 150/150 tasks, no error | `make run-target-size-e44a ARGS="--methods BayesCAP-tcal BayesCAP-real-tcal"` | about 4 h | `target-size-e44a_20261129-235546.out` |
| 10 | WP-34 | E4.4b | BayCAP-pop, BayCAP-sample | done 2026-11-30 02:00–06:45 (chained), exit 0, 360/360 tasks, no error | `make run-target-size-e44b ARGS="--methods BayesCAP-tcal BayesCAP-real-tcal"` | about 7–8 h | `target-size-e44b_20261130-020029.out` |
| 11 | WP-36 | E5.5 | SQS-H-KDEy | done 12:18–12:26 (user's request), exit 0, 75/75 tasks (the other 75 of the 150 stored on 2026-11-27, kept as with run 4), no error | `make run-binform-e55 ARGS="--methods SQS-H-KDEy"` | about 3–4 h (run 4: 105 tasks of SQS-Hbs-KDEy in 5.5 h; SQS-H has no bootstrap) | `binform-e55_20261130-121805.out` |
| 12 | WP-36 | E4.4a | SQS-H-KDEy | running since 12:26 (chained), 75 tasks, none stored before; 45/75 at 12:29, no error | `make run-target-size-e44a ARGS="--methods SQS-H-KDEy"` | at most about 10 h (run 5, SQS-Hbs-KDEy) | `target-size-e44a_20261130-122656.out` |
| 13 | WP-36 | E4.4b | SQS-H-KDEy | chained: starts when run 12 ends (exit 0), from a clean worktree at `devel`; 180 tasks, none stored | `make run-target-size-e44b ARGS="--methods SQS-H-KDEy"` | at most about 2.5 h (run 6, SQS-Hbs-KDEy) | — |

## Notes

- Runs of the same experiment cannot overlap: `make run-<exp>` refuses to start while the tmux session `uncawe-<exp>` exists. Runs of different experiments can run in parallel (runs 1 and 2 ran beside run 0).
- Runs 0, 2, 3, 5, 6, 9, 10, 12 and 13 store under `<OUT_DIR>/uncawe/target_size/` and log to `output/target_size.log`; runs 1, 4, 8 and 11 under `<OUT_DIR>/uncawe/binform_e55/` (log `output/binform_e55.log`); run 7 under `<OUT_DIR>/uncawe/main/` (log `output/main.log`).
- The BayCAP runs (0, 8, 9, 10) use the NumPyro pool (32 workers); AC, the SQS methods and PQ (1–7, 11–13) the regular pool (64 workers).
- Since run 1 the shared environment of `bcuda` has cap-ml `1dcd121` (KDEyML densities computed once in `RQBS` and `PrediQuant.fit`), which runs 4–7 and 11–13 need for their speed; the BayCAP methods do not use it.
- `make run-*` pushes the working tree, including uncommitted changes: launch from a clean tree (or a clean worktree at `devel`) when another session has uncommitted edits.
