# Level 4 — Cross-grid OPF surrogate

Train size-invariant GNNs (**MPNN** or **GraphSAGE**) on one or more IEEE/PGLearn
cases with a **fixed scenario budget** (default 50k total), then evaluate on
held-out grids. The high-level plan in `hello.md` may still call this stretch
goal “L5a”; in this repo it lives here as **L4**.

L1 holds the shared `dataset.py`, `models.py`, `train.py`, and `evaluate.py`.
This folder adds the multi-grid loader and drivers; `_l1_path.py` puts L1 on
`sys.path` locally, and on Modal L1 is mounted at `/code` (same mechanism).

## Layout

```
level 4 - cross-grid/
├── README.md              this file
├── _l1_path.py            register L1 on sys.path (local repo + Modal /code)
├── dataset_multi.py       concatenate grids, pooled standardization
├── train_multigrid.py     stratified K-fold by grid id, caps total scenarios
├── evaluate_cross_grid.py ensemble across folds; metrics match L1 evaluate.py
└── runs/                  optional local outputs (gitignored if you add it)
```

## Requirements

- Ingested NPZs under `level 0 - infrastructure/data/` (e.g. `*_pglearn_opf.npz`).
- Same conda env as L1 (`c01-gnn`).

## Local examples

```bash
conda activate c01-gnn
cd "level 4 - cross-grid"

# Leave-one-out: train on three cases, evaluate on the fourth
python train_multigrid.py \
  --train-cases case14_pglearn case30_pglearn case57_pglearn \
  --test-cases case118_pglearn \
  --model mpnn \
  --total-budget 50000 \
  --data-path "../level 0 - infrastructure/data" \
  --runs-root runs \
  --run-name loo_holdout_case118

python evaluate_cross_grid.py \
  --run runs/loo_holdout_case118 \
  --test-cases case118_pglearn \
  --data-path "../level 0 - infrastructure/data"

# Batch: every L4 run under a folder (dirs with manifest.json; skips L1 runs).
# Writes cross_grid_eval_batch.{csv,json} next to those run dirs.
python evaluate_cross_grid.py \
  --batch-runs-parent "../downloaded_runs/runs" \
  --data-path "../level 0 - infrastructure/data"
# Optional: also rewrite each run's cross_grid_eval.* — add --per-run-outputs
```

Training uses `level 1 - opf surrogate/config.yaml` by default (epochs, k-folds,
batch size, etc.). Pass `--config` to override.

## Modal

Scripts run from `/code4`; L1 configs are read from `/code/…`.

```bash
modal run cloud/modal_app.py::cross_grid_smoke
modal run cloud/modal_app.py::cross_grid_sweep
modal run cloud/modal_app.py::download_results
```

## Notes

- **Linear / MLP / Owerko** are rejected in `train_multigrid.py` (fixed `n_bus`).
- The L1 **constraint hinge** is forced off in multi-grid training (one `n_bus`
  per `ConstraintPenalty` instance).
