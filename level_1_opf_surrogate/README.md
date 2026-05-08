# Level 1 — Supervised AC OPF Surrogate

Train a GNN that maps `(network, loads, costs, limits)` → optimal dispatch
`(P_g, Q_g)` and AC state `(|V|, theta)` on a fixed grid. This is the first
model milestone. The surrogate built here is reused unmodified at L2
(warm-starting Ipopt) and at L3 (counterfactual generator for
strategic-bidding detection).

## Layout (matches L1-PF convention)

```
level_1_opf_surrogate/
├── config.yaml         default run: case14, mpnn, 5-fold CV
├── config_smoke.yaml   smoke run:   case14, mpnn-tiny, 2 folds, ~1 min
├── dataset.py          loads L0's NPZ -> list of PyG Data
├── models.py           baselines + sage + mpnn + owerko (global GNN)
├── train.py            K-fold CV training with early stopping
├── evaluate.py         pooled-fold metrics + comparison table
├── cross_grid_smoke.py forward-pass sanity (size-tied vs invariant)
└── runs/               training outputs (gitignored)
```

Multi-grid training and cross-case evaluation live in **`level_4_cross_grid/`**
(imports this folder via `_l1_path.py`).

Dependencies live at the repo root (`environment.yml`, env `c01-gnn`).

## End-to-end usage

```bash
conda activate c01-gnn
cd "level_1_opf_surrogate"

# 0. Confirm L0 has produced a dataset
ls "../level_0_infrastructure/data/"
# expect: case14_opf.npz (5000 scenarios)

# 1. Smoke (~1 min) — verify the pipeline works end-to-end
python train.py --config config_smoke.yaml --run-name smoke_mpnn

# 2. Train all four models with the default config
python train.py --config config.yaml --model linear --run-name case14_linear
python train.py --config config.yaml --model mlp    --run-name case14_mlp
python train.py --config config.yaml --model sage   --run-name case14_sage
python train.py --config config.yaml --model mpnn   --run-name case14_mpnn

# 3. Compare them
python evaluate.py
```

## What each model is for

| Model    | Spatial? | Why it's here |
|----------|----------|---------------|
| `linear` | no       | Floor: how much can a single matrix multiply do? |
| `mlp`    | no       | Strong non-spatial baseline. Same param budget as MPNN. |
| `sage`   | yes      | Light GNN baseline (no edge features). |
| `mpnn`   | yes      | Main model. Edge-conditioned message passing — uses line impedance and ratings. |

The `linear` and `mlp` baselines flatten per-bus features into a fixed-length
vector. They are deliberately tied to one bus count and **cannot run on a
different grid**. That's the point — they exist to test the central
hypothesis that spatial structure helps. `sage` and `mpnn` share weights
across nodes / edges and run on any graph size unmodified (L5a precondition).

## Per-bus feature layout (`x.shape == (N, 14)`)

| col   | feature           | static? | notes |
|-------|-------------------|---------|-------|
| 0..2  | bus type one-hot  | yes     | slack / PV / PQ |
| 3     | has_gen           | yes     | 1.0 if any gen at this bus |
| 4     | cost_c2           | yes     | quadratic cost coefficient (0 if no gen) |
| 5     | cost_c1           | yes     | linear cost coefficient |
| 6..7  | gen P_min, P_max  | yes     | active-power bounds in pu (0 if no gen) |
| 8..9  | gen Q_min, Q_max  | yes     | reactive-power bounds in pu |
| 10..11| bus V_min, V_max  | yes     | voltage bounds in pu |
| 12    | P_d_pu            | **no**  | aggregated active demand at this bus |
| 13    | Q_d_pu            | **no**  | aggregated reactive demand at this bus |

Static columns are broadcast across scenarios; only `P_d` and `Q_d` actually
vary between samples. Costs / limits are stored as features (not memorized
weights) — that's the L5a transfer-enabling discipline starting from L1.

## Per-edge feature layout (`edge_attr.shape == (2E, 4)`)

`(r, x, b, S_max)` per directed edge — line conductance, susceptance, charging,
and apparent-power rating, all in pu.

## Per-bus target layout (`y.shape == (N, 4)`)

`(V_mag_pu, theta_rad, P_g_pu, Q_g_pu)`. `P_g` and `Q_g` are zero at non-gen
buses — the model learns this trivially from the `has_gen` feature, and the
per-channel evaluation excludes non-gen buses for the dispatch metrics.

## Loss

```
total = MSE(y_norm) + lambda_t * hinge(denorm pred)
```

The MSE term is plain standardized MSE on all 4 channels at all buses. The
hinge term is an L1 penalty on bus-bound violations of the *denormalized*
prediction:

- voltage:  `max(0, V_min - V) + max(0, V - V_max)` averaged over all buses
- P_g, Q_g: `max(0, P_min - P_g) + max(0, P_g - P_max)` averaged over **gen
  slots only** so non-gen buses don't dilute the signal

L1 (not squared) is deliberate — the gradient stays equal to `lambda` for any
violation magnitude, so the term keeps biting until everything is inside the
box. Squared collapses to ~0 once violations are small and stops correcting
the long tail that drives the violation rate.

`lambda_t` ramps linearly from 0 to `lambda_constraint` over
`constraint_warmup_epochs` epochs, then holds. This lets the MSE term find a
rough fit before the constraint pulls predictions inside the feasible box.

`config.yaml` defaults: `lambda_constraint = 5.0`, warmup = 5 epochs. Set
`lambda_constraint: 0.0` to recover plain MSE.

**Line-flow violations are intentionally not in the loss at L1.** Computing
`|S_ij|` from `(V_mag, theta)` requires the Y_bus matrix and a power-flow
evaluation at the predicted state. Deferred to L2/L3 where it matters
operationally.

### Empirical effect (case14 smoke, 5 epochs, MPNN, 2-fold)

| run            | mae_Pg  | mae_V   | gap_\|μ\| | v_viol  | p_viol  |
|----------------|---------|---------|-----------|---------|---------|
| no hinge       | 0.0528  | 0.0029  | 0.0809    | 1.31%   | **20.00%** |
| L1 hinge λ=5   | 0.0618  | 0.0031  | 0.0912    | 0.12%   | **0.00%**  |

The hinge eliminates `p_violation_rate` (every scenario × gen pair is inside
its box) and cuts `v_violation_rate` ~10×, at the cost of ~17% worse
`mae_Pg` and a ~12% worse cost gap. That tradeoff is the right shape: the
surrogate now produces feasible dispatches that are slightly less optimal,
which is exactly what L2 needs as a warm start (Ipopt can't start from an
infeasible point cheaply, but it can polish a feasible one fast).

## Metrics (`evaluate.py`)

| metric              | meaning |
|---------------------|---------|
| `mae_V`             | per-bus voltage-magnitude MAE (pu) |
| `mae_theta`         | per-bus angle MAE (rad) |
| `mae_Pg`, `mae_Qg`  | per-generator dispatch MAE (pu); only over gen buses |
| `opt_gap_mean`      | signed mean of `(cost_pred - cost_true)/cost_true` per scenario |
| `opt_gap_abs_mean`  | mean absolute relative cost gap (closer to 0 is better) |
| `opt_gap_p95`       | 95th percentile of the signed gap (tail behavior) |
| `v_violation_rate`  | fraction of (scenario, bus) where `V_pred` is outside `[V_min, V_max]` |
| `p_violation_rate`  | fraction of (scenario, gen) where `P_g_pred` is outside `[P_min, P_max]` |
| `ms_per_scenario`   | batched inference wall-clock |

`mae_V` and `mae_theta` are the headline regression numbers.
`opt_gap_abs_mean` is the headline OPF number — directly comparable to ML-OPF
papers (HH-MPNN reports <1% on default topologies; that's the bar).

**Line-flow violations are deliberately not reported at L1.** Computing
`|S_ij|` from `(V_mag, theta)` requires the bus admittance matrix Y_bus and
a power-flow evaluation at the predicted state. We add it at L2/L3 when it
matters operationally.

## Defaults

`config.yaml` ships with `case14`, MPNN (3 layers, hidden=64), 5-fold CV,
50 epochs, patience 10, batch 64. On a laptop CPU each model trains in
a few minutes; the full four-model sweep is well under an hour.

## What this level deliberately does NOT do

- **No AC PF residual in the loss.** Adding `||g_PF(V, theta, P_g, Q_g, P_d, Q_d)||`
  at the predicted state is L4 work — that's the move from "feasible-ish dispatch"
  to "a state that actually satisfies Kirchhoff's laws".
- **No line-flow penalty.** Same reason — needs Y_bus.
- **No warm-start framing.** The surrogate is a final answer here; L2 swaps
  the framing to "warm-start Ipopt with this prediction."
- **No counterfactual residuals.** That's the L3 application of the same
  trained checkpoint.
- **No multi-grid training.** That is **Level 4** (`level_4_cross_grid/`);
  `hello.md` may still label the stretch goal L5a.

If you want any of these, that work belongs in the corresponding later
level's folder, not here.
