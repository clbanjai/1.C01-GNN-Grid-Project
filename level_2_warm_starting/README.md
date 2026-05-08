# Level 2 — Warm-starting the OPF solver

L1 trained the GNN. L2 measures whether that model actually saves solver
time when used as an initial point for AC OPF.

## What gets compared

| condition | how the OPF starts | when | metrics |
|---|---|---|---|
| **Flat start** | Default pandapower init: V = 1.0 pu, theta = 0, P_g = midpoint | tonight (no model needed) | wall-clock, convergence rate |
| **Warm start** | GNN prediction as initial primal point | after L1 download | wall-clock, convergence rate, iteration delta |

L1's checkpoint is reused as-is; no retraining. The contribution at this
level is *evaluation*, not architecture.

## Solver: pandapower (PYPOWER + MIPS)

Both flat and warm runs use **the same backend** so the comparison is
honest. Specifically `pp.runopp()` which delegates to PYPOWER's MIPS
interior-point solver.

Why this and not Julia/Ipopt: PGLearn's published solve times use
JuMP + Ipopt. Mixing solvers between the flat and warm baselines would
conflate "warm-start helps" with "Julia is faster than Python," so we
keep both runs in the same Python solver. Absolute numbers therefore
won't match PGLearn's published numbers (Julia/Ipopt is ~3-5× faster than
Python/MIPS on the same problem). The *ratio* between flat and warm in
our setup is what L2 actually measures.

## Run order

### Now (no model required) — flat-start baseline

```powershell
cd "level_2_warm_starting"

# Quick sanity test: case14, 100 scenarios. ~30 seconds on a laptop.
python benchmark_baseline.py --case case14 --n 100

# The real baseline. case118, 100 scenarios. ~3-10 minutes.
python benchmark_baseline.py --case case118 --n 100
```

Each command writes `runs/baseline_<case>.json` with a per-scenario record
plus a summary block (mean / p50 / p95 / max / total seconds, convergence
rate). That's the "without warm-start" baseline.

### After L1 download — warm-start comparison

(Not implemented yet. After case118 sweep finishes, we'll add
`benchmark_warm.py` that loads the best mpnn checkpoint, predicts the
initial point per scenario, and re-runs the same N scenarios with that
point as the init. Same JSON schema, separate output file.)

## Output schema

`runs/baseline_<case>.json`:

```json
{
  "summary": {
    "case": "case118",
    "n_run": 100,
    "n_converged": 98,
    "convergence_rate": 0.98,
    "secs_mean": 1.214,
    "secs_p50": 1.180,
    "secs_p95": 1.620,
    "secs_max": 2.840,
    "secs_total": 119.0
  },
  "results": [
    {"scenario_idx": 4827, "converged": true,  "secs": 1.18, "cost": 12345.67, "error": null},
    {"scenario_idx": 1029, "converged": false, "secs": 4.20, "cost": null,     "error": "..."},
    ...
  ]
}
```

## What we are NOT measuring tonight (deferred)

- **Iteration count.** Pandapower exposes solver iterations only via
  `net._ppc["raw"]["info"]` and the format is solver-specific. We'll
  parse this when we add `benchmark_warm.py`, since the iteration delta
  is the headline number for L2 ("GNN cuts iterations by X%").
- **Stress scenarios** (loads at 1.3-1.6× nominal where flat start
  sometimes fails). Wait for the warm-start side first; the comparison
  is more meaningful when paired.
- **PGLearn Julia/Ipopt baseline** as published-numbers context. Easy to
  extract from `meta.h5` later if we want it for the writeup.
