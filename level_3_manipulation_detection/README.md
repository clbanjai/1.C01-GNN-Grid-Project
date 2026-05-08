# Level 3 — Market manipulation detection

Detect generators that bid above true marginal cost by comparing observed dispatch to a counterfactual produced by the L1 GNN surrogate.

## Pipeline

```
generate_strategic.py  ───┐
   strategic re-solves    │
                          ▼
                  <case>_strategic_a2.npz
                          │
                          ▼
predict_counterfactual.py  (uses L1 owerko checkpoint)
                          │
                          ▼
                <case>_counterfactual.npz
                          │
                          ▼
       compute_features.py  (residuals, aggregates)
                          │
                          ▼
                <case>_features.npz
                          │
                          ▼
        train_detector.py  (LR + GBT, two heads)
                          │
                          ▼
              detector_<run>/
                          │
                          ▼
       evaluate_detector.py (ROC/PR plots)
                          │
                          ▼
              detector_<run>/*.png + summary.json
```

## Generative model (A3)

Three layers of randomness, drawn at different granularities:

| Layer | Granularity | Distribution | Default |
|---|---|---|---|
| 1. type | per gen, once | `Bernoulli(p_strategic_type)` | 0.30 |
| 2. action | per (scenario, strategic gen) | `Bernoulli(p_act)` | 0.30 |
| 3. magnitude | per acting cell | `max(LogNormal(mu, sigma), 1)` | (0.10, 0.10) |

Effective rate of `markup > 1` ≈ 0.30 × 0.30 × 0.84 ≈ 7.6 % of (scenario, gen) cells.

Layer 1 has a resample-up-to-10× guard so a small grid like case14 (n_gen=5) never produces zero strategic-type gens.

## Two detection heads

| | Per-gen TYPE | Per-cell ACTION |
|---|---|---|
| label | `is_strategic[g]` | `did_strategize[s, g]` |
| n rows (case14+case118) | 5 + 54 = 59 | 5,000 × (5 + 54) ≈ 295k |
| CV | LeaveOneGroupOut by gen | GroupKFold(5) by scenario |
| narrative | "which generators are gaming?" (BBW 2002 framing) | "did manipulation happen here?" |
| irreducible noise | none — labels are deterministic given Layer 1 | ~16 % — strategic gens occasionally bid truthfully (LogNormal floor) |

The per-gen head is the headline. The per-cell head is honest about per-event detectability and useful for showing where the signal concentrates.

## Run order

### 1. Generate strategic data (cloud, ~42 min wall)

```powershell
modal run cloud/modal_app.py::gen_strategic `
    --cases case14,case118 --n 5000 `
    --p-strategic 0.30 --p-act 0.30
modal run cloud/modal_app.py::download_strategic --target "level_3_manipulation_detection/data"
```

Default Modal download lands NPZs at `%TEMP%\c01-gnn-strategic\strategic\` — passing `--target` puts them inside this folder instead.

### 2. Predict the counterfactual (local, ~30 sec for case14, ~3 min for case118)

```powershell
cd "level_3_manipulation_detection"
python predict_counterfactual.py --case case14 --model owerko
python predict_counterfactual.py --case case118 --model owerko
```

Reads the L1 checkpoint from `level_1_opf_surrogate/runs_cloud/runs/<case>_pglearn_owerko/fold_0/`.

### 3. Build features (local, ~5 sec)

```powershell
python compute_features.py --case case14
python compute_features.py --case case118
```

### 4. Train detectors (local, ~30 sec on subsampled cells)

```powershell
python train_detector.py --cases case14 case118
```

This produces `data/detector_case14-case118_<timestamp>/` containing pickled models and `summary.json`.

### 5. Evaluate (local, ~10 sec)

```powershell
python evaluate_detector.py --run-dir "data/detector_case14-case118_<timestamp>"
```

ROC / PR curves and feature importances land alongside.

## What success looks like

- **Per-gen AUROC ≥ 0.85** with the GNN counterfactual; meaningfully (≥ 0.10) above what merit-order or linear-counterfactual residuals achieve. That's the empirical case for using the GNN.
- **Per-cell AUROC ≥ 0.70**, with AP > 0.20 (markedly above the ~7.6 % base rate). The per-cell task is harder by design because of the LogNormal floor, so we're tolerant here.
- **GBT feature importance dominated by `rP_p95` / `rP_mean` / `rP_max`** for the type head — i.e. the model leans on residuals, not on `c1` or `pmax` directly. If the GBT is leaning on cost coefficients, we're learning "low-cost gens are strategic", which is *true in our generative model* (since strategic gens are picked at random across cost levels) but would be a leak if you accidentally set `p_strategic` correlated with cost.

## Files

| File | Purpose |
|---|---|
| `generate_strategic.py` | A3 strategic-bid OPF re-solves. Cloud-runnable via `cloud/modal_app.py::gen_strategic`. |
| `predict_counterfactual.py` | L1 GNN forward pass on every observed scenario; outputs counterfactual dispatch. |
| `compute_features.py` | Residuals → per-gen aggregates and per-cell raw features. |
| `train_detector.py` | LogisticRegression + GradientBoostingClassifier × two heads, with grouped CV. |
| `evaluate_detector.py` | ROC/PR plots, feature-importance dump. |
| `data/` | All NPZs (input + intermediate + output) and the trained detector dirs. |
