"""Cross-grid forward-pass smoke test (L1 exit criterion).

Verifies the size-invariance rule from hello.md:

    > Smoke test: every trained checkpoint must run, unmodified, on a
    > grid it wasn't trained on (e.g. train case14, forward-pass case30).

Two halves:

  (A) PLUMBING. Does forward() not crash, are output shapes right?
      - Linear / MLP : size-tied by construction. They MUST fail to
                       load_state_dict because their first / last layer
                       bakes n_bus into the parameter shape. That failure
                       is the test passing for these models.
      - GraphSAGE    : weight-shared across nodes; should run, finite.
      - MPNN         : weight-shared across nodes & edges; should run, finite.

  (B) ZERO-SHOT QUALITY. Quantifies how badly a single-grid-trained model
      generalizes to unseen grids. Same metric suite as evaluate.py:
        mae_V, mae_Pg            -- regression error on a sample
        gap_abs_mean, gap_p95    -- optimality gap (target-grid costs)
        V_rate, P_rate           -- box-constraint violation rates
        dist_x*                  -- joint L2 distance to target's optimum
      These numbers are EXPECTED TO BE BAD. The model was trained on one
      grid and never saw the others. The point is to set a baseline for
      L5a: multi-grid training should bring these numbers down.

Usage:
    python cross_grid_smoke.py
    python cross_grid_smoke.py --source case118_pglearn ^
        --targets case14_pglearn case30_pglearn case57_pglearn ^
        --n-eval 1000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader

from dataset import denormalize_y, load_scenarios
from evaluate import _bound_violations, predicted_cost_per_scenario
from models import build_model


_MODELS = ["linear", "mlp", "sage", "mpnn", "owerko"]
_SIZE_TIED_MODELS = {"linear", "mlp", "owerko"}  # dense layer baked to n_bus
_BOUND_TOL = 1e-3
V_IDX, TH_IDX, PG_IDX, QG_IDX = 0, 1, 2, 3


def pick_device(spec: str) -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model_and_stats(run_dir: Path, target_meta, cfg, device):
    """Build a model sized for the target grid and load source-grid weights.

    Returns (model, stats) on success, or raises (RuntimeError) for the
    expected size-mismatch case (Linear/MLP) and other load failures.
    """
    fold = run_dir / "fold_0"
    bundle = torch.load(fold / "stats.pt", map_location="cpu", weights_only=False)
    stats = bundle["stats"]

    model = build_model(cfg["model"], target_meta, cfg["hidden_dim"], cfg["num_layers"])
    state = torch.load(fold / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, stats


def try_forward(run_dir: Path, target_data, target_meta, cfg, device):
    """Plumbing check: forward-pass one tiny batch, look at shape + finiteness.

    Returns (status, detail). Status is "pass" / "tied" / "error".
    """
    fold = run_dir / "fold_0"
    if not (fold / "best.pt").exists() or not (fold / "stats.pt").exists():
        return "error", f"missing fold_0 artifacts in {run_dir}"

    try:
        model, stats = _load_model_and_stats(run_dir, target_meta, cfg, device)
    except RuntimeError as e:
        msg = str(e).split("\n")[0]
        if cfg["model"] in _SIZE_TIED_MODELS:
            return "tied", "size-tied as expected (state_dict shape mismatch)"
        return "error", f"unexpected load failure: {msg}"

    sample = [d.clone() for d in target_data[:8]]
    for d in sample:
        d.x = (d.x - stats["x_mean"]) / stats["x_std"]
    loader = DataLoader(sample, batch_size=len(sample))

    try:
        with torch.no_grad():
            batch = next(iter(loader)).to(device)
            pred = model(batch)
    except RuntimeError as e:
        return "error", f"forward() crashed: {str(e).splitlines()[0]}"

    expected = (batch.num_graphs * target_meta["n_bus"], 4)
    if tuple(pred.shape) != expected:
        return "error", f"shape {tuple(pred.shape)} != expected {expected}"
    if not torch.isfinite(pred).all():
        return "error", "produced NaN/Inf"

    return "pass", f"out {tuple(pred.shape)}, finite"


def evaluate_target(run_dir: Path, target_data, target_meta, cfg, device, n_eval: int):
    """Run the spatial model on `n_eval` target scenarios and compute metrics.

    Uses the SOURCE grid's normalization stats for inputs and outputs (this is
    what real zero-shot deployment would do) and the TARGET grid's cost
    coefficients and bounds for evaluation.
    """
    n_eval = min(n_eval, len(target_data))
    sample = [d.clone() for d in target_data[:n_eval]]

    model, stats = _load_model_and_stats(run_dir, target_meta, cfg, device)

    # Standardize x with source stats. Leave y as-is: it's already in pu
    # (load_scenarios doesn't standardize) and we'll denormalize the
    # prediction with source stats so both sides are in pu for comparison.
    for d in sample:
        d.x = (d.x - stats["x_mean"]) / stats["x_std"]

    loader = DataLoader(sample, batch_size=64)
    pred_buf = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    true_buf = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = denormalize_y(model(batch), stats).cpu().numpy()
            true = batch.y.cpu().numpy()
            for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX):
                pred_buf[c].append(pred[:, c])
                true_buf[c].append(true[:, c])

    n_bus = target_meta["n_bus"]
    flat_to_2d = lambda parts: np.concatenate(parts).reshape(n_eval, n_bus)
    v_pred, v_true = flat_to_2d(pred_buf[V_IDX]), flat_to_2d(true_buf[V_IDX])
    th_pred, th_true = flat_to_2d(pred_buf[TH_IDX]), flat_to_2d(true_buf[TH_IDX])
    pg_pred, pg_true = flat_to_2d(pred_buf[PG_IDX]), flat_to_2d(true_buf[PG_IDX])
    qg_pred, qg_true = flat_to_2d(pred_buf[QG_IDX]), flat_to_2d(true_buf[QG_IDX])

    has_gen = target_meta["has_gen"]
    has_gen_idx = np.where(has_gen > 0.5)[0]
    mae_V = float(np.abs(v_pred - v_true).mean())
    mae_Pg = (float(np.abs(pg_pred[:, has_gen_idx] - pg_true[:, has_gen_idx]).mean())
              if has_gen_idx.size > 0 else float("nan"))

    # Optimality gap using TARGET grid's cost curve (the model's prediction
    # gets re-priced against whatever grid it's deployed on).
    cost_pred = predicted_cost_per_scenario(
        pg_pred, target_meta["gen_bus"],
        target_meta["gen_cost_c2"], target_meta["gen_cost_c1"], target_meta["gen_cost_c0"],
        target_meta["base_mva"],
    )
    cost_true = target_meta["true_cost"][:n_eval]
    gap = (cost_pred - cost_true) / np.maximum(np.abs(cost_true), 1e-6)
    gap_abs_mean = float(np.mean(np.abs(gap)))
    gap_p95 = float(np.percentile(gap, 95))

    # Box-constraint violations against TARGET grid's bounds.
    v_min = target_meta["v_min_pu"]; v_max = target_meta["v_max_pu"]
    v_min_b = np.broadcast_to(v_min, (n_eval, n_bus))
    v_max_b = np.broadcast_to(v_max, (n_eval, n_bus))
    viol_V = _bound_violations(v_pred, v_min_b, v_max_b, mask=None, tol=_BOUND_TOL)

    if has_gen_idx.size > 0:
        pmin_at_bus = np.zeros(n_bus, dtype=np.float32)
        pmax_at_bus = np.zeros(n_bus, dtype=np.float32)
        gb = target_meta["gen_bus"]
        pmin_at_bus[gb] = target_meta["gen_pmin_pu"]
        pmax_at_bus[gb] = target_meta["gen_pmax_pu"]
        pmin_b = np.broadcast_to(pmin_at_bus, (n_eval, n_bus))
        pmax_b = np.broadcast_to(pmax_at_bus, (n_eval, n_bus))
        viol_P = _bound_violations(pg_pred, pmin_b, pmax_b, mask=has_gen, tol=_BOUND_TOL)
    else:
        viol_P = {"rate": float("nan"), "mean_mag": 0.0, "max_mag": 0.0, "total": 0.0}

    # Joint distance to target's optimum.
    dV = v_pred - v_true; dT = th_pred - th_true
    dP = pg_pred - pg_true; dQ = qg_pred - qg_true
    if has_gen_idx.size > 0:
        joint = np.sqrt((dV ** 2).sum(axis=1) + (dT ** 2).sum(axis=1)
                        + (dP[:, has_gen_idx] ** 2).sum(axis=1)
                        + (dQ[:, has_gen_idx] ** 2).sum(axis=1))
    else:
        joint = np.sqrt((dV ** 2).sum(axis=1) + (dT ** 2).sum(axis=1))

    return {
        "n_eval": n_eval,
        "mae_V": mae_V,
        "mae_Pg": mae_Pg,
        "gap_abs_mean": gap_abs_mean,
        "gap_p95": gap_p95,
        "V_rate": viol_V["rate"],
        "P_rate": viol_P["rate"],
        "dist_x*": float(joint.mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="case118_pglearn",
                   help="Case the checkpoints were trained on.")
    p.add_argument("--targets", nargs="+",
                   default=["case14_pglearn", "case30_pglearn", "case57_pglearn"])
    p.add_argument("--runs-root",
                   default=r"C:\Users\claud\AppData\Local\Temp\c01-gnn-runs\runs",
                   help="Where the per-run subdirs live.")
    p.add_argument("--data-path", default="../level_0_infrastructure/data")
    p.add_argument("--n-eval", type=int, default=1000,
                   help="How many target scenarios to evaluate per spatial model.")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    runs_root = Path(args.runs_root)
    data_path = Path(args.data_path)
    device = pick_device(args.device)

    print(f"Source: {args.source}    Runs root: {runs_root}")
    print(f"Targets: {args.targets}    Device: {device}    n_eval: {args.n_eval}\n")

    targets = []
    for tgt in args.targets:
        npz = data_path / f"{tgt}_opf.npz"
        if not npz.exists():
            print(f"  [skip target] {tgt}: {npz} not found")
            continue
        print(f"  loading target {tgt} ...")
        data, meta = load_scenarios(npz)
        targets.append((tgt, data, meta))

    plumbing_rows = []  # (model, target, status, detail)
    quality_rows = []   # (model, target, metrics dict)

    for model_name in _MODELS:
        run_dir = runs_root / f"{args.source}_{model_name}"
        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            print(f"  [skip model] {model_name}: {run_dir} missing")
            continue
        cfg = yaml.safe_load(open(cfg_path))

        for tgt, data, meta in targets:
            status, detail = try_forward(run_dir, data, meta, cfg, device)
            plumbing_rows.append((model_name, tgt, status, detail))
            if status == "pass":
                metrics = evaluate_target(run_dir, data, meta, cfg, device, args.n_eval)
                quality_rows.append((model_name, tgt, metrics))

    # ---- (A) Plumbing table -----------------------------------------------
    print(f"\n=== (A) Plumbing: source = {args.source} ===")
    hdr = f"{'model':<8}{'target':<22}{'status':<8}detail"
    print(hdr); print("-" * max(80, len(hdr)))
    for m, t, s, d in plumbing_rows:
        marker = {"pass": "[PASS]", "tied": "[TIED]", "error": "[FAIL]"}[s]
        print(f"{m:<8}{t:<22}{marker:<8}{d}")

    n_pass = sum(1 for _, _, s, _ in plumbing_rows if s == "pass")
    n_tied = sum(1 for _, _, s, _ in plumbing_rows if s == "tied")
    n_err = sum(1 for _, _, s, _ in plumbing_rows if s == "error")
    print(f"\nPASS: {n_pass}    TIED-by-design (Linear/MLP): {n_tied}    ERROR: {n_err}")

    spatial_runs = [r for r in plumbing_rows if r[0] not in _SIZE_TIED_MODELS]
    spatial_pass = bool(spatial_runs) and all(r[2] == "pass" for r in spatial_runs)
    tied_runs = [r for r in plumbing_rows if r[0] in _SIZE_TIED_MODELS]
    tied_ok = bool(tied_runs) and all(r[2] == "tied" for r in tied_runs)
    if spatial_pass and tied_ok and n_err == 0:
        print("Size-invariance check: MET. Spatial models forward-pass on "
              "unseen grids; non-spatial baselines fail as designed.")
    else:
        print("Size-invariance check: NOT MET. Investigate any [FAIL] rows above.")

    # ---- (B) Quality table ------------------------------------------------
    if quality_rows:
        print(f"\n=== (B) Zero-shot transfer quality "
              f"({args.n_eval} scenarios per (model, target)) ===")
        print("Model trained on the source grid only, evaluated on each "
              "target with target-grid costs and bounds.")
        print("Numbers ARE EXPECTED TO BE BAD: this is the gap multi-grid "
              "training (L5a) needs to close.\n")
        hdr = (f"{'model':<8}{'target':<22}"
               f"{'mae_V':>8}{'mae_Pg':>9}"
               f"{'gap_abs':>10}{'gap_p95':>10}"
               f"{'V_rate':>9}{'P_rate':>9}{'dist_x*':>10}")
        print(hdr); print("-" * len(hdr))
        for m, t, q in quality_rows:
            print(
                f"{m:<8}{t:<22}"
                f"{q['mae_V']:>8.4f}{q['mae_Pg']:>9.4f}"
                f"{q['gap_abs_mean']:>+10.4f}{q['gap_p95']:>+10.4f}"
                f"{q['V_rate']:>9.2%}{q['P_rate']:>9.2%}"
                f"{q['dist_x*']:>10.4f}"
            )


if __name__ == "__main__":
    main()
