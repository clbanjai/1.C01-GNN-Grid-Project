"""Build the L3 detector's feature matrices from observed + counterfactual dispatch.

Inputs:
  <case>_strategic_a2.npz     -- generate_strategic.py output (observed dispatch
                                  + ground-truth labels: is_strategic, did_strategize)
  <case>_counterfactual.npz   -- predict_counterfactual.py output (GNN-predicted
                                  competitive dispatch)

Two heads are exposed:

  (A) PER-GEN type detection
      Aggregates residuals across ALL scenarios for each generator. This is
      the BBW 2002 / Mansur 2007 framing: regulators flag firms whose dispatch
      is persistently above their competitive baseline.
      Features: residual percentiles, conditional moments, capacity, cost rank.

  (B) PER-CELL action detection
      Per-(scenario, gen) features. This is the harder, finer-grained task:
      "did THIS gen mark up in THIS scenario?" -- by design, ~16% of acting
      cells produce m=1 (LogNormal floor) and look truthful, so this task
      has an irreducible noise floor. Worth evaluating but the per-gen task
      is the main story.

Output (one NPZ for both heads):
  X_per_gen   (G, F_gen)   per-gen feature matrix
  y_type      (G,)         is_strategic  -- gen-level label
  X_per_cell  (S*G, F_cell) per-(scenario, gen) feature matrix
  y_action    (S*G,)       did_strategize -- cell-level label
  group_gen   (S*G,)       gen index per cell (for grouped CV)
  group_scn   (S*G,)       scenario index per cell (for grouped CV)
  feat_names_gen   list[str]
  feat_names_cell  list[str]
  case_label  scalar str   for downstream provenance

Run:
    python compute_features.py --case case14
    python compute_features.py --case case118
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _per_gen_features(
    residual_p: np.ndarray,        # (S, G)
    residual_q: np.ndarray,        # (S, G)
    p_max: np.ndarray,             # (G,)
    p_min: np.ndarray,
    c1: np.ndarray,                # (G,)
    c2: np.ndarray,
    p_g_obs_pu: np.ndarray,        # (S, G) -- raw observed P_g
) -> tuple[np.ndarray, list[str]]:
    """Aggregate residuals + static gen-level info into per-gen features."""
    g_count = residual_p.shape[1]

    def _moments(arr: np.ndarray, prefix: str) -> tuple[list[np.ndarray], list[str]]:
        # arr: (S, G). Return one row of length G per stat.
        cols = [
            arr.mean(axis=0),
            arr.std(axis=0),
            np.percentile(arr, 50, axis=0),
            np.percentile(arr, 75, axis=0),
            np.percentile(arr, 90, axis=0),
            np.percentile(arr, 95, axis=0),
            np.percentile(arr, 99, axis=0),
            arr.max(axis=0),
            arr.min(axis=0),
            (arr > 0).mean(axis=0).astype(np.float32),
            (np.abs(arr) > 0.01).mean(axis=0).astype(np.float32),  # >1% pu
        ]
        names = [f"{prefix}_mean", f"{prefix}_std", f"{prefix}_p50",
                 f"{prefix}_p75", f"{prefix}_p90", f"{prefix}_p95",
                 f"{prefix}_p99", f"{prefix}_max", f"{prefix}_min",
                 f"{prefix}_pos_rate", f"{prefix}_abs_gt_1pct_rate"]
        return cols, names

    cols, names = [], []
    rp_cols, rp_names = _moments(residual_p, "rP")
    cols += rp_cols; names += rp_names
    rq_cols, rq_names = _moments(residual_q, "rQ")
    cols += rq_cols; names += rq_names

    # Capacity utilisation: how often is gen at upper limit?
    pmax_b = p_max[None]
    near_pmax_rate = (p_g_obs_pu >= 0.95 * pmax_b).mean(axis=0).astype(np.float32)
    near_pmin_rate = (p_g_obs_pu <= 1.05 * p_min[None]).mean(axis=0).astype(np.float32)
    cols += [near_pmax_rate, near_pmin_rate]
    names += ["near_pmax_rate", "near_pmin_rate"]

    # Static cost / capacity descriptors
    pmax_share = p_max / max(float(p_max.sum()), 1e-8)
    cols += [
        c1.astype(np.float32),
        c2.astype(np.float32),
        p_max.astype(np.float32),
        p_min.astype(np.float32),
        pmax_share.astype(np.float32),
    ]
    names += ["c1", "c2", "p_max", "p_min", "pmax_share"]

    # Stack into (G, F_gen)
    X = np.stack(cols, axis=1).astype(np.float32)
    assert X.shape == (g_count, len(names))
    return X, names


def _per_cell_features(
    residual_p: np.ndarray,        # (S, G)
    residual_q: np.ndarray,
    p_g_obs_pu: np.ndarray,
    p_max: np.ndarray,             # (G,)
    c1: np.ndarray,
    c2: np.ndarray,
    p_d_total: np.ndarray,         # (S,)
) -> tuple[np.ndarray, list[str]]:
    """Per-(scenario, gen) features. Output shape (S*G, F_cell)."""
    S, G = residual_p.shape

    g_idx = np.broadcast_to(np.arange(G)[None], (S, G))
    s_idx = np.broadcast_to(np.arange(S)[:, None], (S, G))

    # Per-cell raw signals
    cell_rp = residual_p
    cell_rq = residual_q
    cell_obs = p_g_obs_pu
    cell_obs_over_pmax = p_g_obs_pu / np.maximum(p_max[None], 1e-8)

    # Static gen descriptors broadcast to every cell
    cell_c1 = np.broadcast_to(c1[None], (S, G)).astype(np.float32)
    cell_c2 = np.broadcast_to(c2[None], (S, G)).astype(np.float32)
    cell_pmax = np.broadcast_to(p_max[None], (S, G)).astype(np.float32)

    # Scenario-level system context broadcast to every cell
    cell_load_total = np.broadcast_to(p_d_total[:, None], (S, G)).astype(np.float32)

    cols = [
        cell_rp,
        cell_rq,
        cell_obs,
        cell_obs_over_pmax,
        cell_c1,
        cell_c2,
        cell_pmax,
        cell_load_total,
    ]
    names = ["rP", "rQ", "p_g_obs", "p_g_obs_over_pmax",
             "c1", "c2", "p_max", "load_total"]

    X = np.stack([c.reshape(-1) for c in cols], axis=1).astype(np.float32)
    assert X.shape == (S * G, len(names))

    group_gen = g_idx.reshape(-1).astype(np.int32)
    group_scn = s_idx.reshape(-1).astype(np.int32)
    return X, names, group_gen, group_scn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="case14",
                        help="Bare case name; expects "
                             "<data-path>/<case>_strategic_a2.npz and "
                             "<data-path>/<case>_counterfactual.npz.")
    parser.add_argument("--data-path", default="data")
    parser.add_argument("--out", default=None,
                        help="Output NPZ. Default: <data-path>/<case>_features.npz")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    strategic_npz = data_path / f"{args.case}_strategic_a2.npz"
    counter_npz = data_path / f"{args.case}_counterfactual.npz"
    for p in (strategic_npz, counter_npz):
        if not p.exists():
            raise SystemExit(f"Missing input: {p}")

    print(f"Loading {strategic_npz.name} ...")
    sd = np.load(strategic_npz)
    print(f"Loading {counter_npz.name} ...")
    cd = np.load(counter_npz)

    # Verify scenario alignment
    s_idx_obs = sd["scenario_idx"].astype(int)
    s_idx_pred = cd["scenario_idx"].astype(int)
    if not np.array_equal(s_idx_obs, s_idx_pred):
        raise SystemExit(
            "scenario_idx mismatch between strategic and counterfactual NPZ. "
            "Re-run predict_counterfactual.py against this strategic NPZ."
        )

    p_g_obs = sd["p_g_obs_pu"].astype(np.float32)
    q_g_obs = sd["q_g_obs_pu"].astype(np.float32)
    p_g_pred = cd["p_g_pred_pu"].astype(np.float32)
    q_g_pred = cd["q_g_pred_pu"].astype(np.float32)

    # Filter to converged scenarios only -- non-converged rows have NaNs in obs.
    is_converged = sd["is_converged"].astype(bool)
    n_total = is_converged.shape[0]
    n_conv = int(is_converged.sum())
    if n_conv < n_total:
        print(f"  filtering: {n_conv}/{n_total} converged scenarios kept")
    keep = is_converged
    p_g_obs = p_g_obs[keep]; q_g_obs = q_g_obs[keep]
    p_g_pred = p_g_pred[keep]; q_g_pred = q_g_pred[keep]
    s_idx = s_idx_obs[keep]

    # Residuals (the L3 detector's headline signal)
    residual_p = p_g_obs - p_g_pred
    residual_q = q_g_obs - q_g_pred
    print(f"  residual rP: mean={residual_p.mean():+.4f}, "
          f"std={residual_p.std():.4f}, "
          f"abs_p95={np.percentile(np.abs(residual_p), 95):.4f} pu")

    # Static gen-level info from the strategic NPZ (preserved from L0)
    p_max = sd["gen_pmax_pu"].astype(np.float32)
    p_min = sd["gen_pmin_pu"].astype(np.float32)
    c1 = sd["gen_cost_c1"].astype(np.float32)
    c2 = sd["gen_cost_c2"].astype(np.float32)

    # Scenario-level context: total load (in pu, summed across all loads)
    p_d_pu = sd["p_d_pu"].astype(np.float32)         # (50000, L) -- full L0
    p_d_total = p_d_pu.sum(axis=1)[s_idx_obs][keep]  # (S_eval_kept,)

    # ---- Build the two feature matrices
    print("\nBuilding per-gen features ...")
    X_per_gen, feat_names_gen = _per_gen_features(
        residual_p, residual_q, p_max, p_min, c1, c2, p_g_obs,
    )
    y_type = sd["is_strategic"].astype(np.int8)
    print(f"  X_per_gen: {X_per_gen.shape}, "
          f"y_type pos rate: {float(y_type.mean()):.3f}")

    print("\nBuilding per-cell features ...")
    X_per_cell, feat_names_cell, group_gen, group_scn = _per_cell_features(
        residual_p, residual_q, p_g_obs, p_max, c1, c2, p_d_total,
    )
    did_strat_full = sd["did_strategize"].astype(np.int8)  # (n_total, G)
    did_strat = did_strat_full[keep]                       # (S_eval_kept, G)
    y_action = did_strat.reshape(-1).astype(np.int8)
    print(f"  X_per_cell: {X_per_cell.shape}, "
          f"y_action pos rate: {float(y_action.mean()):.4f}")

    # ---- Save
    out_path = Path(args.out) if args.out else (
        data_path / f"{args.case}_features.npz"
    )
    np.savez(
        out_path,
        X_per_gen=X_per_gen,
        y_type=y_type,
        X_per_cell=X_per_cell,
        y_action=y_action,
        group_gen=group_gen,
        group_scn=group_scn,
        feat_names_gen=np.array(feat_names_gen),
        feat_names_cell=np.array(feat_names_cell),
        case_label=np.array(args.case),
        n_scenarios_kept=np.int32(p_g_obs.shape[0]),
        n_gen=np.int32(p_max.shape[0]),
    )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
