"""Evaluate one or more trained runs and produce a comparison table.

Run:
    python evaluate.py                              # every run in runs/
    python evaluate.py --runs runs/case14_mpnn ...  # specific runs

Metric suite tracks the four metrics recommended in the PGLearn paper for ML
proxies of OPF [Klamkin, Tanneau, Van Hentenryck 2025], plus speed:

  (1) OPTIMALITY GAP -- (cost_pred - cost_true) / cost_true
        reported as mean, abs_mean, p50, p95, p99, max
        cost evaluated at the predicted dispatch using the scenario's quadratic
        cost curve. Unfair to read in isolation because predicted points are
        often infeasible -- always pair with violation metrics.

  (2) CONSTRAINT VIOLATIONS -- per group (V, P_g, Q_g), four numbers each:
        rate     = fraction of (scenario, slot) violating by > tol
        mean_mag = mean over violators of |violation| in pu
        max_mag  = max violation magnitude in pu
        total    = average per-scenario sum of violations in pu
      Line-flow violations are NOT computed at L1: they need the Y-bus matrix
      from network admittances, deferred to L2.

  (3) DISTANCE TO FEASIBLE SET (BOX PROXY) -- ||pred - clip(pred, lo, hi)||_2
      averaged per scenario, in pu. This is the cheap proxy: we project onto
      the box constraints (V, P_g, Q_g bounds) only. Full feasibility would
      require an NLP per scenario including the AC PF residual; defer to L4.
      Reported separately per group (V / Pg / Qg) and as the joint vector.

  (4) DISTANCE TO OPTIMAL SOLUTION -- ||pred - target||_2 in pu.
      Per channel and joint. A solution can have small cost gap and still be
      far from x* (alternate optima), or close to x* and far from feasible.

  TIMING:
    train_secs  -- summed across folds, read from the run's summary.json
    ms_per_scn  -- batched inference wall-clock per scenario
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import KFold
from torch_geometric.loader import DataLoader

from dataset import denormalize_y, load_scenarios
from models import build_model


_BOUND_TOL = 1e-3
V_IDX, TH_IDX, PG_IDX, QG_IDX = 0, 1, 2, 3


def pick_device(spec: str) -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _level1_root() -> Path:
    return Path(__file__).resolve().parent


def _effective_data_directory(cfg_path_str: str, cli_override: str | None) -> Path:
    """Directory that holds ``{{case_name}}_opf.npz`` files.

    * ``--data-path`` always wins.
    * Modal-style absolute ``/data/npz`` often does not exist on Windows; if that
      path is missing as a directory, we fall back to
      ``<repo>/level_0_infrastructure/data`` when it exists.
    * Non-absolute YAML paths resolve against cwd and then ``level_1_opf_surrogate``.
    """
    if cli_override is not None:
        return Path(cli_override).expanduser().resolve()

    raw = Path(cfg_path_str).expanduser()
    l1 = _level1_root()
    repo = l1.parent
    local_stash = repo / "level_0_infrastructure" / "data"

    if raw.is_absolute():
        if raw.is_dir():
            return raw.resolve()
        if local_stash.is_dir():
            return local_stash.resolve()
        return raw.resolve()

    for base in (Path.cwd(), l1):
        cand = (base / raw).resolve()
        if cand.is_dir():
            return cand
    if local_stash.is_dir():
        return local_stash.resolve()
    return (l1 / raw).resolve()


def predicted_cost_per_scenario(
    p_g_bus_pred: np.ndarray, gen_bus: np.ndarray,
    gen_c2: np.ndarray, gen_c1: np.ndarray, gen_c0: np.ndarray,
    base_mva: float,
) -> np.ndarray:
    """Cost = sum_g (c2 * P_g_MW^2 + c1 * P_g_MW + c0). Returns (S,)."""
    p_g_per_gen = p_g_bus_pred[:, gen_bus]
    p_g_mw = p_g_per_gen * base_mva
    cost = (gen_c2[None] * p_g_mw ** 2
            + gen_c1[None] * p_g_mw
            + gen_c0[None]).sum(axis=1)
    return cost


def _bound_violations(
    pred: np.ndarray, lo: np.ndarray, hi: np.ndarray, mask: np.ndarray | None,
    tol: float,
) -> dict:
    """Asymmetric box violation stats for one variable group.

    pred, lo, hi: (S, K). mask: (K,) of {0,1} or None to count every slot.

    Returns:
      rate     = #violators / #valid_slots
      mean_mag = mean of |violation| over violators (NaN if no violators)
      max_mag  = max  violation magnitude (0 if no violators)
      total    = mean over scenarios of sum of violations within scenario
                 (i.e. how much "infeasibility mass" per scenario, in pu)
    """
    over = np.maximum(pred - hi, 0.0)
    under = np.maximum(lo - pred, 0.0)
    mag = over + under
    if mask is not None:
        mag = mag * mask[None]
        n_slots = float(mask.sum()) * pred.shape[0]
    else:
        n_slots = float(np.prod(mag.shape))

    violators = mag > tol
    n_viol = int(violators.sum())
    return {
        "rate": float(n_viol / max(n_slots, 1.0)),
        "mean_mag": float(mag[violators].mean()) if n_viol > 0 else 0.0,
        "max_mag": float(mag.max()),
        "total": float(mag.sum(axis=1).mean()),
    }


def _box_distance(
    pred: np.ndarray, lo: np.ndarray, hi: np.ndarray, mask: np.ndarray | None,
) -> dict:
    """L2 distance per scenario from `pred` to its box-projection [lo, hi].

    Returns mean and p95 across scenarios.
    """
    proj = np.clip(pred, lo, hi)
    diff = pred - proj
    if mask is not None:
        diff = diff * mask[None]
    per_scn = np.sqrt((diff ** 2).sum(axis=1))
    return {
        "mean": float(per_scn.mean()),
        "p95": float(np.percentile(per_scn, 95)),
    }


def _l2_per_scenario(diff: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    if mask is not None:
        diff = diff * mask[None]
    return np.sqrt((diff ** 2).sum(axis=1))


def evaluate_run(run_dir: Path, data_list, meta, cfg, device) -> dict:
    """Per-fold inference on held-out scenarios; pool predictions; compute metrics."""
    kf = KFold(n_splits=cfg["k_folds"], shuffle=True, random_state=cfg["seed"])
    indices = np.arange(meta["n_scenarios"])

    n_bus = meta["n_bus"]
    has_gen = meta["has_gen"]
    has_gen_idx = np.where(has_gen > 0.5)[0]

    pred_chunks = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    true_chunks = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    val_idx_pool = []
    inference_times = []
    n_scenarios_timed = 0

    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        fold_dir = run_dir / f"fold_{fold}"
        ckpt = fold_dir / "best.pt"
        stats_path = fold_dir / "stats.pt"
        if not ckpt.exists() or not stats_path.exists():
            print(f"  skipping fold {fold}: missing checkpoint")
            continue

        # Standardization happens CPU-side; the DataLoader moves each batch
        # to `device` per iteration. Loading the stats to CPU avoids a device
        # mismatch when this script runs on a CUDA-enabled host but the
        # dataset tensors are still on CPU.
        bundle = torch.load(stats_path, map_location="cpu", weights_only=False)
        stats = bundle["stats"]

        x_mean, x_std = stats["x_mean"], stats["x_std"]
        y_mean, y_std = stats["y_mean"], stats["y_std"]
        fold_data = [d.clone() for d in data_list]
        for d in fold_data:
            d.x = (d.x - x_mean) / x_std
            d.y = (d.y - y_mean) / y_std

        loader = DataLoader([fold_data[i] for i in val_idx], batch_size=cfg["batch_size"])

        model = build_model(cfg["model"], meta, cfg["hidden_dim"], cfg["num_layers"]).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        model.eval()

        with torch.no_grad():
            t0 = time.time()
            for batch in loader:
                batch = batch.to(device)
                pred = denormalize_y(model(batch), stats)
                true = denormalize_y(batch.y, stats)
                for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX):
                    pred_chunks[c].append(pred[:, c].cpu().numpy())
                    true_chunks[c].append(true[:, c].cpu().numpy())
            elapsed = time.time() - t0
            inference_times.append(elapsed)
            n_scenarios_timed += len(val_idx)
        val_idx_pool.append(val_idx)

    if not pred_chunks[V_IDX]:
        return {"model": cfg["model"], "case": cfg["case_name"], "n_eval": 0}

    # Reshape pooled flat (B*N) arrays back to (S_eval, N).
    full_pool_idx = np.concatenate(val_idx_pool)
    n_eval = full_pool_idx.shape[0]
    flat_to_2d = lambda flat: np.concatenate(flat).reshape(n_eval, n_bus)
    v_pred = flat_to_2d(pred_chunks[V_IDX]); v_true = flat_to_2d(true_chunks[V_IDX])
    th_pred = flat_to_2d(pred_chunks[TH_IDX]); th_true = flat_to_2d(true_chunks[TH_IDX])
    pg_pred = flat_to_2d(pred_chunks[PG_IDX]); pg_true = flat_to_2d(true_chunks[PG_IDX])
    qg_pred = flat_to_2d(pred_chunks[QG_IDX]); qg_true = flat_to_2d(true_chunks[QG_IDX])

    # ---- Per-channel MAE (bookkeeping) ----------------------------------
    mae_V = float(np.abs(v_pred - v_true).mean())
    mae_theta = float(np.abs(th_pred - th_true).mean())
    if has_gen_idx.size > 0:
        mae_Pg = float(np.abs(pg_pred[:, has_gen_idx] - pg_true[:, has_gen_idx]).mean())
        mae_Qg = float(np.abs(qg_pred[:, has_gen_idx] - qg_true[:, has_gen_idx]).mean())
    else:
        mae_Pg = mae_Qg = float("nan")

    # ---- (1) Optimality gap --------------------------------------------
    cost_pred = predicted_cost_per_scenario(
        pg_pred, meta["gen_bus"],
        meta["gen_cost_c2"], meta["gen_cost_c1"], meta["gen_cost_c0"],
        meta["base_mva"],
    )
    cost_true = meta["true_cost"][full_pool_idx]
    gap = (cost_pred - cost_true) / np.maximum(np.abs(cost_true), 1e-6)
    opt_gap = {
        "mean": float(np.mean(gap)),
        "abs_mean": float(np.mean(np.abs(gap))),
        "p50": float(np.percentile(gap, 50)),
        "p95": float(np.percentile(gap, 95)),
        "p99": float(np.percentile(gap, 99)),
        "max": float(gap.max()),
    }

    # ---- (2) Constraint violations -------------------------------------
    v_min_b = np.broadcast_to(meta["v_min_pu"], (n_eval, n_bus))
    v_max_b = np.broadcast_to(meta["v_max_pu"], (n_eval, n_bus))
    viol_V = _bound_violations(v_pred, v_min_b, v_max_b, mask=None, tol=_BOUND_TOL)

    if has_gen_idx.size > 0:
        pmin_at_bus = np.zeros(n_bus, dtype=np.float32)
        pmax_at_bus = np.zeros(n_bus, dtype=np.float32)
        qmin_at_bus = np.zeros(n_bus, dtype=np.float32)
        qmax_at_bus = np.zeros(n_bus, dtype=np.float32)
        gb = meta["gen_bus"]
        pmin_at_bus[gb] = meta["gen_pmin_pu"]; pmax_at_bus[gb] = meta["gen_pmax_pu"]
        qmin_at_bus[gb] = meta["gen_qmin_pu"]; qmax_at_bus[gb] = meta["gen_qmax_pu"]
        pmin_b = np.broadcast_to(pmin_at_bus, (n_eval, n_bus))
        pmax_b = np.broadcast_to(pmax_at_bus, (n_eval, n_bus))
        qmin_b = np.broadcast_to(qmin_at_bus, (n_eval, n_bus))
        qmax_b = np.broadcast_to(qmax_at_bus, (n_eval, n_bus))
        viol_P = _bound_violations(pg_pred, pmin_b, pmax_b, mask=has_gen, tol=_BOUND_TOL)
        viol_Q = _bound_violations(qg_pred, qmin_b, qmax_b, mask=has_gen, tol=_BOUND_TOL)
    else:
        viol_P = viol_Q = {"rate": float("nan"), "mean_mag": 0.0, "max_mag": 0.0, "total": 0.0}

    # ---- (3) Distance to (box-)feasible set ----------------------------
    dist_feas_V = _box_distance(v_pred, v_min_b, v_max_b, mask=None)
    if has_gen_idx.size > 0:
        dist_feas_P = _box_distance(pg_pred, pmin_b, pmax_b, mask=has_gen)
        dist_feas_Q = _box_distance(qg_pred, qmin_b, qmax_b, mask=has_gen)
    else:
        dist_feas_P = dist_feas_Q = {"mean": 0.0, "p95": 0.0}

    # Joint distance: stack per-scenario residuals across groups, take L2.
    diff_V = v_pred - np.clip(v_pred, v_min_b, v_max_b)
    if has_gen_idx.size > 0:
        diff_P = (pg_pred - np.clip(pg_pred, pmin_b, pmax_b)) * has_gen[None]
        diff_Q = (qg_pred - np.clip(qg_pred, qmin_b, qmax_b)) * has_gen[None]
        joint_per_scn = np.sqrt((diff_V ** 2).sum(axis=1)
                                + (diff_P ** 2).sum(axis=1)
                                + (diff_Q ** 2).sum(axis=1))
    else:
        joint_per_scn = np.sqrt((diff_V ** 2).sum(axis=1))
    dist_feas_joint = {
        "mean": float(joint_per_scn.mean()),
        "p95": float(np.percentile(joint_per_scn, 95)),
    }

    # ---- (4) Distance to optimal solution ------------------------------
    dV = v_pred - v_true
    dT = th_pred - th_true
    dP = pg_pred - pg_true
    dQ = qg_pred - qg_true
    if has_gen_idx.size > 0:
        joint_opt = np.sqrt((dV ** 2).sum(axis=1)
                            + (dT ** 2).sum(axis=1)
                            + (dP[:, has_gen_idx] ** 2).sum(axis=1)
                            + (dQ[:, has_gen_idx] ** 2).sum(axis=1))
    else:
        joint_opt = np.sqrt((dV ** 2).sum(axis=1) + (dT ** 2).sum(axis=1))
    dist_opt = {
        "joint_mean": float(joint_opt.mean()),
        "joint_p95": float(np.percentile(joint_opt, 95)),
        "V_mean": float(np.sqrt((dV ** 2).sum(axis=1)).mean()),
        "theta_mean": float(np.sqrt((dT ** 2).sum(axis=1)).mean()),
        "Pg_mean": (float(np.sqrt((dP[:, has_gen_idx] ** 2).sum(axis=1)).mean())
                    if has_gen_idx.size > 0 else float("nan")),
        "Qg_mean": (float(np.sqrt((dQ[:, has_gen_idx] ** 2).sum(axis=1)).mean())
                    if has_gen_idx.size > 0 else float("nan")),
    }

    # ---- Timing --------------------------------------------------------
    summary_path = run_dir / "summary.json"
    train_secs_total = 0.0
    if summary_path.exists():
        s = json.load(open(summary_path))
        if isinstance(s, dict) and "train_secs_total" in s:
            train_secs_total = float(s["train_secs_total"])
        elif isinstance(s, list):  # legacy summaries
            train_secs_total = float(sum(r.get("train_secs", 0.0) for r in s))

    ms_per_scenario = (
        1000.0 * sum(inference_times) / max(n_scenarios_timed, 1)
    )

    return {
        "run": run_dir.name,
        "model": cfg["model"],
        "case": cfg["case_name"],
        "n_eval": int(n_eval),
        # MAE
        "mae_V": mae_V, "mae_theta": mae_theta, "mae_Pg": mae_Pg, "mae_Qg": mae_Qg,
        # (1) optimality gap
        "opt_gap": opt_gap,
        # (2) constraint violations per group
        "viol_V": viol_V, "viol_Pg": viol_P, "viol_Qg": viol_Q,
        # (3) distance to feasible (box proxy)
        "dist_feas_V": dist_feas_V, "dist_feas_Pg": dist_feas_P,
        "dist_feas_Qg": dist_feas_Q, "dist_feas_joint": dist_feas_joint,
        # (4) distance to optimal solution
        "dist_opt": dist_opt,
        # timing
        "train_secs": train_secs_total,
        "ms_per_scenario": float(ms_per_scenario),
    }


def _flatten(rec: dict) -> dict:
    """Flatten one nested result for CSV output (one row, one level deep)."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                out[f"{k}_{kk}"] = vv
        else:
            out[k] = v
    return out


def _print_table(results: list[dict]) -> None:
    """Three stacked tables: regression / feasibility-optimality / speed."""
    if not results:
        return

    # Table A — regression (MAE per channel + dist to optimal)
    print("\n--- (A) Regression quality (per-channel MAE in pu, joint dist to x*) ---")
    hdr = (f"{'run':<28}{'model':<8}{'mae_V':>9}{'mae_th':>9}"
           f"{'mae_Pg':>9}{'mae_Qg':>9}{'dist_x*':>10}{'dist_x*_p95':>13}")
    print(hdr); print("-" * len(hdr))
    for r in results:
        print(
            f"{r['run']:<28}{r['model']:<8}"
            f"{r['mae_V']:>9.4f}{r['mae_theta']:>9.4f}"
            f"{r['mae_Pg']:>9.4f}{r['mae_Qg']:>9.4f}"
            f"{r['dist_opt']['joint_mean']:>10.4f}"
            f"{r['dist_opt']['joint_p95']:>13.4f}"
        )

    # Table B — feasibility & optimality
    print("\n--- (B) Optimality gap and constraint violations "
          "(rate / mean magnitude in pu) ---")
    hdr = (f"{'run':<28}"
           f"{'gap_mu':>9}{'gap_p95':>10}{'gap_p99':>10}"
           f"{'V_rate':>9}{'V_mag':>9}"
           f"{'P_rate':>9}{'P_mag':>9}"
           f"{'Q_rate':>9}{'Q_mag':>9}"
           f"{'dist_feas':>11}")
    print(hdr); print("-" * len(hdr))
    for r in results:
        print(
            f"{r['run']:<28}"
            f"{r['opt_gap']['mean']:>+9.4f}"
            f"{r['opt_gap']['p95']:>+10.4f}"
            f"{r['opt_gap']['p99']:>+10.4f}"
            f"{r['viol_V']['rate']:>9.2%}{r['viol_V']['mean_mag']:>9.4f}"
            f"{r['viol_Pg']['rate']:>9.2%}{r['viol_Pg']['mean_mag']:>9.4f}"
            f"{r['viol_Qg']['rate']:>9.2%}{r['viol_Qg']['mean_mag']:>9.4f}"
            f"{r['dist_feas_joint']['mean']:>11.4f}"
        )

    # Table C — speed
    print("\n--- (C) Wall-clock ---")
    hdr = f"{'run':<28}{'train_s':>10}{'ms/scenario':>14}{'n_eval':>9}"
    print(hdr); print("-" * len(hdr))
    for r in results:
        print(
            f"{r['run']:<28}"
            f"{r['train_secs']:>10.1f}"
            f"{r['ms_per_scenario']:>14.2f}"
            f"{r['n_eval']:>9d}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=None,
                        help="Run directories. Defaults to all subdirs of runs-root.")
    parser.add_argument("--runs-root", default="runs",
                        help="Where the per-run subdirs live (default: runs/).")
    parser.add_argument("--data-path", default=None,
                        help="Override cfg['data_path'] for every run.")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--comparison-basename",
        default="comparison",
        help="Stem for pooled outputs under runs-root: <stem>.csv and <stem>.json "
             "(default: comparison).",
    )
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    if args.runs:
        run_dirs = [Path(r) for r in args.runs]
    else:
        run_dirs = (sorted([p for p in runs_root.iterdir() if p.is_dir()])
                    if runs_root.exists() else [])
    if not run_dirs:
        print(f"No runs found under {runs_root}. Train some models first.")
        return

    device = pick_device(args.device)
    results = []
    for run_dir in run_dirs:
        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            print(f"skipping {run_dir}: no config.yaml")
            continue
        cfg = yaml.safe_load(open(cfg_path))
        if args.data_path:
            cfg["data_path"] = args.data_path
        data_dir = _effective_data_directory(str(cfg["data_path"]), args.data_path)
        npz = data_dir / f"{cfg['case_name']}_opf.npz"
        if not npz.exists():
            print(f"skipping {run_dir}: missing data {npz}")
            continue

        print(f"\n=== {run_dir.name} ===")
        data_list, meta = load_scenarios(npz)
        result = evaluate_run(run_dir, data_list, meta, cfg, device)
        results.append(result)

    if not results:
        return

    _print_table(results)

    runs_root.mkdir(parents=True, exist_ok=True)
    stem = (args.comparison_basename or "comparison").strip()
    out_csv = runs_root / f"{stem}.csv"
    out_json = runs_root / f"{stem}.json"
    flat_rows = [_flatten(r) for r in results]
    fieldnames = sorted({k for r in flat_rows for k in r.keys()})
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)
    json.dump(results, open(out_json, "w"), indent=2)
    print(f"\nSaved {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
