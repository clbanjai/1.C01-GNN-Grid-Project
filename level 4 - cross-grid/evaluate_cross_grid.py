"""Cross-grid evaluator for Level 4 multi-grid runs.

Loads fold checkpoints from `train_multigrid.py`, ensembles predictions across
folds, and computes the same metric suite as `level 1/opf surrogate/evaluate.py`
using each **test** grid's limits, costs, and optimal costs.

Run:
    cd "level 4 - cross-grid"
    python evaluate_cross_grid.py \\
        --run runs/loo_holdout_case118 \\
        --test-cases case118_pglearn \\
        --data-path "../level 0 - infrastructure/data"

Batch (every subdir with ``manifest.json`` + ``fold_0/best.pt`` — skips L1 runs):

    python evaluate_cross_grid.py \\
        --batch-runs-parent "../downloaded_runs/runs" \\
        --data-path "../level 0 - infrastructure/data"

Uses ``manifest.json`` ``test_cases``; for ``joint_*`` (empty test_cases), evaluates
on all ``train_cases``. Writes ``cross_grid_eval_batch.{json,csv}`` under
``--batch-runs-parent``.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import _l1_path  # noqa: F401
import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader

from dataset import denormalize_y, load_scenarios
from evaluate import (
    V_IDX, TH_IDX, PG_IDX, QG_IDX,
    _BOUND_TOL, _bound_violations, _box_distance,
    pick_device, predicted_cost_per_scenario, _flatten,
)
from models import build_model


def _resolve_npz(case: str, data_path: Path) -> Path:
    for suffix in ("_pglearn_opf.npz", "_opf.npz"):
        candidate = data_path / f"{case}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No NPZ for {case} under {data_path}")


def _load_run_info(run_dir: Path) -> dict:
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    fold_dirs = sorted([p for p in run_dir.iterdir()
                        if p.is_dir() and p.name.startswith("fold_")])
    return {"cfg": cfg, "fold_dirs": fold_dirs}


def evaluate_on_test_grid(
    run_dir: Path, test_npz: Path, device: torch.device,
) -> dict:
    info = _load_run_info(run_dir)
    cfg = info["cfg"]
    fold_dirs = info["fold_dirs"]
    if not fold_dirs:
        raise RuntimeError(f"No folds under {run_dir}")

    case_short = test_npz.stem.replace("_opf", "").replace("_pglearn", "")
    print(f"  loading test grid {case_short} from {test_npz}")
    raw_data, meta = load_scenarios(test_npz)

    n_bus = meta["n_bus"]
    has_gen = meta["has_gen"]
    has_gen_idx = np.where(has_gen > 0.5)[0]
    n_eval = meta["n_scenarios"]

    accum = {c: np.zeros((n_eval, n_bus), dtype=np.float64)
             for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX)}
    true_arrays = {c: None for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX)}

    inference_times = []
    n_folds_used = 0
    for fold_dir in fold_dirs:
        ckpt = fold_dir / "best.pt"
        stats_path = fold_dir / "stats.pt"
        if not ckpt.exists() or not stats_path.exists():
            continue

        bundle = torch.load(stats_path, map_location="cpu", weights_only=False)
        stats = bundle["stats"]

        test_data = [d.clone() for d in raw_data]
        for d in test_data:
            d.x = (d.x - stats["x_mean"]) / stats["x_std"]
            d.y = (d.y - stats["y_mean"]) / stats["y_std"]

        loader = DataLoader(test_data, batch_size=int(cfg.get("batch_size", 64)))

        model = build_model(
            cfg["model"], meta, cfg["hidden_dim"], cfg["num_layers"]
        ).to(device)
        model.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=False)
        )
        model.eval()

        per_fold = {c: [] for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX)}
        true_acc = {c: [] for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX)}
        with torch.no_grad():
            t0 = time.time()
            for batch in loader:
                batch = batch.to(device)
                pred = denormalize_y(model(batch), stats)
                true = denormalize_y(batch.y, stats)
                for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX):
                    per_fold[c].append(pred[:, c].cpu().numpy())
                    true_acc[c].append(true[:, c].cpu().numpy())
            inference_times.append(time.time() - t0)

        for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX):
            arr = np.concatenate(per_fold[c]).reshape(n_eval, n_bus)
            accum[c] += arr.astype(np.float64)
            if true_arrays[c] is None:
                true_arrays[c] = (
                    np.concatenate(true_acc[c]).reshape(n_eval, n_bus)
                )
        n_folds_used += 1
        print(f"    fold {fold_dir.name} done")

    if n_folds_used == 0:
        raise RuntimeError(f"No usable folds in {run_dir}")

    v_pred = (accum[V_IDX] / n_folds_used).astype(np.float32)
    th_pred = (accum[TH_IDX] / n_folds_used).astype(np.float32)
    pg_pred = (accum[PG_IDX] / n_folds_used).astype(np.float32)
    qg_pred = (accum[QG_IDX] / n_folds_used).astype(np.float32)
    v_true, th_true = true_arrays[V_IDX], true_arrays[TH_IDX]
    pg_true, qg_true = true_arrays[PG_IDX], true_arrays[QG_IDX]

    mae_V = float(np.abs(v_pred - v_true).mean())
    mae_theta = float(np.abs(th_pred - th_true).mean())
    if has_gen_idx.size > 0:
        mae_Pg = float(np.abs(pg_pred[:, has_gen_idx] - pg_true[:, has_gen_idx]).mean())
        mae_Qg = float(np.abs(qg_pred[:, has_gen_idx] - qg_true[:, has_gen_idx]).mean())
    else:
        mae_Pg = mae_Qg = float("nan")

    cost_pred = predicted_cost_per_scenario(
        pg_pred, meta["gen_bus"],
        meta["gen_cost_c2"], meta["gen_cost_c1"], meta["gen_cost_c0"],
        meta["base_mva"],
    )
    cost_true = meta["true_cost"]
    gap = (cost_pred - cost_true) / np.maximum(np.abs(cost_true), 1e-6)
    opt_gap = {
        "mean": float(np.mean(gap)),
        "abs_mean": float(np.mean(np.abs(gap))),
        "p50": float(np.percentile(gap, 50)),
        "p95": float(np.percentile(gap, 95)),
        "p99": float(np.percentile(gap, 99)),
        "max": float(gap.max()),
    }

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
        viol_P = viol_Q = {"rate": float("nan"), "mean_mag": 0.0,
                           "max_mag": 0.0, "total": 0.0}
        pmin_b = pmax_b = qmin_b = qmax_b = None

    dist_feas_V = _box_distance(v_pred, v_min_b, v_max_b, mask=None)
    if has_gen_idx.size > 0:
        dist_feas_P = _box_distance(pg_pred, pmin_b, pmax_b, mask=has_gen)
        dist_feas_Q = _box_distance(qg_pred, qmin_b, qmax_b, mask=has_gen)
    else:
        dist_feas_P = dist_feas_Q = {"mean": 0.0, "p95": 0.0}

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

    ms_per_scn = (1000.0 * sum(inference_times) / max(n_eval * n_folds_used, 1))
    return {
        "run": run_dir.name,
        "model": cfg["model"],
        "test_case": case_short,
        "n_eval": int(n_eval),
        "n_folds_used": n_folds_used,
        "mae_V": mae_V, "mae_theta": mae_theta,
        "mae_Pg": mae_Pg, "mae_Qg": mae_Qg,
        "opt_gap": opt_gap,
        "viol_V": viol_V, "viol_Pg": viol_P, "viol_Qg": viol_Q,
        "dist_feas_V": dist_feas_V, "dist_feas_Pg": dist_feas_P,
        "dist_feas_Qg": dist_feas_Q, "dist_feas_joint": dist_feas_joint,
        "dist_opt": dist_opt,
        "ms_per_scenario": float(ms_per_scn),
    }


def _test_cases_for_manifest(manifest: dict) -> list[str]:
    """Held-out grids from training, or all train grids for joint runs."""
    tc = manifest.get("test_cases") or []
    if tc:
        return list(tc)
    return list(manifest.get("train_cases") or [])


def _discover_batch_run_dirs(parent: Path) -> list[Path]:
    out = []
    for sub in sorted(parent.iterdir()):
        if not sub.is_dir():
            continue
        if not (sub / "manifest.json").is_file():
            continue
        if not (sub / "fold_0" / "best.pt").is_file():
            continue
        out.append(sub)
    return out


def _print_table(rows: list[dict]) -> None:
    if not rows:
        return
    print("\n--- Cross-grid evaluation (ensembled across folds) ---")
    hdr = (
        f"{'run':<32}{'test':<10}{'mae_V':>9}{'mae_Pg':>9}"
        f"{'gap_mu':>10}{'gap_p95':>10}"
        f"{'V_rate':>9}{'P_rate':>9}{'Q_rate':>9}"
        f"{'dist_x*':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['run']:<32}{r['test_case']:<10}"
            f"{r['mae_V']:>9.4f}{r['mae_Pg']:>9.4f}"
            f"{r['opt_gap']['mean']:>+10.4f}"
            f"{r['opt_gap']['p95']:>+10.4f}"
            f"{r['viol_V']['rate']:>9.2%}"
            f"{r['viol_Pg']['rate']:>9.2%}"
            f"{r['viol_Qg']['rate']:>9.2%}"
            f"{r['dist_opt']['joint_mean']:>11.4f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None,
                        help="Single multigrid run dir (use with --test-cases).")
    parser.add_argument("--test-cases", nargs="*", default=None,
                        help="Test cases for --run mode (e.g. case118_pglearn).")
    parser.add_argument("--batch-runs-parent", default=None,
                        help="Parent folder containing L4 run subdirs (manifest.json).")
    parser.add_argument("--batch-out-prefix", default="cross_grid_eval_batch",
                        help="Filename stem for combined batch JSON/CSV under parent.")
    parser.add_argument("--per-run-outputs", action="store_true",
                        help="In batch mode, also write cross_grid_eval.* inside each run dir.")
    parser.add_argument("--data-path", required=True,
                        help="Folder containing the test grids' NPZs.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-prefix", default="cross_grid_eval",
                        help="Single-run output stem (under --run).")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    device = pick_device(args.device)

    if args.batch_runs_parent:
        parent = Path(args.batch_runs_parent)
        if not parent.is_dir():
            raise FileNotFoundError(parent)
        run_dirs = _discover_batch_run_dirs(parent)
        if not run_dirs:
            raise RuntimeError(
                f"No L4 run dirs under {parent} (need manifest.json + fold_0/best.pt)."
            )
        print(f"Batch: {len(run_dirs)} multigrid runs under {parent.name}")
        all_rows: list[dict] = []
        for run_dir in run_dirs:
            manifest = json.load(open(run_dir / "manifest.json"))
            cases = _test_cases_for_manifest(manifest)
            if not cases:
                print(f"  skip {run_dir.name}: no test or train cases in manifest")
                continue
            print(f"\n=== {run_dir.name} ===  ({len(cases)} test grid(s))")
            rows = []
            for case in cases:
                npz = _resolve_npz(case, data_path)
                rec = evaluate_on_test_grid(run_dir, npz, device)
                rows.append(rec)
            all_rows.extend(rows)
            if args.per_run_outputs:
                out_j = run_dir / "cross_grid_eval.json"
                out_c = run_dir / "cross_grid_eval.csv"
                json.dump(rows, open(out_j, "w"), indent=2)
                flat = [_flatten(r) for r in rows]
                fn = sorted({k for r in flat for k in r.keys()})
                with open(out_c, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fn)
                    w.writeheader()
                    w.writerows(flat)
                print(f"  wrote {out_j.name}, {out_c.name}")

        _print_table(all_rows)
        out_json = parent / f"{args.batch_out_prefix}.json"
        out_csv = parent / f"{args.batch_out_prefix}.csv"
        json.dump(all_rows, open(out_json, "w"), indent=2)
        flat = [_flatten(r) for r in all_rows]
        fieldnames = sorted({k for r in flat for k in r.keys()})
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat)
        print(f"\nSaved {out_json} and {out_csv}")
        return

    if not args.run or not args.test_cases:
        parser.error(
            "Single-run mode requires --run and at least one --test-cases. "
            "Or use --batch-runs-parent for all L4 runs."
        )

    run_dir = Path(args.run)
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    print(f"\n=== {run_dir.name} ===")
    rows = []
    for case in args.test_cases:
        npz = _resolve_npz(case, data_path)
        rec = evaluate_on_test_grid(run_dir, npz, device)
        rows.append(rec)

    _print_table(rows)

    out_json = run_dir / f"{args.out_prefix}.json"
    out_csv = run_dir / f"{args.out_prefix}.csv"
    json.dump(rows, open(out_json, "w"), indent=2)
    flat = [_flatten(r) for r in rows]
    fieldnames = sorted({k for r in flat for k in r.keys()})
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat)
    print(f"\nSaved {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
