"""Multi-grid training driver for Level 4 cross-grid generalization.

Implements three training/eval strategies (see README.md):

    1. Specialist (zero-shot): train on one grid, test on others.
    2. Leave-one-out: train on K-1 grids, hold out one for test.
    3. Joint: train on all grids (in-distribution val via stratified K-fold).

Fairness invariant: every model sees at most `--total-budget` training
scenarios (default 50,000), split evenly across `--train-cases`.

Constraint hinge (L1 train.py) is forced off here: `ConstraintPenalty` assumes
one fixed n_bus per batch; multi-grid batches mix graph sizes.

Models: use size-invariant `mpnn` or `sage` only (not linear / mlp / owerko).

Run locally:
    cd "level 4 - cross-grid"
    python train_multigrid.py --train-cases case14_pglearn case30_pglearn \\
        --test-cases case118_pglearn --model mpnn --total-budget 50000 \\
        --run-name loo_holdout_case118

Modal: `cloud/modal_app.py::train_multigrid_one` (runs this file from /code4).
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
from sklearn.model_selection import StratifiedKFold
from torch_geometric.loader import DataLoader

from dataset import denormalize_y
from dataset_multi import load_multi_grid_scenarios, standardize_pooled
from models import build_model
from train import V_IDX, TH_IDX, PG_IDX, QG_IDX, _r2, epoch_loop, pick_device


def _default_l1_config(name: str = "config.yaml") -> str:
    return str(
        Path(__file__).resolve().parent.parent / "level 1 - opf surrogate" / name
    )


def val_metrics_multi(model, loader, stats, device) -> dict:
    model.eval()
    preds = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    trues = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    has_gen_all: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = denormalize_y(model(batch), stats)
            true = denormalize_y(batch.y, stats)
            for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX):
                preds[c].append(pred[:, c].cpu())
                trues[c].append(true[:, c].cpu())
            has_gen_all.append(batch.has_gen.cpu())

    has_gen_cat = torch.cat(has_gen_all).bool()

    out = {}
    for c, name in zip(
        (V_IDX, TH_IDX, PG_IDX, QG_IDX), ("V", "theta", "Pg", "Qg")
    ):
        p = torch.cat(preds[c])
        t = torch.cat(trues[c])
        if c in (PG_IDX, QG_IDX):
            p, t = p[has_gen_cat], t[has_gen_cat]
        out[f"mae_{name}"] = float((p - t).abs().mean().item())
        out[f"r2_{name}"] = _r2(p, t)
    return out


def train_one_fold(
    fold, train_idx, val_idx, data_list, multi_meta,
    cfg, device, out_dir,
) -> dict:
    fold_dir = out_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    fold_t0 = time.time()

    fold_data = [d.clone() for d in data_list]
    stats = standardize_pooled(fold_data, train_idx.tolist())

    train_loader = DataLoader(
        [fold_data[i] for i in train_idx],
        batch_size=cfg["batch_size"], shuffle=True,
    )
    val_loader = DataLoader(
        [fold_data[i] for i in val_idx],
        batch_size=cfg["batch_size"],
    )

    if cfg["model"] in {"linear", "mlp", "owerko", "global_gnn"}:
        raise ValueError(
            f"Model '{cfg['model']}' is size-tied (one n_bus per checkpoint). "
            f"Multi-grid runs require a size-invariant model: "
            f"choose 'mpnn' or 'sage'."
        )
    placeholder_meta = next(iter(multi_meta["per_grid"].values()))
    model = build_model(
        cfg["model"], placeholder_meta, cfg["hidden_dim"], cfg["num_layers"]
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    log_path = fold_dir / "log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "train_mse", "val_loss", "val_mse",
            "mae_V", "mae_theta", "mae_Pg", "mae_Qg",
            "r2_V", "r2_theta", "r2_Pg", "r2_Qg", "secs",
        ])

        last = {}
        for epoch in range(1, cfg["epochs"] + 1):
            t0 = time.time()
            train_loss, train_mse, _ = epoch_loop(
                model, train_loader, optimizer, device,
                stats, penalty=None, lambda_t=0.0, train=True,
            )
            val_loss, val_mse, _ = epoch_loop(
                model, val_loader, None, device,
                stats, penalty=None, lambda_t=0.0, train=False,
            )
            m = val_metrics_multi(model, val_loader, stats, device)
            dt = time.time() - t0
            writer.writerow([
                epoch, train_loss, train_mse, val_loss, val_mse,
                m["mae_V"], m["mae_theta"], m["mae_Pg"], m["mae_Qg"],
                m["r2_V"], m["r2_theta"], m["r2_Pg"], m["r2_Qg"],
                f"{dt:.2f}",
            ])
            f.flush()
            last = m

            improved = val_mse < best_val - 1e-6
            if improved:
                best_val = val_mse
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
                bad_epochs = 0
            else:
                bad_epochs += 1

            if epoch % 5 == 0 or improved:
                print(
                    f"  fold {fold} ep {epoch:03d}  "
                    f"train={train_loss:.4f} val_mse={val_mse:.4f}  "
                    f"mae[V/th/Pg/Qg]={m['mae_V']:.4f}/{m['mae_theta']:.4f}/"
                    f"{m['mae_Pg']:.4f}/{m['mae_Qg']:.4f}  "
                    f"({dt:.1f}s)" + (" *" if improved else "")
                )
            if bad_epochs >= cfg["patience"]:
                print(f"  fold {fold} early stop at epoch {epoch}")
                break

    torch.save(best_state, fold_dir / "best.pt")
    stats_payload = {
        "stats": stats,
        "per_grid_meta": {
            k: {kk: vv for kk, vv in v.items() if kk != "true_cost"}
            for k, v in multi_meta["per_grid"].items()
        },
        "train_grid_names": multi_meta["grid_names"],
        "model": cfg["model"],
        "hidden_dim": cfg["hidden_dim"],
        "num_layers": cfg["num_layers"],
    }
    torch.save(stats_payload, fold_dir / "stats.pt")

    fold_secs = time.time() - fold_t0
    return {
        "fold": fold,
        "best_val_loss": float(best_val),
        "train_secs": float(fold_secs),
        "epochs_run": int(epoch),
        **last,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=_default_l1_config("config.yaml"))
    parser.add_argument("--run-name", required=True,
                        help="Output dir under runs-root.")
    parser.add_argument("--train-cases", nargs="+", required=True,
                        help="Cases used for training (e.g. case14_pglearn).")
    parser.add_argument("--test-cases", nargs="*", default=[],
                        help="Recorded in manifest; use evaluate_cross_grid.py "
                             "for metrics if not run via Modal.")
    parser.add_argument("--model", default="mpnn",
                        help="mpnn or sage (size-invariant only).")
    parser.add_argument("--total-budget", type=int, default=50_000,
                        help="Total scenarios across all train cases.")
    parser.add_argument("--data-path", default=None,
                        help="Override cfg['data_path'].")
    parser.add_argument("--runs-root", default="runs",
                        help="Where to write run outputs.")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override cfg['epochs'].")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cfg["model"] = args.model
    if args.data_path:
        cfg["data_path"] = args.data_path
    if args.epochs:
        cfg["epochs"] = args.epochs
    cfg["lambda_constraint"] = 0.0

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    device = pick_device(cfg["device"])
    data_root = Path(cfg["data_path"])
    npz_paths = []
    for case in args.train_cases:
        for suffix in ("_pglearn_opf.npz", "_opf.npz"):
            candidate = data_root / f"{case}{suffix}"
            if candidate.exists():
                npz_paths.append(candidate)
                break
        else:
            raise FileNotFoundError(
                f"No NPZ found for {case} under {data_root}"
            )

    print(f"\nLoading {len(npz_paths)} grids with budget={args.total_budget}")
    data_list, multi_meta = load_multi_grid_scenarios(
        npz_paths, total_budget=args.total_budget, seed=cfg["seed"]
    )
    n_total = multi_meta["n_scenarios"]
    print(f"  total scenarios kept: {n_total}")

    out_dir = Path(args.runs_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out_dir / "config.yaml", "w"))
    json.dump(
        {
            "train_cases": args.train_cases,
            "test_cases": args.test_cases,
            "scenarios_per_grid": multi_meta["scenarios_per_grid"],
            "total_budget": args.total_budget,
            "model": cfg["model"],
        },
        open(out_dir / "manifest.json", "w"), indent=2,
    )

    skf = StratifiedKFold(
        n_splits=cfg["k_folds"], shuffle=True, random_state=cfg["seed"]
    )
    grid_ids = multi_meta["grid_id_of"]
    summary = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(n_total), grid_ids)):
        print(f"\n=== fold {fold} | model={cfg['model']} | "
              f"train={len(train_idx)} val={len(val_idx)} | "
              f"device={device} ===")
        result = train_one_fold(
            fold, train_idx, val_idx, data_list, multi_meta,
            cfg, device, out_dir,
        )
        summary.append(result)

    summary_clean = [
        {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
         for k, v in r.items()} for r in summary
    ]
    total_train_secs = float(sum(r["train_secs"] for r in summary_clean))
    json.dump(
        {
            "folds": summary_clean,
            "train_secs_total": total_train_secs,
            "train_cases": args.train_cases,
            "test_cases": args.test_cases,
            "model": cfg["model"],
            "total_budget": args.total_budget,
        },
        open(out_dir / "summary.json", "w"), indent=2,
    )

    print("\nFold summary (MAE in original units; non-gen buses excluded for Pg/Qg):")
    print(
        f"  {'fold':<6}{'val_loss':>11}"
        f"{'mae_V':>9}{'mae_th':>9}{'mae_Pg':>9}{'mae_Qg':>9}"
    )
    for r in summary:
        print(
            f"  {r['fold']:<6}{r['best_val_loss']:>11.4f}"
            f"{r['mae_V']:>9.4f}{r['mae_theta']:>9.4f}"
            f"{r['mae_Pg']:>9.4f}{r['mae_Qg']:>9.4f}"
        )
    avg = {
        k: float(np.mean([r[k] for r in summary]))
        for k in ("best_val_loss", "mae_V", "mae_theta", "mae_Pg", "mae_Qg")
    }
    print(
        f"  {'avg':<6}{avg['best_val_loss']:>11.4f}"
        f"{avg['mae_V']:>9.4f}{avg['mae_theta']:>9.4f}"
        f"{avg['mae_Pg']:>9.4f}{avg['mae_Qg']:>9.4f}"
    )


if __name__ == "__main__":
    main()
