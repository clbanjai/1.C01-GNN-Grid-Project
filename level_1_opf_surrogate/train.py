"""K-fold cross-validated training for the L1 OPF surrogate.

Run:
    python train.py --config config.yaml
    python train.py --config config.yaml --model mpnn --run-name case14_mpnn

Outputs (under runs/<run_name>/):
    fold_<k>/best.pt       trained weights from the best epoch in fold k
    fold_<k>/log.csv       per-epoch train/val losses and per-channel val MAE
    fold_<k>/stats.pt      normalization stats for this fold
    config.yaml            frozen copy of the config used
    summary.json           per-fold val metrics
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.model_selection import KFold
from torch_geometric.loader import DataLoader

from dataset import denormalize_y, load_scenarios, standardize
from models import build_model


# Index conventions for the 4 target channels.
V_IDX, TH_IDX, PG_IDX, QG_IDX = 0, 1, 2, 3


def pick_device(spec: str) -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConstraintPenalty:
    """L1 hinge penalty on denormalized predictions for (V, P_g, Q_g) bounds.

    Penalty per (scenario, slot, channel):
        max(0, lower - x) + max(0, x - upper)

    Three reductions, summed:
      - voltage:    averaged over (B * N)    -- bound applies at every bus
      - P_g, Q_g:   averaged over (B * n_gen) -- non-gen buses excluded so the
                                                 gen-slot signal is not diluted
                                                 by N - n_gen always-zero entries

    Why L1 and not squared:
      - squared collapses to ~0 once violations are small, so its gradient stops
        biting before the violation rate (which uses a small absolute tolerance)
        actually goes down
      - L1 has a constant gradient = lambda outside the bound, regardless of how
        small the violation gets, which keeps pushing the prediction inside

    Line-flow violations are intentionally NOT included at L1 -- computing
    |S_ij| from (V_mag, theta) requires the Y_bus matrix, deferred to L2/L3.
    """

    def __init__(self, meta: dict, device: torch.device):
        self.n_bus = meta["n_bus"]
        n_bus = self.n_bus
        gen_bus = meta["gen_bus"]

        self.v_min = torch.from_numpy(meta["v_min_pu"]).float().to(device)
        self.v_max = torch.from_numpy(meta["v_max_pu"]).float().to(device)

        pmin = np.zeros(n_bus, dtype=np.float32)
        pmax = np.zeros(n_bus, dtype=np.float32)
        qmin = np.zeros(n_bus, dtype=np.float32)
        qmax = np.zeros(n_bus, dtype=np.float32)
        pmin[gen_bus] = meta["gen_pmin_pu"]
        pmax[gen_bus] = meta["gen_pmax_pu"]
        qmin[gen_bus] = meta["gen_qmin_pu"]
        qmax[gen_bus] = meta["gen_qmax_pu"]
        self.pmin = torch.from_numpy(pmin).to(device)
        self.pmax = torch.from_numpy(pmax).to(device)
        self.qmin = torch.from_numpy(qmin).to(device)
        self.qmax = torch.from_numpy(qmax).to(device)
        self.has_gen = torch.from_numpy(meta["has_gen"]).float().to(device)
        self.n_gen = float(self.has_gen.sum().item()) or 1.0

    def __call__(self, pred_denorm: torch.Tensor) -> torch.Tensor:
        """`pred_denorm` is (B*N, 4) in pu. Returns scalar penalty."""
        B = pred_denorm.shape[0] // self.n_bus
        p = pred_denorm.view(B, self.n_bus, 4)
        v, pg, qg = p[..., 0], p[..., 2], p[..., 3]

        v_pen = (F.relu(self.v_min - v) + F.relu(v - self.v_max)).mean()

        pg_term = (F.relu(self.pmin - pg) + F.relu(pg - self.pmax)) * self.has_gen
        qg_term = (F.relu(self.qmin - qg) + F.relu(qg - self.qmax)) * self.has_gen
        pg_pen = pg_term.sum() / (B * self.n_gen)
        qg_pen = qg_term.sum() / (B * self.n_gen)

        return v_pen + pg_pen + qg_pen


def epoch_loop(
    model, loader, optimizer, device,
    stats, penalty, lambda_t: float, train: bool,
) -> tuple[float, float, float]:
    """One pass over the loader.

    Returns (total_loss, mse_part, hinge_part), each averaged per scenario.
    `total_loss = mse_part + lambda_t * hinge_part`.
    """
    model.train() if train else model.eval()
    total_loss = total_mse = total_hinge = 0.0
    n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)                            # standardized (B*N, 4)
            mse = F.mse_loss(pred, batch.y)
            if lambda_t > 0.0 and penalty is not None:
                pred_denorm = denormalize_y(pred, stats)
                hinge = penalty(pred_denorm)
                loss = mse + lambda_t * hinge
            else:
                hinge = torch.tensor(0.0, device=device)
                loss = mse
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            B = batch.num_graphs
            total_loss += loss.item() * B
            total_mse += mse.item() * B
            total_hinge += hinge.item() * B
            n += B
    denom = max(n, 1)
    return total_loss / denom, total_mse / denom, total_hinge / denom


def _r2(pred: torch.Tensor, true: torch.Tensor) -> float:
    """1 = perfect, 0 = mean-baseline, <0 = worse than constant predictor."""
    ss_res = ((pred - true) ** 2).sum()
    ss_tot = ((true - true.mean()) ** 2).sum()
    return float("nan") if ss_tot < 1e-12 else float(1.0 - ss_res / ss_tot)


def val_metrics(model, loader, stats, has_gen_mask, device) -> dict:
    """Per-channel MAE in original (unnormalized) units, on the val fold.

    P_g and Q_g MAE are computed only over gen buses (where has_gen=1) — the
    non-gen buses contribute trivial zero error and would deflate the metric.
    """
    model.eval()
    preds = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    trues = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = denormalize_y(model(batch), stats)
            true = denormalize_y(batch.y, stats)
            for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX):
                preds[c].append(pred[:, c].cpu())
                trues[c].append(true[:, c].cpu())

    out = {}
    for c, name in zip(
        (V_IDX, TH_IDX, PG_IDX, QG_IDX), ("V", "theta", "Pg", "Qg")
    ):
        p = torch.cat(preds[c])
        t = torch.cat(trues[c])
        if c in (PG_IDX, QG_IDX):
            # Tile has_gen to match the (B*N) flattened shape.
            B = p.shape[0] // has_gen_mask.shape[0]
            mask = has_gen_mask.repeat(B).bool()
            p, t = p[mask], t[mask]
        out[f"mae_{name}"] = float((p - t).abs().mean().item())
        out[f"r2_{name}"] = _r2(p, t)
    return out


def train_one_fold(fold, train_idx, val_idx, data_list, meta, cfg, device, out_dir):
    fold_dir = out_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    fold_t0 = time.time()

    fold_data = [d.clone() for d in data_list]
    stats = standardize(fold_data, train_idx.tolist())

    has_gen_mask = torch.from_numpy(meta["has_gen"]).float()  # (N,)

    train_loader = DataLoader(
        [fold_data[i] for i in train_idx], batch_size=cfg["batch_size"], shuffle=True
    )
    val_loader = DataLoader(
        [fold_data[i] for i in val_idx], batch_size=cfg["batch_size"]
    )

    model = build_model(cfg["model"], meta, cfg["hidden_dim"], cfg["num_layers"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    # Constraint hinge penalty (denormalized space). Disabled when lambda_max == 0.
    lambda_max = float(cfg.get("lambda_constraint", 0.0))
    warmup = int(cfg.get("constraint_warmup_epochs", 5))
    penalty = ConstraintPenalty(meta, device) if lambda_max > 0.0 else None

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    log_path = fold_dir / "log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch", "lambda",
                "train_loss", "train_mse", "train_hinge",
                "val_loss", "val_mse", "val_hinge",
                "mae_V", "mae_theta", "mae_Pg", "mae_Qg",
                "r2_V", "r2_theta", "r2_Pg", "r2_Qg",
                "secs",
            ]
        )

        last = {}
        for epoch in range(1, cfg["epochs"] + 1):
            # Linear ramp from 0 to lambda_max over the first `warmup` epochs.
            if penalty is None:
                lambda_t = 0.0
            elif warmup <= 0:
                lambda_t = lambda_max
            else:
                lambda_t = lambda_max * min(1.0, epoch / warmup)

            t0 = time.time()
            train_loss, train_mse, train_hinge = epoch_loop(
                model, train_loader, optimizer, device,
                stats, penalty, lambda_t, train=True,
            )
            val_loss, val_mse, val_hinge = epoch_loop(
                model, val_loader, None, device,
                stats, penalty, lambda_t, train=False,
            )
            m = val_metrics(model, val_loader, stats, has_gen_mask, device)
            dt = time.time() - t0
            writer.writerow(
                [
                    epoch, f"{lambda_t:.4f}",
                    train_loss, train_mse, train_hinge,
                    val_loss, val_mse, val_hinge,
                    m["mae_V"], m["mae_theta"], m["mae_Pg"], m["mae_Qg"],
                    m["r2_V"], m["r2_theta"], m["r2_Pg"], m["r2_Qg"],
                    f"{dt:.2f}",
                ]
            )
            f.flush()
            last = m

            # Early-stopping watches val MSE (the data-fit term), not the total
            # loss. With a ramping lambda the total moves for non-fit reasons.
            improved = val_mse < best_val - 1e-6
            if improved:
                best_val = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1

            if epoch % 5 == 0 or improved:
                hinge_str = (
                    f" hinge={val_hinge:.4f} (lam={lambda_t:.2f})"
                    if penalty is not None else ""
                )
                print(
                    f"  fold {fold} ep {epoch:03d}  "
                    f"train={train_loss:.4f} val_mse={val_mse:.4f}{hinge_str}  "
                    f"mae[V/th/Pg/Qg]={m['mae_V']:.4f}/{m['mae_theta']:.4f}/"
                    f"{m['mae_Pg']:.4f}/{m['mae_Qg']:.4f}  "
                    f"({dt:.1f}s)" + (" *" if improved else "")
                )
            if bad_epochs >= cfg["patience"]:
                print(f"  fold {fold} early stop at epoch {epoch}")
                break

    torch.save(best_state, fold_dir / "best.pt")
    torch.save({"stats": stats, "meta": _meta_to_save(meta)}, fold_dir / "stats.pt")

    fold_secs = time.time() - fold_t0
    return {
        "fold": fold,
        "best_val_loss": best_val,
        "train_secs": float(fold_secs),
        "epochs_run": int(epoch),
        **last,
    }


def _meta_to_save(meta: dict) -> dict:
    """Strip the (S,)-sized true_cost vector before pickling per-fold metadata.

    true_cost is reloaded fresh from the NPZ at evaluation time; carrying it
    in every fold's stats.pt would balloon disk usage on bigger datasets.
    """
    return {k: v for k, v in meta.items() if k != "true_cost"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model", default=None,
                        help="Override cfg['model']: linear | mlp | sage | mpnn")
    parser.add_argument("--case", default=None,
                        help="Override cfg['case_name'] (e.g. case14_pglearn).")
    parser.add_argument("--data-path", default=None,
                        help="Override cfg['data_path'] (NPZ folder).")
    parser.add_argument("--runs-root", default="runs",
                        help="Where to write run outputs (default: runs/).")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.model:
        cfg["model"] = args.model
    if args.case:
        cfg["case_name"] = args.case
    if args.data_path:
        cfg["data_path"] = args.data_path

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    device = pick_device(cfg["device"])
    npz = Path(cfg["data_path"]) / f"{cfg['case_name']}_opf.npz"
    print(f"Loading {npz} ...")
    data_list, meta = load_scenarios(npz)
    print(
        f"  {meta['n_scenarios']} scenarios | {meta['n_bus']} buses | "
        f"{meta['n_gen']} gens | "
        f"node feats={meta['n_node_features']} edge feats={meta['n_edge_features']}"
    )

    run_name = args.run_name or f"{cfg['case_name']}_{cfg['model']}"
    out_dir = Path(args.runs_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out_dir / "config.yaml", "w"))

    kf = KFold(n_splits=cfg["k_folds"], shuffle=True, random_state=cfg["seed"])
    indices = np.arange(meta["n_scenarios"])
    summary = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"\n=== fold {fold} | model={cfg['model']} | device={device} ===")
        result = train_one_fold(fold, train_idx, val_idx, data_list, meta, cfg, device, out_dir)
        summary.append(result)

    # Make any numpy floats JSON-serializable
    summary_clean = [{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                      for k, v in r.items()} for r in summary]
    total_train_secs = float(sum(r["train_secs"] for r in summary_clean))
    json.dump(
        {"folds": summary_clean, "train_secs_total": total_train_secs},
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
    avg = {k: float(np.mean([r[k] for r in summary]))
           for k in ("mae_V", "mae_theta", "mae_Pg", "mae_Qg")}
    print(
        f"  {'avg':<6}{'':>11}"
        f"{avg['mae_V']:>9.4f}{avg['mae_theta']:>9.4f}"
        f"{avg['mae_Pg']:>9.4f}{avg['mae_Qg']:>9.4f}"
    )
    print(f"\nTotal training wall-clock: {total_train_secs:.1f}s "
          f"({total_train_secs / max(len(summary), 1):.1f}s avg per fold)")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
