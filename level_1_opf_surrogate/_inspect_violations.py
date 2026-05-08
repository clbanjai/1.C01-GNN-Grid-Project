"""One-shot diagnostic: split the P_g violation rate by generator type.

Loads the trained smoke run, runs inference on the val folds, and breaks down
the violation rate as:
  - condensers (P_min == P_max == 0): any non-zero prediction is a "violation"
  - real generators (P_min < P_max): a real bound miss

Run from `level_1_opf_surrogate/`:
    python _inspect_violations.py
"""

from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.model_selection import KFold
from torch_geometric.loader import DataLoader

from dataset import denormalize_y, load_scenarios
from models import build_model

RUN_DIR = Path("runs/case14_smoke_mpnn")
TOL = 1e-3
PG_IDX = 2

cfg = yaml.safe_load(open(RUN_DIR / "config.yaml"))
npz = Path(cfg["data_path"]) / f"{cfg['case_name']}_opf.npz"
data_list, meta = load_scenarios(npz)

n_bus = meta["n_bus"]
gen_bus = meta["gen_bus"]
pmin = meta["gen_pmin_pu"]
pmax = meta["gen_pmax_pu"]

print(f"\n{cfg['case_name']}: {len(gen_bus)} generators")
print(f"  {'gen':>4} {'bus':>4} {'P_min':>9} {'P_max':>9} {'type':>12}")
is_cond = np.isclose(pmin, pmax, atol=1e-6)
for g, (b, lo, hi, c) in enumerate(zip(gen_bus, pmin, pmax, is_cond)):
    label = "condenser" if c else "real"
    print(f"  {g:>4} {int(b):>4} {lo:>9.4f} {hi:>9.4f} {label:>12}")

# Now run inference and split rates by generator type.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
kf = KFold(n_splits=cfg["k_folds"], shuffle=True, random_state=cfg["seed"])
indices = np.arange(meta["n_scenarios"])

pred_chunks = []
val_idx_pool = []
for fold, (_, val_idx) in enumerate(kf.split(indices)):
    fold_dir = RUN_DIR / f"fold_{fold}"
    if not (fold_dir / "best.pt").exists():
        continue
    bundle = torch.load(fold_dir / "stats.pt", map_location=device, weights_only=False)
    stats = bundle["stats"]
    fold_data = [d.clone() for d in data_list]
    for d in fold_data:
        d.x = (d.x - stats["x_mean"]) / stats["x_std"]
        d.y = (d.y - stats["y_mean"]) / stats["y_std"]
    loader = DataLoader([fold_data[i] for i in val_idx], batch_size=cfg["batch_size"])
    model = build_model(cfg["model"], meta, cfg["hidden_dim"], cfg["num_layers"]).to(device)
    model.load_state_dict(torch.load(fold_dir / "best.pt", map_location=device, weights_only=False))
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = denormalize_y(model(batch), stats)
            pred_chunks.append(pred[:, PG_IDX].cpu().numpy())
    val_idx_pool.append(val_idx)

n_eval = sum(len(v) for v in val_idx_pool)
pg_pred = np.concatenate(pred_chunks).reshape(n_eval, n_bus)[:, gen_bus]   # (S, G)

over = np.maximum(pg_pred - pmax[None], 0.0)
under = np.maximum(pmin[None] - pg_pred, 0.0)
viol_mag = over + under                                # (S, G)
viol_mask = viol_mag > TOL                             # (S, G)

print(f"\nP_g violation breakdown over {n_eval} eval scenarios:")
print(f"  {'group':>20} {'slots':>10} {'rate':>9} {'mean_mag(pu)':>14} {'max(pu)':>10}")
for label, mask in [("ALL gens", np.ones_like(is_cond, bool)),
                    ("condensers", is_cond),
                    ("real gens", ~is_cond)]:
    if not mask.any():
        continue
    sub_mask = viol_mask[:, mask]
    sub_mag = viol_mag[:, mask]
    n_slots = sub_mask.size
    n_v = int(sub_mask.sum())
    rate = n_v / max(n_slots, 1)
    mean_mag = float(sub_mag[sub_mask].mean()) if n_v else 0.0
    print(f"  {label:>20} {n_slots:>10} {rate:>9.2%} {mean_mag:>14.4f} {sub_mag.max():>10.4f}")
