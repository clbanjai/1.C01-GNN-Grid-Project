"""Predict the COMPETITIVE dispatch using the L1 GNN as a counterfactual.

For every scenario in the strategic NPZ (output of generate_strategic.py), run
the L1 surrogate forward to get its prediction of (V, theta, P_g, Q_g) under
TRUTHFUL bidding. The L1 GNN was trained on PGLearn's truthful-cost data, so
its prediction here = "what the dispatch would have been if no one marked up".

The L3 detector then consumes the residual
    r[s, g] = p_g_obs_pu[s, g] - p_g_pred_pu[s, g]
i.e. how much more (or less) each generator produced compared to what the
counterfactual model expected.

Important subtlety:
  - generate_strategic.py only re-solves a SUBSET (n=5000 typically) of the
    50k PGLearn scenarios. The original L0 arrays (p_d_pu, gen_cost_*, etc.)
    are preserved verbatim, full-length. We must SLICE to scenario_idx so
    pred and obs are row-aligned.

Output schema (NPZ):
  - scenario_idx     (S_eval,)        indices into the original L0 NPZ;
                                       matches strategic NPZ's scenario_idx
  - v_pred_pu        (S_eval, N)      counterfactual |V| at every bus
  - theta_pred_rad   (S_eval, N)      counterfactual angle at every bus
  - p_g_pred_pu      (S_eval, G)      counterfactual P_g per generator
  - q_g_pred_pu      (S_eval, G)      counterfactual Q_g per generator
  - l1_model         scalar str       which L1 architecture produced this
  - l1_fold          scalar int       which fold's checkpoint was used
  - ms_per_scenario  scalar float     batched-inference wall-clock per scn

Run:
    python predict_counterfactual.py --case case14
    python predict_counterfactual.py --case case118 --model owerko --fold 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader

# Re-use L1's data-loading + model construction code so the feature schema is
# guaranteed identical to what the GNN was trained on.
_L1_DIR = Path(__file__).resolve().parent.parent / "level_1_opf_surrogate"
sys.path.insert(0, str(_L1_DIR))
from dataset import denormalize_y, load_scenarios  # noqa: E402
from models import build_model  # noqa: E402


V_IDX, TH_IDX, PG_IDX, QG_IDX = 0, 1, 2, 3


def pick_device(spec: str) -> torch.device:
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="case14",
                        help="Bare case name; expects strategic NPZ at "
                             "<data-path>/<case>_strategic_a2.npz.")
    parser.add_argument("--model", default="owerko",
                        help="L1 architecture used for the counterfactual. "
                             "owerko is the strongest single-grid model.")
    parser.add_argument("--fold", type=int, default=0,
                        help="Which fold's checkpoint to load. Single fold "
                             "is fine here -- the strategic scenarios were "
                             "subsampled randomly so any fold's CV was over "
                             "the full distribution.")
    parser.add_argument("--data-path", default="data",
                        help="Folder with <case>_strategic_a2.npz. Use the "
                             "Modal download dir if you didn't pass --target "
                             "to download_strategic.")
    parser.add_argument("--runs-root", default=None,
                        help="L1 runs root. Default: project's runs_cloud/runs.")
    parser.add_argument("--run-name", default=None,
                        help="L1 run subdir. Default: <case>_pglearn_<model>.")
    parser.add_argument("--out", default=None,
                        help="Output NPZ. Default: <data-path>/<case>_counterfactual.npz")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    if args.runs_root is None:
        runs_root = _L1_DIR / "runs_cloud" / "runs"
    else:
        runs_root = Path(args.runs_root)
    run_name = args.run_name or f"{args.case}_pglearn_{args.model}"
    run_dir = runs_root / run_name
    if not run_dir.exists():
        raise SystemExit(f"L1 run dir not found: {run_dir}")

    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        raise SystemExit(f"L1 config.yaml not found at {cfg_path}")
    cfg = yaml.safe_load(open(cfg_path))

    fold_dir = run_dir / f"fold_{args.fold}"
    ckpt_path = fold_dir / "best.pt"
    stats_path = fold_dir / "stats.pt"
    if not ckpt_path.exists() or not stats_path.exists():
        raise SystemExit(
            f"Missing fold {args.fold} artifacts under {fold_dir}. "
            f"Expected best.pt and stats.pt."
        )

    strategic_npz = data_path / f"{args.case}_strategic_a2.npz"
    if not strategic_npz.exists():
        raise SystemExit(
            f"Strategic NPZ not found: {strategic_npz}. "
            f"Run generate_strategic.py first (or modal download_strategic)."
        )

    print(f"L1 run:       {run_dir}")
    print(f"L1 ckpt:      {ckpt_path.name}, stats: {stats_path.name}")
    print(f"Strategic:    {strategic_npz}")

    # ---- Load L0/strategic arrays as PyG dataset
    print(f"\nBuilding PyG dataset from L0 keys in {strategic_npz.name} ...")
    data_list_full, meta = load_scenarios(strategic_npz)

    # Slice down to the subsampled scenarios that have observed dispatch
    sd = np.load(strategic_npz)
    scenario_idx = sd["scenario_idx"].astype(int)  # (S_eval,)
    print(f"  L0 had {len(data_list_full)} scenarios; "
          f"strategic NPZ subsampled {len(scenario_idx)} of them.")
    data_list = [data_list_full[int(i)] for i in scenario_idx]
    n_eval = len(data_list)
    n_bus = meta["n_bus"]
    n_gen = meta["n_gen"]

    # Verify schema marker (will be missing on legacy A2 outputs; that's ok)
    if "strategy_model" in sd.files:
        print(f"  strategy_model: {str(sd['strategy_model'])}")

    # ---- Apply the L1 fold's normalization stats
    print(f"\nLoading normalization stats (CPU) ...")
    bundle = torch.load(stats_path, map_location="cpu", weights_only=False)
    stats = bundle["stats"]
    x_mean, x_std = stats["x_mean"], stats["x_std"]
    for d in data_list:
        d.x = (d.x - x_mean) / x_std

    # ---- Build model and load checkpoint
    device = pick_device(args.device)
    print(f"\nBuilding model {cfg['model']} on {device} ...")
    model = build_model(cfg["model"], meta, cfg["hidden_dim"], cfg["num_layers"]).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    model.eval()

    loader = DataLoader(data_list, batch_size=args.batch_size)

    # ---- Inference
    print(f"\nRunning inference on {n_eval} scenarios (batch={args.batch_size}) ...")
    pred_chunks = {V_IDX: [], TH_IDX: [], PG_IDX: [], QG_IDX: []}
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = denormalize_y(model(batch), stats)
            for c in (V_IDX, TH_IDX, PG_IDX, QG_IDX):
                pred_chunks[c].append(pred[:, c].cpu().numpy())
    elapsed = time.time() - t0
    ms_per = 1000.0 * elapsed / max(n_eval, 1)
    print(f"  Inference: {elapsed:.2f}s total ({ms_per:.2f} ms/scenario)")

    # ---- Reshape (sum-of-batches, N) flat -> (S_eval, N)
    flat_to_2d = lambda flat: np.concatenate(flat).reshape(n_eval, n_bus)
    v_pred = flat_to_2d(pred_chunks[V_IDX])
    th_pred = flat_to_2d(pred_chunks[TH_IDX])
    pg_pred_bus = flat_to_2d(pred_chunks[PG_IDX])
    qg_pred_bus = flat_to_2d(pred_chunks[QG_IDX])

    # Reduce to per-generator ordering so dimensions match p_g_obs_pu
    gen_bus = meta["gen_bus"]
    p_g_pred_pu = pg_pred_bus[:, gen_bus].astype(np.float32)
    q_g_pred_pu = qg_pred_bus[:, gen_bus].astype(np.float32)

    # ---- Save
    out_path = Path(args.out) if args.out else (
        data_path / f"{args.case}_counterfactual.npz"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        scenario_idx=scenario_idx.astype(np.int32),
        v_pred_pu=v_pred.astype(np.float32),
        theta_pred_rad=th_pred.astype(np.float32),
        p_g_pred_pu=p_g_pred_pu,
        q_g_pred_pu=q_g_pred_pu,
        l1_model=np.array(args.model),
        l1_fold=np.int32(args.fold),
        ms_per_scenario=np.float32(ms_per),
    )
    print(f"\nSaved {out_path}")
    print(f"  shapes: V_pred={v_pred.shape}, theta_pred={th_pred.shape}, "
          f"P_g_pred={p_g_pred_pu.shape}  (n_bus={n_bus}, n_gen={n_gen})")


if __name__ == "__main__":
    main()
