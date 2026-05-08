"""Multi-grid PyG dataset loader for cross-grid generalization (Level 4).

Loads scenarios from multiple cases into ONE big list[Data], with optional
random subsampling so the total scenario count stays under a fixed budget
(this keeps fair comparisons against single-grid specialists with the same
total training budget). Each Data object retains its own (n_bus, n_edges,
edge_index, edge_attr) so PyG's DataLoader produces a disjoint-union batch
that size-invariant GNNs (MPNN, SAGE) handle natively.

Standardization is POOLED across all grids: features are already in per-unit
so the distributions overlap heavily, and pooled stats let the model see one
consistent normalization regime.

Per-grid metadata is preserved in `meta["per_grid"][case]` so the cross-grid
evaluator can compute optimality gap, constraint violations etc. against
*the test grid's* limits and costs.

Run (from this directory):
    python train_multigrid.py --help
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

import _l1_path  # noqa: F401
from dataset import load_scenarios


def load_multi_grid_scenarios(
    npz_paths: list[Path],
    total_budget: int | None = None,
    n_per_grid: list[int] | None = None,
    seed: int = 0,
) -> tuple[list[Data], dict]:
    """Load + concatenate scenarios from multiple grids.

    Args:
        npz_paths: per-grid NPZ files (e.g. data/case14_pglearn_opf.npz, ...).
        total_budget: max total scenarios across all grids; auto-divided
                      equally per grid (with remainder absorbed by first grid).
                      If None, uses every scenario from every grid.
        n_per_grid: explicit per-grid subsample counts; overrides total_budget.
        seed: RNG seed for the per-grid subsampling.

    Returns:
        data_list: list of PyG Data objects, each tagged with .grid_id (long).
        meta: dict with
            n_node_features, n_edge_features, n_outputs   -- must match across grids
            n_scenarios          -- total kept
            scenarios_per_grid   -- dict[case, int]
            grid_names           -- list[case]
            grid_id_of           -- (n_scenarios,) int array
            per_grid             -- dict[case, single-grid meta dict]
    """
    if n_per_grid is not None and len(n_per_grid) != len(npz_paths):
        raise ValueError("n_per_grid must have one entry per NPZ.")

    rng = np.random.default_rng(seed)

    grid_metas: dict[str, dict] = {}
    grid_names: list[str] = []
    data_list: list[Data] = []
    grid_id_of: list[int] = []
    scenarios_per_grid: dict[str, int] = {}
    n_node_features = None
    n_edge_features = None
    n_outputs = None

    if n_per_grid is None and total_budget is not None:
        per = total_budget // len(npz_paths)
        remainder = total_budget - per * len(npz_paths)
        n_per_grid = [per + (remainder if i == 0 else 0)
                      for i in range(len(npz_paths))]

    for grid_idx, npz_path in enumerate(npz_paths):
        case = Path(npz_path).stem.replace("_opf", "")
        per_data_list, per_meta = load_scenarios(npz_path)
        n_avail = len(per_data_list)

        if n_node_features is None:
            n_node_features = per_meta["n_node_features"]
            n_edge_features = per_meta["n_edge_features"]
            n_outputs = per_meta["n_outputs"]
        else:
            schema_now = (per_meta["n_node_features"],
                          per_meta["n_edge_features"],
                          per_meta["n_outputs"])
            schema_ref = (n_node_features, n_edge_features, n_outputs)
            if schema_now != schema_ref:
                raise ValueError(
                    f"Schema mismatch on {case}: "
                    f"(node,edge,out)={schema_now} vs prior {schema_ref}"
                )

        if n_per_grid is not None:
            n_take = min(int(n_per_grid[grid_idx]), n_avail)
        else:
            n_take = n_avail
        if n_take < n_avail:
            keep = rng.choice(n_avail, size=n_take, replace=False)
            keep.sort()
            per_data_list = [per_data_list[int(i)] for i in keep]
            per_meta = _slice_per_grid_meta(per_meta, keep)

        scenarios_per_grid[case] = n_take
        grid_names.append(case)
        grid_metas[case] = per_meta

        has_gen_t = torch.from_numpy(per_meta["has_gen"]).float()
        for d in per_data_list:
            d.grid_id = torch.tensor([grid_idx], dtype=torch.long)
            d.has_gen = has_gen_t.clone()
        data_list.extend(per_data_list)
        grid_id_of.extend([grid_idx] * n_take)
        print(f"  loaded {case}: {n_take}/{n_avail} scenarios, "
              f"n_bus={per_meta['n_bus']}, n_gen={per_meta['n_gen']}")

    meta = {
        "n_node_features": int(n_node_features),
        "n_edge_features": int(n_edge_features),
        "n_outputs": int(n_outputs),
        "n_scenarios": int(len(data_list)),
        "scenarios_per_grid": scenarios_per_grid,
        "grid_names": grid_names,
        "grid_id_of": np.asarray(grid_id_of, dtype=np.int32),
        "per_grid": grid_metas,
    }
    return data_list, meta


def _slice_per_grid_meta(per_meta: dict, keep: np.ndarray) -> dict:
    """Slice the (n_scenarios,)-shaped fields in a per-grid meta dict."""
    out = dict(per_meta)
    if "true_cost" in out and isinstance(out["true_cost"], np.ndarray):
        out["true_cost"] = out["true_cost"][keep]
    out["n_scenarios"] = int(len(keep))
    return out


def standardize_pooled(
    data_list: list[Data], train_idx: list[int]
) -> dict:
    """Pooled standardization across all training scenarios from all grids.

    Same standardization columns as L1's single-grid `standardize`: leave the
    bus-type one-hot (cols 0..2) and has_gen indicator (col 3) alone; z-score
    everything else.

    Modifies data_list in place; returns the stats dict for inference reuse.
    """
    standardize_cols = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13)

    xs: list[torch.Tensor] = [data_list[i].x for i in train_idx]
    ys: list[torch.Tensor] = [data_list[i].y for i in train_idx]

    x_concat = torch.cat(xs, dim=0)
    y_concat = torch.cat(ys, dim=0)

    n_feat = x_concat.shape[-1]
    x_mean = torch.zeros(n_feat)
    x_std = torch.ones(n_feat)
    for c in standardize_cols:
        flat = x_concat[..., c].flatten()
        x_mean[c] = flat.mean()
        s = flat.std()
        x_std[c] = s if s > 1e-8 else 1.0

    y_mean = y_concat.reshape(-1, y_concat.shape[-1]).mean(dim=0)
    y_std = y_concat.reshape(-1, y_concat.shape[-1]).std(dim=0).clamp_min(1e-8)

    for d in data_list:
        d.x = (d.x - x_mean) / x_std
        d.y = (d.y - y_mean) / y_std

    return {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}


def standardize_one_grid_with_stats(
    data_list: list[Data], stats: dict
) -> None:
    """Apply pre-fitted training stats to a fresh (held-out grid) data list."""
    for d in data_list:
        d.x = (d.x - stats["x_mean"]) / stats["x_std"]
        d.y = (d.y - stats["y_mean"]) / stats["y_std"]
