"""Wrap the L0-generated AC OPF scenarios as a PyG dataset.

L0 writes one NPZ per grid with per-grid static metadata + per-scenario arrays
(see `level_0_infrastructure/README.md` for the full schema). This module
translates that into a list of `torch_geometric.data.Data` objects with
per-bus features and per-bus 4-channel targets.

Per-bus feature layout (14 dims):
    [0..2]   bus type one-hot (slack, PV, PQ)        - static
    [3]      has_gen (1.0 if any gen at this bus)    - static
    [4]      cost_c2 (0 if no gen)                   - static
    [5]      cost_c1                                  - static
    [6..7]   gen P_min, P_max (0 if no gen)          - static
    [8..9]   gen Q_min, Q_max                         - static
    [10..11] bus V_min, V_max                         - static
    [12]     P_d_pu (per-bus aggregated demand)      - varies
    [13]     Q_d_pu (per-bus aggregated demand)      - varies

Per-edge feature layout (4 dims):
    [0..2]   r, x, b in pu                            - static
    [3]      S_max in pu (line apparent-power rating) - static

Per-bus target layout (4 dims):
    [0]      V_mag_pu     (all buses)
    [1]      theta_rad    (all buses)
    [2]      P_g_pu       (only meaningful at gen buses; 0 elsewhere)
    [3]      Q_g_pu       (only meaningful at gen buses; 0 elsewhere)

Loads everything into memory; case14 with 5k scenarios is tiny. For larger
cases later, swap to a lazy `Dataset` subclass without changing the public API.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data


# Indices of feature columns to standardize (the others are 0/1 indicators).
_X_STANDARDIZE_COLS = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13)


def load_scenarios(npz_path: str | Path) -> tuple[list[Data], dict]:
    """Return (list of PyG Data objects, metadata dict).

    Each Data object has:
        x:          (N, 14)   per-bus features
        edge_index: (2, 2E)
        edge_attr:  (2E, 4)   per directed edge
        y:          (N, 4)    per-bus targets (V_mag, theta, P_g, Q_g)

    The metadata dict carries every per-grid static array plus the
    per-scenario solver-optimal cost vector (used by evaluate.py for the
    optimality-gap metric).
    """
    blob = np.load(npz_path)

    # Per-grid static
    bus_types = blob["bus_types"].astype(np.int64)            # (N,)
    edge_index = torch.from_numpy(blob["edge_index"]).long()  # (2, 2E)
    edge_rxb = blob["edge_attr"].astype(np.float32)           # (2E, 3)
    edge_smax = blob["edge_smax_pu"].astype(np.float32)       # (2E,)
    edge_attr = torch.from_numpy(
        np.concatenate([edge_rxb, edge_smax[:, None]], axis=1)
    ).float()                                                  # (2E, 4)

    v_min = blob["v_min_pu"].astype(np.float32)               # (N,)
    v_max = blob["v_max_pu"].astype(np.float32)               # (N,)

    gen_bus = blob["gen_bus"].astype(np.int64)                # (G,)
    gen_pmin = blob["gen_pmin_pu"].astype(np.float32)
    gen_pmax = blob["gen_pmax_pu"].astype(np.float32)
    gen_qmin = blob["gen_qmin_pu"].astype(np.float32)
    gen_qmax = blob["gen_qmax_pu"].astype(np.float32)
    gen_c2 = blob["gen_cost_c2"].astype(np.float32)
    gen_c1 = blob["gen_cost_c1"].astype(np.float32)
    gen_c0 = blob["gen_cost_c0"].astype(np.float32)
    base_mva = float(blob["base_mva"])

    load_bus = blob["load_bus"].astype(np.int64)              # (L,)

    # Per-scenario varying
    p_d_load = blob["p_d_pu"].astype(np.float32)              # (S, L)
    q_d_load = blob["q_d_pu"].astype(np.float32)
    p_g = blob["p_g_pu"].astype(np.float32)                   # (S, G)
    q_g = blob["q_g_pu"].astype(np.float32)
    v_mag = blob["v_mag_pu"].astype(np.float32)               # (S, N)
    theta = blob["theta_rad"].astype(np.float32)
    cost_true = blob["cost"].astype(np.float32)               # (S,)

    S, N = v_mag.shape
    G = gen_bus.shape[0]

    # Project per-generator static fields onto a per-bus tensor (zero where no gen)
    has_gen = np.zeros(N, dtype=np.float32)
    bus_pmin = np.zeros(N, dtype=np.float32)
    bus_pmax = np.zeros(N, dtype=np.float32)
    bus_qmin = np.zeros(N, dtype=np.float32)
    bus_qmax = np.zeros(N, dtype=np.float32)
    bus_c2 = np.zeros(N, dtype=np.float32)
    bus_c1 = np.zeros(N, dtype=np.float32)
    bus_c0 = np.zeros(N, dtype=np.float32)
    for g in range(G):
        b = int(gen_bus[g])
        has_gen[b] = 1.0
        bus_pmin[b] = gen_pmin[g]
        bus_pmax[b] = gen_pmax[g]
        bus_qmin[b] = gen_qmin[g]
        bus_qmax[b] = gen_qmax[g]
        bus_c2[b] = gen_c2[g]
        bus_c1[b] = gen_c1[g]
        bus_c0[b] = gen_c0[g]

    # Bus-type one-hot (3-dim, static)
    bus_type_oh = np.zeros((N, 3), dtype=np.float32)
    bus_type_oh[np.arange(N), bus_types] = 1.0

    # Aggregate per-load demand and per-gen dispatch onto per-bus arrays
    p_d_bus = np.zeros((S, N), dtype=np.float32)
    q_d_bus = np.zeros((S, N), dtype=np.float32)
    np.add.at(p_d_bus, (slice(None), load_bus), p_d_load)
    np.add.at(q_d_bus, (slice(None), load_bus), q_d_load)

    p_g_bus = np.zeros((S, N), dtype=np.float32)
    q_g_bus = np.zeros((S, N), dtype=np.float32)
    np.add.at(p_g_bus, (slice(None), gen_bus), p_g)
    np.add.at(q_g_bus, (slice(None), gen_bus), q_g)

    # Stack the static per-bus columns into one (N, 12) tensor
    static_per_bus = np.concatenate(
        [
            bus_type_oh,                                 # (N, 3)
            has_gen[:, None],                            # (N, 1)
            bus_c2[:, None], bus_c1[:, None],            # (N, 2)
            bus_pmin[:, None], bus_pmax[:, None],        # (N, 2)
            bus_qmin[:, None], bus_qmax[:, None],        # (N, 2)
            v_min[:, None], v_max[:, None],              # (N, 2)
        ],
        axis=1,
    ).astype(np.float32)  # (N, 12)

    data_list = []
    for s in range(S):
        x = np.concatenate(
            [
                static_per_bus,
                p_d_bus[s, :, None],
                q_d_bus[s, :, None],
            ],
            axis=1,
        )  # (N, 14)
        y = np.stack([v_mag[s], theta[s], p_g_bus[s], q_g_bus[s]], axis=1)  # (N, 4)
        data_list.append(
            Data(
                x=torch.from_numpy(x).float(),
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=torch.from_numpy(y).float(),
            )
        )

    meta = {
        "n_bus": int(N),
        "n_gen": int(G),
        "n_node_features": 14,
        "n_edge_features": 4,
        "n_outputs": 4,
        "n_scenarios": int(S),
        "bus_types": bus_types,
        "base_mva": base_mva,
        # arrays we need at evaluation time
        "v_min_pu": v_min,
        "v_max_pu": v_max,
        "has_gen": has_gen,
        "gen_bus": gen_bus,
        "gen_pmin_pu": gen_pmin,
        "gen_pmax_pu": gen_pmax,
        "gen_qmin_pu": gen_qmin,
        "gen_qmax_pu": gen_qmax,
        "gen_cost_c2": gen_c2,
        "gen_cost_c1": gen_c1,
        "gen_cost_c0": gen_c0,
        "true_cost": cost_true,  # (S,) — €/h
    }
    return data_list, meta


def standardize(data_list: list[Data], train_idx: list[int]) -> dict:
    """Fit per-feature mean/std on the training subset, apply to all data in place.

    The bus-type one-hot (cols 0..2) and has_gen indicator (col 3) are left
    alone. Everything else (cost coefficients, bounds, demands) is standardized.
    All four target channels are standardized.

    Returns the stats dict so it can be saved/loaded for inference.
    """
    X = torch.stack([data_list[i].x for i in train_idx])  # (B, N, 14)
    Y = torch.stack([data_list[i].y for i in train_idx])  # (B, N, 4)

    n_feat = X.shape[-1]
    x_mean = torch.zeros(n_feat)
    x_std = torch.ones(n_feat)
    for c in _X_STANDARDIZE_COLS:
        flat = X[..., c].flatten()
        x_mean[c] = flat.mean()
        s = flat.std()
        x_std[c] = s if s > 1e-8 else 1.0

    y_mean = Y.reshape(-1, Y.shape[-1]).mean(dim=0)
    y_std = Y.reshape(-1, Y.shape[-1]).std(dim=0).clamp_min(1e-8)

    for d in data_list:
        d.x = (d.x - x_mean) / x_std
        d.y = (d.y - y_mean) / y_std

    return {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}


def denormalize_y(y: torch.Tensor, stats: dict) -> torch.Tensor:
    return y * stats["y_std"].to(y.device) + stats["y_mean"].to(y.device)
