"""Four models for the Level-1 OPF surrogate.

All four take a PyG Batch and return per-bus predictions of shape (B*N, 4),
where the four channels are (V_mag, theta, P_g, Q_g) in *standardized* units.
The training loop is responsible for inverting the standardization for metrics.

The first two are spatially blind (linear, MLP) and exist so the central
research hypothesis -- that spatial models beat non-spatial ones -- can
be tested empirically.

Spatially blind models flatten per-bus features into a single vector of
length N * F. They are therefore tied to one fixed graph size and CANNOT
be reused on a different grid. That limitation is deliberate.

Spatial models (GraphSAGE, MPNN) share weights across nodes/edges and
work on any graph size unmodified — this is the smoke-test for L5a
cross-grid generalization that hello.md insists on from L1 onward.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, SAGEConv, TAGConv


class LinearBaseline(nn.Module):
    """Linear regression on the flattened per-scenario feature vector."""

    def __init__(self, n_bus: int, n_node_features: int, n_outputs: int = 4, **_):
        super().__init__()
        self.n_bus = n_bus
        self.n_outputs = n_outputs
        self.fc = nn.Linear(n_bus * n_node_features, n_bus * n_outputs)

    def forward(self, batch):
        B = batch.num_graphs
        x = batch.x.view(B, -1)
        out = self.fc(x).view(B * self.n_bus, self.n_outputs)
        return out


class MLPBaseline(nn.Module):
    """MLP on the flattened per-scenario feature vector."""

    def __init__(
        self,
        n_bus: int,
        n_node_features: int,
        n_outputs: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.0,
        **_,
    ):
        super().__init__()
        self.n_bus = n_bus
        self.n_outputs = n_outputs
        layers: list[nn.Module] = [nn.Linear(n_bus * n_node_features, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        layers += [nn.Linear(hidden_dim, n_bus * n_outputs)]
        self.net = nn.Sequential(*layers)

    def forward(self, batch):
        B = batch.num_graphs
        x = batch.x.view(B, -1)
        out = self.net(x).view(B * self.n_bus, self.n_outputs)
        return out


class GraphSAGEModel(nn.Module):
    """Stacked GraphSAGE layers. Mean aggregation, no edge features used."""

    def __init__(
        self,
        n_node_features: int,
        n_outputs: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 3,
        **_,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(n_node_features, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        self.head = nn.Linear(hidden_dim, n_outputs)

    def forward(self, batch):
        h = batch.x
        for conv in self.convs:
            h = F.relu(conv(h, batch.edge_index))
        return self.head(h)


class MPNNLayer(MessagePassing):
    """Edge-conditioned message passing.

        m_ij = MLP([h_i, h_j, e_ij])
        h_i' = MLP([h_i, sum_j m_ij])
    """

    def __init__(self, hidden_dim: int, edge_dim: int):
        super().__init__(aggr="add")
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        return self.msg_mlp(torch.cat([x_i, x_j, edge_attr], dim=-1))

    def update(self, aggr_out, x):
        return self.upd_mlp(torch.cat([x, aggr_out], dim=-1))


class MPNNModel(nn.Module):
    """Encoder + N MPNN layers (with residual) + decoder."""

    def __init__(
        self,
        n_node_features: int,
        n_edge_features: int,
        n_outputs: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 3,
        **_,
    ):
        super().__init__()
        self.encoder = nn.Linear(n_node_features, hidden_dim)
        self.layers = nn.ModuleList(
            [MPNNLayer(hidden_dim, n_edge_features) for _ in range(num_layers)]
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_outputs)
        )

    def forward(self, batch):
        h = self.encoder(batch.x)
        for layer in self.layers:
            h = h + layer(h, batch.edge_index, batch.edge_attr)
        return self.decoder(h)


class OwerkoGlobalGNN(nn.Module):
    """Reproduction of Owerko, Gama, Ribeiro 2020's "Global GNN".

    From "Optimal Power Flow Using Graph Neural Networks" (ICASSP 2020),
    Table 1's best-performing architecture on IEEE-30 / IEEE-118.

    Two graph-convolution layers (polynomial graph filters with K filter
    taps each, per Owerko eq. (10) / Gama et al. 2019) followed by a
    DENSE readout that mixes features across all buses. The dense readout
    is what makes this architecture non-local and size-tied -- changing
    n_bus changes the readout's parameter count. Owerko explicitly notes
    this trade in the paper: locality is sacrificed for performance.

    PyG's TAGConv implements the same monomial polynomial filter as
    Owerko's eq. (10):  Y = sum_{k=0}^{K} (S^k X) W_k, with S the
    normalized adjacency D^{-1/2} (A + I) D^{-1/2}. (PyG's K argument
    counts taps as k = 0..K, i.e. K=3 gives 4 polynomial taps, matching
    Owerko's "K = 4 filter taps".)

    Architecture (numbers chosen to match the paper):
        TAGConv(in=n_node_features, out=128, K=3)   # 4 monomial taps
        ReLU
        TAGConv(in=128, out=64, K=3)
        ReLU
        Linear(64 * n_bus, n_outputs * n_bus)        # dense readout
        reshape to (B*n_bus, n_outputs)

    Edge attributes (r, x, b, S_max) are intentionally NOT used here -- the
    paper's filter operates on the unweighted normalized adjacency, period.
    Compare against MPNNModel for the edge-conditioned counterpart.
    """

    def __init__(
        self,
        n_bus: int,
        n_node_features: int,
        n_outputs: int = 4,
        f1: int = 128,
        f2: int = 64,
        k_taps: int = 3,  # PyG TAGConv: number of taps = k_taps + 1
        **_,
    ):
        super().__init__()
        self.n_bus = n_bus
        self.n_outputs = n_outputs
        self.f2 = f2
        self.conv1 = TAGConv(n_node_features, f1, K=k_taps)
        self.conv2 = TAGConv(f1, f2, K=k_taps)
        self.readout = nn.Linear(f2 * n_bus, n_outputs * n_bus)

    def forward(self, batch):
        h = F.relu(self.conv1(batch.x, batch.edge_index))
        h = F.relu(self.conv2(h, batch.edge_index))
        B = batch.num_graphs
        # PyG batches by concatenation, all graphs share the same fixed
        # topology, so reshape to (B, n_bus * f2) is well-defined.
        h = h.view(B, self.n_bus * self.f2)
        out = self.readout(h)
        return out.view(B * self.n_bus, self.n_outputs)


def build_model(name: str, meta: dict, hidden_dim: int, num_layers: int) -> nn.Module:
    """Construct a model by name using the dataset metadata."""
    name = name.lower()
    common = dict(
        n_node_features=meta["n_node_features"],
        n_outputs=meta["n_outputs"],
    )
    if name == "linear":
        return LinearBaseline(n_bus=meta["n_bus"], **common)
    if name == "mlp":
        return MLPBaseline(
            n_bus=meta["n_bus"], hidden_dim=hidden_dim, num_layers=num_layers, **common
        )
    if name in ("sage", "graphsage"):
        return GraphSAGEModel(hidden_dim=hidden_dim, num_layers=num_layers, **common)
    if name == "mpnn":
        return MPNNModel(
            n_edge_features=meta["n_edge_features"],
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            **common,
        )
    if name in ("owerko", "global_gnn"):
        return OwerkoGlobalGNN(n_bus=meta["n_bus"], **common)
    raise ValueError(f"Unknown model: {name!r}")
