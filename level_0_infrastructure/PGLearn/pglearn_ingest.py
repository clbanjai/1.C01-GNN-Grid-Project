"""Ingest a PGLearn-Small case into the same NPZ schema L0's `generate.py` produces.

Source layout (after `download_pglearn.py`):
    pglearn/<case>/case.json.gz                       -- static grid (paper Table 7)
    pglearn/<case>/<split>/input.h5.gz                -- per-scenario (pd, qd, ...)
    pglearn/<case>/<split>/ACOPF/primal.h5.gz         -- (pg, qg, vm, va, pf, ...)
    pglearn/<case>/<split>/ACOPF/meta.h5.gz           -- (objective, status, ...)

Output: data/case<N>_pglearn_opf.npz with the same keys our L1 dataset.py reads
(see `level_0_infrastructure/README.md` for the canonical schema).

Usage:
    python pglearn_ingest.py --case 14_ieee
    python pglearn_ingest.py --case 118_ieee --max-scenarios 50000 --use-test

Implementation notes:
- Index conversion: PGLearn uses 1-based indices for ref_bus, gen_bus, load_bus,
  bus_fr, bus_to. We convert to 0-based to match L0's NPZ and our dataset.py.
- Cost convention conversion. PGLearn's objective is `sum_g c1_g * P_g_pu`
  (per-unit power), but our `evaluate.py` (and pandapower) use the MW
  convention `sum_g c1_g * P_g_MW`. Equating: c1_pandapower = c1_pglearn /
  base_mva. We divide `c1` (and `c2`, by base_mva**2) during ingestion so the
  stored NPZ matches pandapower's $/MWh convention and `evaluate.py` works
  unchanged. `c0` is a constant per gen and needs no scaling.
  (PGLearn AC-OPF is linear-only, so `c2` is always 0; the division is a
  no-op there but kept for safety in case PGLearn extends to quadratic.)
- Edge features: PGLearn gives full Y-bus terms (g, b, gff, gft, gtf, gtt,
  bff, bft, btf, btt). We collapse to (r, x, b_shunt) where r, x come from the
  series admittance (g, b) and b_shunt = bff + btt (total line charging). For
  symmetric lines this matches what L0's generate.py produces. For transformers
  the asymmetric Y terms are dropped — acceptable at L1 since the GNN learns
  from whatever consistent edge representation we hand it.
- Filtering: PGLearn pre-filters train/test to feasible scenarios, but we still
  defensively drop any with primal_status != "FEASIBLE_POINT".
- Synchronous condensers: PGLearn case14 includes generators with pgmax=0
  (reactive-only). We pass them through as regular gens with the bound
  enforced; the hinge penalty handles them correctly.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
from pathlib import Path

import h5py
import numpy as np


# Per-channel keys we pull from each split. Keep flat for `np.savez`.
_PRIMAL_KEYS = ("pg", "qg", "vm", "va")
_INPUT_KEYS = ("pd", "qd")


def load_case_data(case_json_gz: Path) -> dict:
    """Return the `data` sub-dict from a gzipped case.json."""
    with gzip.open(case_json_gz, "rt") as f:
        return json.load(f)["data"]


def open_h5_gz(path: Path):
    """Decompress in-memory and open as h5py.File. Caller closes."""
    with gzip.open(path, "rb") as f:
        buf = io.BytesIO(f.read())
    return h5py.File(buf, "r")


def build_static(data: dict) -> dict[str, np.ndarray | float]:
    """Map the static fields of case.json -> our NPZ schema."""
    N = int(data["N"])
    E = int(data["E"])
    L = int(data["L"])
    G = int(data["G"])
    ref_bus = int(data["ref_bus"]) - 1                    # 1-based -> 0-based

    # bus_types: slack=0, PV=1 (any gen attached), PQ=2 otherwise.
    bus_types = np.full(N, 2, dtype=np.int64)
    for i, gens_at_bus in enumerate(data["bus_gens"]):
        if len(gens_at_bus) > 0:
            bus_types[i] = 1
    bus_types[ref_bus] = 0                                # slack overrides PV

    # gen_bus, load_bus: invert PGLearn's per-bus lists.
    gen_bus = np.zeros(G, dtype=np.int64)
    for bus_i, gens in enumerate(data["bus_gens"]):
        for g_id in gens:
            gen_bus[g_id - 1] = bus_i
    load_bus = np.zeros(L, dtype=np.int64)
    for bus_i, loads in enumerate(data["bus_loads"]):
        for l_id in loads:
            load_bus[l_id - 1] = bus_i

    # Edge index — undirected, both directions, 0-based.
    bus_fr = np.asarray(data["bus_fr"], dtype=np.int64) - 1
    bus_to = np.asarray(data["bus_to"], dtype=np.int64) - 1
    edge_index = np.stack(
        [
            np.concatenate([bus_fr, bus_to]),
            np.concatenate([bus_to, bus_fr]),
        ]
    )

    # Edge features (r, x, b_shunt) per directed edge.
    g = np.asarray(data["g"], dtype=np.float32)
    b = np.asarray(data["b"], dtype=np.float32)
    bff = np.asarray(data["bff"], dtype=np.float32)
    btt = np.asarray(data["btt"], dtype=np.float32)
    smax = np.asarray(data["smax"], dtype=np.float32)

    denom = g * g + b * b
    safe_denom = np.where(denom > 1e-12, denom, 1.0)
    r = g / safe_denom                                    # (E,)
    x = -b / safe_denom
    b_shunt = bff + btt                                   # (E,) total line charging

    edge_rxb = np.stack([r, x, b_shunt], axis=1)          # (E, 3)
    edge_attr = np.concatenate([edge_rxb, edge_rxb], axis=0)        # (2E, 3)
    edge_smax = np.concatenate([smax, smax])                         # (2E,)

    return {
        "bus_types": bus_types,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_smax_pu": edge_smax,
        "v_min_pu": np.asarray(data["vmin"], dtype=np.float32),
        "v_max_pu": np.asarray(data["vmax"], dtype=np.float32),
        "gen_bus": gen_bus,
        "gen_pmin_pu": np.asarray(data["pgmin"], dtype=np.float32),
        "gen_pmax_pu": np.asarray(data["pgmax"], dtype=np.float32),
        "gen_qmin_pu": np.asarray(data["qgmin"], dtype=np.float32),
        "gen_qmax_pu": np.asarray(data["qgmax"], dtype=np.float32),
        # See module docstring: PGLearn uses per-unit cost convention; divide by
        # base_mva (and base_mva**2 for c2) so c1 lands in $/MWh as our pipeline
        # expects. c0 is a constant additive term, no scaling.
        "gen_cost_c2": np.asarray(data["c2"], dtype=np.float32) / np.float32(data["base_mva"]) ** 2,
        "gen_cost_c1": np.asarray(data["c1"], dtype=np.float32) / np.float32(data["base_mva"]),
        "gen_cost_c0": np.asarray(data["c0"], dtype=np.float32),
        "base_mva": np.float32(data["base_mva"]),
        "load_bus": load_bus,
    }


def load_split(case_dir: Path, split: str) -> dict[str, np.ndarray]:
    """Load all per-scenario arrays from one split (train or test)."""
    print(f"  loading {split} split...")

    with open_h5_gz(case_dir / split / "input.h5.gz") as h:
        pd_arr = h["pd"][...].astype(np.float32)
        qd_arr = h["qd"][...].astype(np.float32)

    with open_h5_gz(case_dir / split / "ACOPF" / "primal.h5.gz") as h:
        pg = h["pg"][...].astype(np.float32)
        qg = h["qg"][...].astype(np.float32)
        vm = h["vm"][...].astype(np.float32)
        va = h["va"][...].astype(np.float32)

    with open_h5_gz(case_dir / split / "ACOPF" / "meta.h5.gz") as h:
        cost = h["primal_objective_value"][...].astype(np.float32)
        primal_status = np.asarray(h["primal_status"][...], dtype=str)

    n_total = cost.shape[0]
    feasible = primal_status == "FEASIBLE_POINT"
    n_feas = int(feasible.sum())
    print(f"    {n_total} scenarios, {n_feas} feasible "
          f"({100 * n_feas / max(n_total, 1):.1f}%)")

    idx = np.where(feasible)[0]
    return {
        "pd": pd_arr[idx],
        "qd": qd_arr[idx],
        "pg": pg[idx],
        "qg": qg[idx],
        "vm": vm[idx],
        "va": va[idx],
        "cost": cost[idx],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", required=True,
        help="PGLearn case name, e.g. 14_ieee, 30_ieee, 57_ieee, 118_ieee.",
    )
    parser.add_argument(
        "--pglearn-root", default="pglearn",
        help="Folder containing <case>/case.json.gz, <case>/train/, etc.",
    )
    parser.add_argument(
        "--out", default=None,
        help="Output NPZ. Defaults to ../data/case<N>_pglearn_opf.npz.",
    )
    parser.add_argument(
        "--max-scenarios", type=int, default=50000,
        help="Cap total scenarios after concatenating splits. Set 0 for no cap.",
    )
    parser.add_argument(
        "--use-test", action="store_true",
        help="Concatenate train+test (default: train only).",
    )
    parser.add_argument(
        "--shuffle", action="store_true", default=True,
        help="Shuffle scenarios before subsampling (default). PGLearn already "
             "shuffles with MersenneTwister(42), but this re-shuffles with our "
             "own seed for paranoia.",
    )
    parser.add_argument(
        "--no-shuffle", dest="shuffle", action="store_false",
        help="Take the first --max-scenarios rows in their on-disk order.",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed for the --shuffle re-shuffle.",
    )
    args = parser.parse_args()

    case_dir = Path(args.pglearn_root) / args.case
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_dir}")

    print(f"Ingesting {case_dir}")
    case_data = load_case_data(case_dir / "case.json.gz")
    static = build_static(case_data)
    print(
        f"  {static['v_min_pu'].shape[0]} buses | "
        f"{static['gen_bus'].shape[0]} gens "
        f"({int((static['gen_pmax_pu'] > 0).sum())} active P_g, "
        f"{int((static['gen_pmax_pu'] == 0).sum())} reactive-only) | "
        f"{static['load_bus'].shape[0]} loads | "
        f"{static['edge_index'].shape[1] // 2} branches"
    )

    splits = ("train",) + (("test",) if args.use_test else ())
    chunks = [load_split(case_dir, s) for s in splits]
    per_scn = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

    n_avail = per_scn["cost"].shape[0]

    if args.shuffle:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n_avail)
        print(f"  shuffling {n_avail} scenarios (seed={args.seed})")
        for k in per_scn:
            per_scn[k] = per_scn[k][perm]

    cap = args.max_scenarios
    if cap and cap > 0 and n_avail > cap:
        print(f"  capping to {cap} scenarios (was {n_avail})")
        for k in per_scn:
            per_scn[k] = per_scn[k][:cap]

    # Quick distribution check: report cost percentiles on the kept subset and
    # on the full set, so any sampling skew shows up at ingest time.
    cost_full = np.concatenate([c["cost"] for c in chunks], axis=0)
    cost_kept = per_scn["cost"]
    pcts = (5, 25, 50, 75, 95)
    full_p = np.percentile(cost_full, pcts)
    kept_p = np.percentile(cost_kept, pcts)
    print(f"  cost percentiles (5/25/50/75/95):")
    print(f"    full ({cost_full.shape[0]}):  "
          + "  ".join(f"{v:.0f}" for v in full_p))
    print(f"    kept ({cost_kept.shape[0]}):  "
          + "  ".join(f"{v:.0f}" for v in kept_p))

    if args.out:
        out_path = Path(args.out)
    else:
        case_num = args.case.split("_")[0]
        out_path = (Path(__file__).resolve().parent.parent / "data"
                    / f"case{case_num}_pglearn_opf.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    npz_payload = {
        **static,
        "p_d_pu": per_scn["pd"],
        "q_d_pu": per_scn["qd"],
        "p_g_pu": per_scn["pg"],
        "q_g_pu": per_scn["qg"],
        "v_mag_pu": per_scn["vm"],
        "theta_rad": per_scn["va"],
        "cost": per_scn["cost"],
    }
    print(f"  saving {per_scn['cost'].shape[0]} scenarios to {out_path}")
    np.savez_compressed(out_path, **npz_payload)
    print(f"  wrote {out_path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
