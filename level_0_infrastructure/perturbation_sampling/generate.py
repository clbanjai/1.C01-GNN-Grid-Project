"""Generate AC OPF scenarios with pandapower (parallel).

For each scenario:
  1. Multiply every load's P and Q by a random scalar in [low, high].
  2. Run AC OPF (pandapower's interior-point solver).
  3. Record per-load demand, per-generator dispatch, and per-bus state.

Topology, generator limits, and cost curves are fixed at this level and
stored once as per-grid metadata. Only the load profile varies per scenario.

Parallelism: a `multiprocessing.Pool` of workers is spawned, each of which
loads the pandapower case **once** at startup and reuses it across many OPF
solves. Tasks are pre-generated and indexed so the output NPZ is reproducible
bit-for-bit across worker counts for a given seed.

Run:
    python generate.py --config config.yaml

Output: data/<case>_opf.npz
See README.md for the full schema.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import yaml


SLACK, PV, PQ = 0, 1, 2

logging.getLogger("pandapower").setLevel(logging.ERROR)


def load_case(name: str):
    """Load a pandapower test case by name (e.g. 'case14', 'case118').

    Augments missing OPF metadata (gen limits, cost curves) with conservative
    defaults so any pandapower test case becomes OPF-ready.
    """
    case_loader = getattr(pn, name)
    net = case_loader()
    _ensure_opf_ready(net)
    return net


def _ensure_opf_ready(net) -> None:
    """Fill in OPF-required fields if the test case is missing them.

    Some `pandapower.networks` cases ship with PF data only. We add:
      - Generator P/Q bounds (use vmax/Sn defaults if absent).
      - Voltage bounds on every bus (0.9-1.1 pu).
      - Quadratic cost curves on every controllable injection (poly_cost).
      - Line ratings (max_loading_percent default 100).
    """
    base_mva = net.sn_mva

    if "min_p_mw" not in net.gen.columns or net.gen["min_p_mw"].isna().all():
        net.gen["min_p_mw"] = 0.0
    if "max_p_mw" not in net.gen.columns or net.gen["max_p_mw"].isna().all():
        net.gen["max_p_mw"] = net.gen["sn_mva"].fillna(base_mva)
    if "min_q_mvar" not in net.gen.columns or net.gen["min_q_mvar"].isna().all():
        net.gen["min_q_mvar"] = -net.gen["sn_mva"].fillna(base_mva)
    if "max_q_mvar" not in net.gen.columns or net.gen["max_q_mvar"].isna().all():
        net.gen["max_q_mvar"] = net.gen["sn_mva"].fillna(base_mva)

    if "min_p_mw" not in net.ext_grid.columns or net.ext_grid["min_p_mw"].isna().all():
        net.ext_grid["min_p_mw"] = -1e4
    if "max_p_mw" not in net.ext_grid.columns or net.ext_grid["max_p_mw"].isna().all():
        net.ext_grid["max_p_mw"] = 1e4
    if "min_q_mvar" not in net.ext_grid.columns or net.ext_grid["min_q_mvar"].isna().all():
        net.ext_grid["min_q_mvar"] = -1e4
    if "max_q_mvar" not in net.ext_grid.columns or net.ext_grid["max_q_mvar"].isna().all():
        net.ext_grid["max_q_mvar"] = 1e4

    if "min_vm_pu" not in net.bus.columns or net.bus["min_vm_pu"].isna().all():
        net.bus["min_vm_pu"] = 0.9
    if "max_vm_pu" not in net.bus.columns or net.bus["max_vm_pu"].isna().all():
        net.bus["max_vm_pu"] = 1.1

    if "max_loading_percent" not in net.line.columns or net.line["max_loading_percent"].isna().all():
        net.line["max_loading_percent"] = 100.0

    if len(net.poly_cost) == 0:
        for idx in net.gen.index:
            pp.create_poly_cost(net, idx, "gen", cp1_eur_per_mw=20.0, cp2_eur_per_mw2=0.01)
        for idx in net.ext_grid.index:
            pp.create_poly_cost(net, idx, "ext_grid", cp1_eur_per_mw=30.0, cp2_eur_per_mw2=0.005)


def _bus_types(net) -> np.ndarray:
    n = len(net.bus)
    codes = np.full(n, PQ, dtype=np.int64)
    for _, row in net.gen.iterrows():
        if bool(row.in_service):
            codes[int(row.bus)] = PV
    for _, row in net.ext_grid.iterrows():
        if bool(row.in_service):
            codes[int(row.bus)] = SLACK
    return codes


def _poly_col(row, *names) -> float:
    for name in names:
        if name in row.index and row[name] is not None and not np.isnan(row[name]):
            return float(row[name])
    return 0.0


def build_static_metadata(net) -> dict:
    """Per-grid arrays that don't change across scenarios.

    Generators are stored as a single concatenated list: ext_grid first, then
    gen, in pandapower index order. `gen_kind` distinguishes the two.
    """
    pp.runpp(net)  # populate net._ppc with the canonical PYPOWER tables
    base_mva = float(net.sn_mva)

    branch = net._ppc["branch"]
    from_bus = branch[:, 0].astype(int)
    to_bus = branch[:, 1].astype(int)
    r_pu = branch[:, 2].astype(np.float32)
    x_pu = branch[:, 3].astype(np.float32)
    b_pu = branch[:, 4].astype(np.float32)
    rate_a_mva = branch[:, 5].astype(np.float32)

    edge_index = np.stack(
        [np.concatenate([from_bus, to_bus]), np.concatenate([to_bus, from_bus])],
        axis=0,
    ).astype(np.int64)
    edge_attr = np.concatenate([np.stack([r_pu, x_pu, b_pu], axis=1)] * 2, axis=0)
    edge_smax_pu = np.concatenate([rate_a_mva, rate_a_mva]) / base_mva

    poly = net.poly_cost
    cost_lookup = {}
    for _, row in poly.iterrows():
        key = (row.et, int(row.element))
        cost_lookup[key] = (
            _poly_col(row, "cp2_eur_per_mw2", "cp2"),
            _poly_col(row, "cp1_eur_per_mw", "cp1"),
            _poly_col(row, "cp0_eur", "cp0"),
        )

    gen_bus_list, gen_kind = [], []
    g_pmin, g_pmax, g_qmin, g_qmax = [], [], [], []
    g_c2, g_c1, g_c0 = [], [], []

    for idx, row in net.ext_grid.iterrows():
        if not bool(row.in_service):
            continue
        gen_bus_list.append(int(row.bus))
        g_pmin.append(float(row["min_p_mw"]) / base_mva)
        g_pmax.append(float(row["max_p_mw"]) / base_mva)
        g_qmin.append(float(row["min_q_mvar"]) / base_mva)
        g_qmax.append(float(row["max_q_mvar"]) / base_mva)
        c2, c1, c0 = cost_lookup.get(("ext_grid", int(idx)), (0.0, 0.0, 0.0))
        g_c2.append(c2); g_c1.append(c1); g_c0.append(c0)
        gen_kind.append(0)

    for idx, row in net.gen.iterrows():
        if not bool(row.in_service):
            continue
        gen_bus_list.append(int(row.bus))
        g_pmin.append(float(row["min_p_mw"]) / base_mva)
        g_pmax.append(float(row["max_p_mw"]) / base_mva)
        g_qmin.append(float(row["min_q_mvar"]) / base_mva)
        g_qmax.append(float(row["max_q_mvar"]) / base_mva)
        c2, c1, c0 = cost_lookup.get(("gen", int(idx)), (0.0, 0.0, 0.0))
        g_c2.append(c2); g_c1.append(c1); g_c0.append(c0)
        gen_kind.append(1)

    return {
        "base_mva": np.float32(base_mva),
        "bus_types": _bus_types(net),
        "v_min_pu": net.bus["min_vm_pu"].to_numpy(dtype=np.float32),
        "v_max_pu": net.bus["max_vm_pu"].to_numpy(dtype=np.float32),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_smax_pu": edge_smax_pu,
        "gen_bus": np.array(gen_bus_list, dtype=np.int64),
        "gen_kind": np.array(gen_kind, dtype=np.int64),
        "gen_pmin_pu": np.array(g_pmin, dtype=np.float32),
        "gen_pmax_pu": np.array(g_pmax, dtype=np.float32),
        "gen_qmin_pu": np.array(g_qmin, dtype=np.float32),
        "gen_qmax_pu": np.array(g_qmax, dtype=np.float32),
        "gen_cost_c2": np.array(g_c2, dtype=np.float32),
        "gen_cost_c1": np.array(g_c1, dtype=np.float32),
        "gen_cost_c0": np.array(g_c0, dtype=np.float32),
        "load_bus": net.load["bus"].to_numpy(dtype=np.int64),
    }


def solve_one(net, scale_p, scale_q, base_p_mw, base_q_mvar):
    """Apply per-load scaling, run AC OPF, return per-scenario arrays or None."""
    net.load["p_mw"] = base_p_mw * scale_p
    net.load["q_mvar"] = base_q_mvar * scale_q
    try:
        pp.runopp(net, verbose=False, suppress_warnings=True)
    except Exception:
        return None
    if not getattr(net, "OPF_converged", False):
        return None

    base_mva = net.sn_mva

    p_g_pu = np.concatenate([
        net.res_ext_grid["p_mw"].to_numpy(dtype=np.float32) / base_mva,
        net.res_gen["p_mw"].to_numpy(dtype=np.float32) / base_mva,
    ])
    q_g_pu = np.concatenate([
        net.res_ext_grid["q_mvar"].to_numpy(dtype=np.float32) / base_mva,
        net.res_gen["q_mvar"].to_numpy(dtype=np.float32) / base_mva,
    ])

    return {
        "p_d_pu": net.load["p_mw"].to_numpy(dtype=np.float32) / base_mva,
        "q_d_pu": net.load["q_mvar"].to_numpy(dtype=np.float32) / base_mva,
        "p_g_pu": p_g_pu,
        "q_g_pu": q_g_pu,
        "v_mag_pu": net.res_bus["vm_pu"].to_numpy(dtype=np.float32),
        "theta_rad": np.deg2rad(net.res_bus["va_degree"].to_numpy(dtype=np.float32)),
        "cost": float(getattr(net, "res_cost", float("nan"))),
    }


# --- worker process state ------------------------------------------------
# Each spawned worker loads the case ONCE at startup and reuses it across
# many OPF solves. This avoids pickling the pandapower `net` object per task.

_WORKER_NET = None
_WORKER_BASE_P = None
_WORKER_BASE_Q = None


def _init_worker(case_name: str) -> None:
    """Worker initializer: load case once per process."""
    global _WORKER_NET, _WORKER_BASE_P, _WORKER_BASE_Q
    logging.getLogger("pandapower").setLevel(logging.ERROR)
    _WORKER_NET = load_case(case_name)
    _WORKER_BASE_P = _WORKER_NET.load["p_mw"].to_numpy(dtype=np.float32).copy()
    _WORKER_BASE_Q = _WORKER_NET.load["q_mvar"].to_numpy(dtype=np.float32).copy()


def _solve_task(args):
    """Worker task: solve one OPF given pre-generated load scales.

    Returns (idx, result_or_None) so the parent can re-order results and make
    the output deterministic across worker counts.
    """
    idx, scale_p, scale_q = args
    result = solve_one(_WORKER_NET, scale_p, scale_q, _WORKER_BASE_P, _WORKER_BASE_Q)
    return idx, result


# --- helpers -------------------------------------------------------------

def _resolve_n_workers(value) -> int:
    """Map config value (int, 'auto', 'all', -1, None) to a worker count."""
    if value in ("auto", None, "all", -1):
        return max(1, (os.cpu_count() or 2) - 1)
    return max(1, int(value))


def _generate_tasks(rng, n_to_try: int, n_loads: int, scale_low: float, scale_high: float):
    """Pre-generate (idx, scale_p, scale_q) tuples deterministically from `rng`."""
    return [
        (
            i,
            rng.uniform(scale_low, scale_high, size=n_loads).astype(np.float32),
            rng.uniform(scale_low, scale_high, size=n_loads).astype(np.float32),
        )
        for i in range(n_to_try)
    ]


def _run_sequential(tasks, net, base_p_mw, base_q_mvar):
    """Single-process path. Useful for debugging or small smoke runs."""
    n_total = len(tasks)
    results = []
    n_failed = 0
    t0 = time.time()
    for idx, sp, sq in tasks:
        result = solve_one(net, sp, sq, base_p_mw, base_q_mvar)
        results.append((idx, result))
        if result is None:
            n_failed += 1
        n_done = len(results)
        if n_done % 200 == 0 or n_done == n_total:
            dt = time.time() - t0
            rate = n_done / dt if dt > 0 else 0.0
            print(f"  {n_done}/{n_total} attempts ({n_failed} failed, "
                  f"{dt:.1f}s, {rate:.1f}/s)")
    return results


def _run_parallel(tasks, case_name: str, n_workers: int):
    """Multi-process path. Workers load the case once and stream tasks."""
    n_total = len(tasks)
    results = []
    n_failed = 0
    t0 = time.time()
    chunksize = max(1, min(50, n_total // (n_workers * 4) or 1))
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(case_name,)) as pool:
        for idx, result in pool.imap_unordered(_solve_task, tasks, chunksize=chunksize):
            results.append((idx, result))
            if result is None:
                n_failed += 1
            n_done = len(results)
            if n_done % 500 == 0 or n_done == n_total:
                dt = time.time() - t0
                rate = n_done / dt if dt > 0 else 0.0
                print(f"  {n_done}/{n_total} attempts ({n_failed} failed, "
                      f"{dt:.1f}s, {rate:.1f}/s)")
    return results


# --- entrypoint ----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))

    rng = np.random.default_rng(cfg["seed"])
    case_name = cfg["case_name"]

    print(f"Loading {case_name} and building static metadata...")
    net = load_case(case_name)
    static = build_static_metadata(net)

    base_p_mw = net.load["p_mw"].to_numpy(dtype=np.float32).copy()
    base_q_mvar = net.load["q_mvar"].to_numpy(dtype=np.float32).copy()
    n_loads = len(base_p_mw)

    n_target = int(cfg["n_scenarios"])
    scale_low = float(cfg["load_scale_low"])
    scale_high = float(cfg["load_scale_high"])
    over_sample = float(cfg.get("over_sample", 1.2))
    n_workers = _resolve_n_workers(cfg.get("n_workers", "auto"))

    n_to_try = int(np.ceil(n_target * over_sample))
    tasks = _generate_tasks(rng, n_to_try, n_loads, scale_low, scale_high)

    if n_workers == 1:
        print(f"Generating up to {n_target} OPF scenarios on {case_name} "
              f"(sequential, {n_to_try} attempts incl. {(over_sample - 1) * 100:.0f}% buffer)...")
        results = _run_sequential(tasks, net, base_p_mw, base_q_mvar)
    else:
        print(f"Generating up to {n_target} OPF scenarios on {case_name} "
              f"({n_workers} workers, {n_to_try} attempts incl. "
              f"{(over_sample - 1) * 100:.0f}% buffer)...")
        results = _run_parallel(tasks, case_name, n_workers)

    # Sort by task index for deterministic output across worker counts.
    results.sort(key=lambda x: x[0])

    solved = [(idx, r) for idx, r in results if r is not None]
    n_failed = len(results) - len(solved)
    if len(solved) < n_target:
        print(f"WARNING: only {len(solved)} solves succeeded (target {n_target}). "
              f"Increase n_scenarios or over_sample in config.")
    solved = solved[:n_target]

    keys = ["p_d_pu", "q_d_pu", "p_g_pu", "q_g_pu", "v_mag_pu", "theta_rad"]
    out = {k: np.stack([r[k] for _, r in solved]).astype(np.float32) for k in keys}
    out["cost"] = np.array([r["cost"] for _, r in solved], dtype=np.float32)
    out.update(static)

    out_dir = Path(cfg.get("out_dir", "data"))
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{case_name}_opf.npz"
    np.savez_compressed(out_path, **out)

    print(f"\nSaved to {out_path}")
    print(f"  scenarios:        {len(solved)}")
    print(f"  failed solves:    {n_failed}")
    print(f"  attempts total:   {len(results)}")
    print(f"  buses:            {static['bus_types'].shape[0]}")
    print(f"  generators:       {static['gen_bus'].shape[0]}")
    print(f"  loads:            {static['load_bus'].shape[0]}")
    print(f"  edges (directed): {static['edge_index'].shape[1]}")
    print(f"  cost mean / std:  {out['cost'].mean():.2f} / {out['cost'].std():.2f}")


if __name__ == "__main__":
    # Required on Windows (spawn) so workers don't re-execute main().
    mp.freeze_support()
    main()
