"""Flat-start OPF solve-time baseline.

Pulls N scenarios from the PGLearn NPZ, applies the per-load demand to a
pandapower IEEE network, and solves AC OPF (PYPOWER + MIPS). Records
per-solve wall-clock, MIPS iteration count, convergence, and final cost.

Why pandapower + MIPS rather than PGLearn's Julia/Ipopt baseline:
  - We will warm-start a Python solver, not Julia. Apples-to-apples requires
    the same backend on both sides.
  - Absolute numbers will not match PGLearn's published Julia/Ipopt times --
    that's expected. The ratio (flat vs warm) is what L2 measures.

Known limitation: case57 doesn't converge under this setup. PGLearn's
case57 derives from PGLib-OPF (tighter line ratings, different gen
voltage setpoints) while pandapower's `pn.case57()` is plain matpower
IEEE-57. The parameter mismatch makes the OPF strongly infeasible. We
deliberately do NOT try to bridge them: every workaround we tried (e.g.
syncing voltage bounds and gen ranges from the NPZ) tightened constraints
elsewhere and broke case14. The simple, reliable behaviour is "the four
matpower IEEE cases, three of which converge"; case57 is excluded from
the L2 results.

Run:
    python benchmark_baseline.py --case case14 --n 100
    python benchmark_baseline.py --case case118 --n 100
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandapower as pp
import pandapower.networks as pn

# Pandapower's `pn.case<N>()` factories ship gen voltage setpoints (e.g. 1.07 pu
# on a couple of IEEE-14 gens) that exceed bus max_vm_pu (1.06). Pandapower
# auto-widens the bus limit and emits a "gen vm_pu > bus max_vm_pu" warning
# every time. The fix is harmless and the warning prints once per scenario
# (~100x per run), so we just suppress it for readability.
logging.getLogger("pandapower").setLevel(logging.ERROR)

# Pandapower network factories. Names match our NPZ case_name prefixes.
CASE_NETWORKS = {
    "case14": pn.case14,
    "case30": pn.case_ieee30,
    "case57": pn.case57,
    "case118": pn.case118,
}


def build_net(case_name: str):
    """Return a fresh pandapower net for the given case (matpower defaults)."""
    if case_name not in CASE_NETWORKS:
        raise ValueError(f"Unknown case {case_name}. Known: {list(CASE_NETWORKS)}")
    return CASE_NETWORKS[case_name]()


def apply_scenario(
    net, p_d_pu_scn: np.ndarray, q_d_pu_scn: np.ndarray,
    load_bus: np.ndarray, base_mva: float,
):
    """Override loads from one NPZ scenario.

    p_d_pu_scn / q_d_pu_scn are per-LOAD arrays of length L (PGLearn's load
    ordering, not per-bus). load_bus maps each load index to its bus.
    Multiple loads at the same bus are summed (rare but handled).
    """
    p_mw = (p_d_pu_scn * base_mva).astype(float)
    q_mvar = (q_d_pu_scn * base_mva).astype(float)

    # Aggregate by bus to be robust to multi-load-per-bus cases.
    p_by_bus: dict[int, float] = {}
    q_by_bus: dict[int, float] = {}
    for l_idx in range(load_bus.shape[0]):
        b = int(load_bus[l_idx])
        p_by_bus[b] = p_by_bus.get(b, 0.0) + float(p_mw[l_idx])
        q_by_bus[b] = q_by_bus.get(b, 0.0) + float(q_mvar[l_idx])

    net.load["p_mw"] = net.load["bus"].map(p_by_bus).fillna(0.0).astype(float)
    net.load["q_mvar"] = net.load["bus"].map(q_by_bus).fillna(0.0).astype(float)


def _extract_iterations(net) -> int | None:
    """Pull the MIPS iteration count from pandapower's internal PYPOWER state.

    pandapower delegates AC OPF to PYPOWER's `opf()` -> `pips()`, which stores
    `iterations` on the raw output dict. We probe a couple of plausible paths
    so the extractor survives minor pandapower / PYPOWER version drift.
    Returns None if it can't find one (e.g. solver crashed before recording).
    """
    try:
        ppc = getattr(net, "_ppc", None)
        if not isinstance(ppc, dict):
            return None
        for path in (("raw", "output", "iterations"),
                     ("raw", "output", "iter"),
                     ("iterations",)):
            cur = ppc
            ok = True
            for key in path:
                if not isinstance(cur, dict) or key not in cur:
                    ok = False
                    break
                cur = cur[key]
            if ok and cur is not None:
                return int(cur)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


def solve_one(net, **opp_kwargs) -> dict:
    """Run one OPF solve. Returns a row dict suitable for the result table.

    `opp_kwargs` are passed straight through to `pp.runopp` so callers can
    select the init mode (e.g. ``init="flat"`` vs ``init="results"``).
    """
    t0 = time.perf_counter()
    try:
        pp.runopp(net, verbose=False, **opp_kwargs)
        elapsed = time.perf_counter() - t0
        return {
            "converged": bool(net.OPF_converged),
            "secs": elapsed,
            "iterations": _extract_iterations(net),
            "cost": float(net.res_cost) if hasattr(net, "res_cost") else None,
            "error": None,
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "converged": False,
            "secs": elapsed,
            "iterations": _extract_iterations(net),
            "cost": None,
            "error": str(exc)[:200],
        }


def load_npz(case_name: str, data_dir: Path) -> dict:
    """Load the L0/L1 NPZ for `case_name`. Tries pglearn first, then plain."""
    candidates = [
        data_dir / f"{case_name}_pglearn_opf.npz",
        data_dir / f"{case_name}_opf.npz",
    ]
    for p in candidates:
        if p.exists():
            print(f"  loaded {p.name}")
            return dict(np.load(p))
    raise FileNotFoundError(f"No NPZ for {case_name} under {data_dir}. Tried: {candidates}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="case14", choices=list(CASE_NETWORKS))
    parser.add_argument("--n", type=int, default=100,
                        help="Number of scenarios to solve.")
    parser.add_argument("--data-path", default="../level_0_infrastructure/data",
                        help="Directory holding the NPZ files.")
    parser.add_argument("--out", default=None,
                        help="Output JSON path. Defaults to runs/baseline_<case>.json.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for selecting which scenarios to evaluate.")
    args = parser.parse_args()

    data_dir = Path(args.data_path)
    data = load_npz(args.case, data_dir)
    base_mva = float(data["base_mva"])
    pd_all = data["p_d_pu"]                          # (S, L) per-scenario per-load
    qd_all = data["q_d_pu"]
    load_bus = data["load_bus"]                      # (L,) bus index per load
    n_total = pd_all.shape[0]
    print(f"{args.case}: {n_total} scenarios available, "
          f"base_mva={base_mva}, n_loads={load_bus.shape[0]}")

    rng = np.random.default_rng(args.seed)
    if args.n > n_total:
        print(f"  warning: requested {args.n} > {n_total}; capping at {n_total}")
        idx = np.arange(n_total)
    else:
        idx = rng.choice(n_total, size=args.n, replace=False)

    print(f"Solving {len(idx)} scenarios with flat start (pandapower + MIPS) ...")

    results = []
    t_start = time.perf_counter()
    for i, scn in enumerate(idx):
        net = build_net(args.case)
        apply_scenario(net, pd_all[scn], qd_all[scn], load_bus, base_mva)
        row = solve_one(net)
        row["scenario_idx"] = int(scn)
        results.append(row)

        if (i + 1) % 10 == 0:
            done = i + 1
            convs = [r for r in results if r["converged"]]
            avg_secs = float(np.mean([r["secs"] for r in convs])) if convs else 0.0
            elapsed = time.perf_counter() - t_start
            eta = elapsed / done * (len(idx) - done)
            print(f"  {done:>4}/{len(idx)}  conv={len(convs):>4}/{done}"
                  f"  avg_secs={avg_secs:.3f}  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    convs = [r for r in results if r["converged"]]
    times = np.array([r["secs"] for r in convs])
    # Iteration counts: aggregate over EVERY solve that recorded one
    # (converged or not). On infeasible runs MIPS still reports the iter
    # count it bailed at, which is useful diagnostic information.
    iters = np.array([r["iterations"] for r in results
                      if r.get("iterations") is not None])
    print(f"\n=== Baseline summary ({args.case}, n={len(idx)}) ===")
    print(f"  Converged:           {len(convs)}/{len(idx)} ({100*len(convs)/len(idx):.1f}%)")
    if times.size:
        print(f"  Wall-clock secs:")
        print(f"    mean   {times.mean():.3f}")
        print(f"    p50    {np.median(times):.3f}")
        print(f"    p95    {np.percentile(times, 95):.3f}")
        print(f"    max    {times.max():.3f}")
        print(f"  Throughput:          {len(convs) / times.sum():.1f} solves/sec")
        print(f"  Total solver time:   {times.sum():.1f} s")
    if iters.size:
        scope = "all solves" if len(convs) < len(results) else "converged"
        print(f"  MIPS iterations ({scope}):")
        print(f"    mean   {iters.mean():.2f}")
        print(f"    p50    {np.median(iters):.0f}")
        print(f"    p95    {np.percentile(iters, 95):.0f}")
        print(f"    max    {iters.max():.0f}")
        print(f"    total  {int(iters.sum())}")
    elif results:
        print(f"  MIPS iterations:     <not exposed by pandapower in this version>")

    out_path = Path(args.out) if args.out else (
        Path("runs") / f"baseline_{args.case}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "case": args.case,
        "n_requested": int(args.n),
        "n_run": int(len(idx)),
        "n_converged": int(len(convs)),
        "convergence_rate": float(len(convs) / len(idx)) if idx.size else 0.0,
        "secs_mean": float(times.mean()) if times.size else 0.0,
        "secs_p50": float(np.median(times)) if times.size else 0.0,
        "secs_p95": float(np.percentile(times, 95)) if times.size else 0.0,
        "secs_max": float(times.max()) if times.size else 0.0,
        "secs_total": float(times.sum()) if times.size else 0.0,
        "iter_mean": float(iters.mean()) if iters.size else None,
        "iter_p50": float(np.median(iters)) if iters.size else None,
        "iter_p95": float(np.percentile(iters, 95)) if iters.size else None,
        "iter_max": int(iters.max()) if iters.size else None,
        "iter_total": int(iters.sum()) if iters.size else None,
    }
    json.dump({"summary": summary, "results": results}, open(out_path, "w"), indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
