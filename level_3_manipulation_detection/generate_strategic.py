"""Generate strategic-bid OPF dispatches for L3 (model A3: 3-layer per-gen + per-scn).

Pairs every PGLearn scenario with a re-solve under MARKED-UP costs, simulating
generators that bid above true marginal cost. The generative model has three
layers, each with its own randomness, which separately control:

  Layer 1  WHO can manipulate (capable type? drawn ONCE per gen):
    is_strategic[g] ~ Bernoulli(p_strategic_type)

  Layer 2  WHEN they manipulate (acts this scenario? drawn per scn x strategic-type):
    if is_strategic[g]:  did_strategize[s, g] ~ Bernoulli(p_act)
    else:                did_strategize[s, g] = False

  Layer 3  HOW MUCH they mark up (markup magnitude, drawn per acting cell):
    if did_strategize[s, g]:  m[s, g] ~ max(LogNormal(mu, sigma), 1.0)
    else:                     m[s, g] = 1.0

The split lets us tune prevalence (p_strategic_type) and frequency (p_act)
independently. With defaults p_strategic_type=0.30, p_act=0.30, the effective
rate of seeing markup > 1 in any (scn, gen) cell is ~0.30 * 0.30 * 0.84 = 7.6%.

"Uniform marginal-cost markup": bid_c1 = m * c1, bid_c2 = m * c2. Then
dC/dP = 2 m c2 P + m c1 = m * dC_true/dP at every dispatch level, i.e. the
bidder offers m times its true marginal cost everywhere.

Empty-set guard: Layer 1 is resampled up to 10 times if it produces zero
strategic-type gens. With case14 (n_gen=5) and p_strategic_type=0.30, a single
draw is all-False with probability 0.7^5 ~ 17%; the guard makes that
vanishingly small without hard-coding any particular gen as strategic.

For every scenario:
  1. Build a fresh pandapower net for the case.
  2. Sync net.poly_cost rows with PGLearn's cost coefficients (matched by bus).
     This is critical: the L1 model was trained on PGLearn cost data, so the
     "competitive" counterfactual must use the same cost convention.
  3. Apply this scenario's per-gen markup vector.
  4. Override loads from the NPZ scenario.
  5. Solve AC OPF (pandapower + MIPS).
  6. Record observed dispatch under bid costs, plus that dispatch re-priced at
     true costs (the actual social cost of the manipulation).

Output schema (NPZ):
  - All L0 keys preserved verbatim (loads, true costs, true dispatch, etc.).
  - strategy_model     scalar str "A3"  -- schema marker for downstream code
  - p_strategic_type   scalar float     -- Layer 1 Bernoulli prob (capable type)
  - p_act              scalar float     -- Layer 2 Bernoulli prob (act per scn)
  - markup_mu          scalar float     -- Layer 3 LogNormal log-mean
  - markup_sigma       scalar float     -- Layer 3 LogNormal log-stddev
  - is_strategic     (G,)               -- per-gen TYPE label (1 = capable)
  - did_strategize   (S_eval, G)        -- per-scn ACTION label (1 = acted)
  - markup           (S_eval, G)        -- realized per-(scn, gen) markup; 1.0
                                          when not acting (truthful that round)
  - scenario_idx     (S_eval,)          -- indices into the original NPZ
  - p_g_obs_pu       (S_eval, G)        -- observed P_g under bid costs
  - q_g_obs_pu       (S_eval, G)        -- observed Q_g under bid costs
  - v_obs_pu         (S_eval, N)        -- observed |V| under bid costs
  - theta_obs_rad    (S_eval, N)        -- observed theta under bid costs
  - cost_obs_true    (S_eval,)          -- observed dispatch RE-PRICED at TRUE costs
  - is_converged     (S_eval,)          -- bool, did MIPS converge under bid costs?

Run:
    python generate_strategic.py --case case14 --n 1000
    python generate_strategic.py --case case118 --n 5000 --p-strategic 0.3 --p-act 0.3
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandapower as pp
import pandapower.networks as pn

# Suppress pandapower's WARNING-level chatter (e.g. "gen vm_pu > bus max_vm_pu
# for gens [2 3]" on case118, which fires on every solve and is silently auto-
# fixed). Real errors (logger.error) still propagate, as do tracebacks.
logging.getLogger("pandapower").setLevel(logging.ERROR)

# Same pandapower factories as L2's benchmark_baseline.py.
CASE_NETWORKS = {
    "case14": pn.case14,
    "case30": pn.case_ieee30,
    "case57": pn.case57,
    "case118": pn.case118,
}


# ---------------------------------------------------------------------------
# Network / cost helpers
# ---------------------------------------------------------------------------

def build_net(case_name: str):
    return CASE_NETWORKS[case_name]()


def load_npz(case_name: str, data_dir: Path) -> dict:
    candidates = [
        data_dir / f"{case_name}_pglearn_opf.npz",
        data_dir / f"{case_name}_opf.npz",
    ]
    for p in candidates:
        if p.exists():
            print(f"  loaded {p.name}")
            return dict(np.load(p))
    raise FileNotFoundError(f"No NPZ for {case_name} under {data_dir}. Tried: {candidates}")


def _bus_of_poly_row(net, et: str, elem: int) -> int | None:
    """Return the bus of the controllable element this poly_cost row points at."""
    if et == "ext_grid":
        return int(net.ext_grid.iloc[elem]["bus"])
    if et == "gen":
        return int(net.gen.iloc[elem]["bus"])
    if et == "sgen":
        return int(net.sgen.iloc[elem]["bus"])
    return None


def overwrite_poly_costs_from_npz(net, gen_bus: np.ndarray,
                                   c0: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> int:
    """Sync net.poly_cost rows with PGLearn cost coefficients, matched by bus.

    PGLearn lists one cost row per generator (indexed by gen_bus[g]). Pandapower
    splits controllables across net.ext_grid + net.gen (+ sgen sometimes).
    Matching by bus is unambiguous for the standard PGLearn cases.

    Returns the number of poly_cost rows that got overwritten. For the standard
    test cases this should equal len(gen_bus); a mismatch indicates a missing
    cost row that you'd want to investigate.
    """
    bus_to_cost = {int(b): (float(c0[i]), float(c1[i]), float(c2[i]))
                   for i, b in enumerate(gen_bus)}
    n_overwritten = 0
    for i in net.poly_cost.index:
        et = net.poly_cost.at[i, "et"]
        elem = int(net.poly_cost.at[i, "element"])
        bus = _bus_of_poly_row(net, et, elem)
        if bus is None or bus not in bus_to_cost:
            continue
        c0_v, c1_v, c2_v = bus_to_cost[bus]
        net.poly_cost.at[i, "cp0_eur"] = c0_v
        net.poly_cost.at[i, "cp1_eur_per_mw"] = c1_v
        net.poly_cost.at[i, "cp2_eur_per_mw2"] = c2_v
        n_overwritten += 1
    return n_overwritten


def apply_markup_to_costs(net, markup_by_bus: dict) -> None:
    """Scale c1 and c2 by the per-bus markup factor (1.0 leaves the row alone)."""
    for i in net.poly_cost.index:
        et = net.poly_cost.at[i, "et"]
        elem = int(net.poly_cost.at[i, "element"])
        bus = _bus_of_poly_row(net, et, elem)
        if bus is None:
            continue
        m = markup_by_bus.get(bus, 1.0)
        if m != 1.0:
            net.poly_cost.at[i, "cp1_eur_per_mw"] *= m
            net.poly_cost.at[i, "cp2_eur_per_mw2"] *= m


def apply_scenario(net, p_d_pu_scn: np.ndarray, q_d_pu_scn: np.ndarray,
                    load_bus: np.ndarray, base_mva: float) -> None:
    """Override net.load with this scenario's per-LOAD demands (PGLearn ordering).

    Same logic as L2's benchmark_baseline.py: aggregate per-bus to handle the
    rare multi-load-per-bus case.
    """
    p_mw = (p_d_pu_scn * base_mva).astype(float)
    q_mvar = (q_d_pu_scn * base_mva).astype(float)
    p_by_bus: dict[int, float] = {}
    q_by_bus: dict[int, float] = {}
    for l_idx in range(load_bus.shape[0]):
        b = int(load_bus[l_idx])
        p_by_bus[b] = p_by_bus.get(b, 0.0) + float(p_mw[l_idx])
        q_by_bus[b] = q_by_bus.get(b, 0.0) + float(q_mvar[l_idx])
    net.load["p_mw"] = net.load["bus"].map(p_by_bus).fillna(0.0).astype(float)
    net.load["q_mvar"] = net.load["bus"].map(q_by_bus).fillna(0.0).astype(float)


def extract_dispatch(net, gen_bus: np.ndarray, base_mva: float):
    """Return (p_g_pu, q_g_pu) of length G, ordered by gen_bus, summed by bus.

    Pandapower's dispatch lives in net.res_gen and net.res_ext_grid. We pool
    by bus since gen_bus indexes into PGLearn's combined gen ordering.
    """
    p_by_bus: dict[int, float] = {}
    q_by_bus: dict[int, float] = {}
    for i in range(net.gen.shape[0]):
        b = int(net.gen.iloc[i]["bus"])
        p_by_bus[b] = p_by_bus.get(b, 0.0) + float(net.res_gen.iloc[i]["p_mw"])
        q_by_bus[b] = q_by_bus.get(b, 0.0) + float(net.res_gen.iloc[i]["q_mvar"])
    for i in range(net.ext_grid.shape[0]):
        b = int(net.ext_grid.iloc[i]["bus"])
        p_by_bus[b] = p_by_bus.get(b, 0.0) + float(net.res_ext_grid.iloc[i]["p_mw"])
        q_by_bus[b] = q_by_bus.get(b, 0.0) + float(net.res_ext_grid.iloc[i]["q_mvar"])

    p_g = np.zeros(len(gen_bus), dtype=np.float32)
    q_g = np.zeros(len(gen_bus), dtype=np.float32)
    for g, b in enumerate(gen_bus):
        p_g[g] = p_by_bus.get(int(b), 0.0) / base_mva
        q_g[g] = q_by_bus.get(int(b), 0.0) / base_mva
    return p_g, q_g


def extract_state(net, n_bus: int):
    """Return (V_mag_pu, theta_rad) of length n_bus."""
    v = net.res_bus["vm_pu"].to_numpy(dtype=np.float32)
    th = np.deg2rad(net.res_bus["va_degree"].to_numpy(dtype=np.float32))
    if v.shape[0] < n_bus:
        v = np.concatenate([v, np.full(n_bus - v.shape[0], np.nan, dtype=np.float32)])
        th = np.concatenate([th, np.full(n_bus - th.shape[0], np.nan, dtype=np.float32)])
    return v[:n_bus], th[:n_bus]


def reprice_at_true_cost(p_g_pu: np.ndarray, c0: np.ndarray, c1: np.ndarray,
                         c2: np.ndarray, base_mva: float) -> float:
    """Total $/h cost of the observed dispatch under TRUE cost coefficients."""
    p_mw = p_g_pu * base_mva
    return float((c2 * p_mw ** 2 + c1 * p_mw + c0).sum())


# ---------------------------------------------------------------------------
# Markup sampler (model A3)
# ---------------------------------------------------------------------------

def sample_markups(
    rng: np.random.Generator,
    n_gen: int,
    n_scn: int,
    p_strategic_type: float,
    p_act: float,
    mu: float,
    sigma: float,
    max_resample_tries: int = 10,
):
    """A3: 3-layer markup sampler.

    Layer 1: per-gen TYPE (drawn once, fixed across the dataset)
        is_strategic[g] ~ Bernoulli(p_strategic_type)
        Resampled up to max_resample_tries if all-False, since a fully truthful
        dataset is useless for L3 training. Raises if every retry fails (which
        only happens for absurd parameters, e.g. p_strategic_type=0).

    Layer 2: per-scenario ACTION (drawn fresh each scenario per strategic-type gen)
        if is_strategic[g]:  did_strategize[s, g] ~ Bernoulli(p_act)
        else:                did_strategize[s, g] = False

    Layer 3: per-acting-cell MAGNITUDE
        if did_strategize[s, g]:  markup[s, g] ~ max(LogNormal(mu, sigma), 1.0)
        else:                     markup[s, g] = 1.0

    Returns (markup, is_strategic, did_strategize) with shapes
        markup           (n_scn, n_gen)  float32
        is_strategic     (n_gen,)        bool
        did_strategize   (n_scn, n_gen)  bool
    """
    is_strategic = rng.random(n_gen) < p_strategic_type
    tries = 1
    while not is_strategic.any() and tries < max_resample_tries:
        is_strategic = rng.random(n_gen) < p_strategic_type
        tries += 1
    if not is_strategic.any():
        raise RuntimeError(
            f"Layer 1 failed to produce any strategic-type gens after "
            f"{max_resample_tries} tries with p_strategic_type={p_strategic_type} "
            f"and n_gen={n_gen}. Bump --p-strategic or shrink the grid."
        )

    did_strategize = np.zeros((n_scn, n_gen), dtype=bool)
    if p_act > 0.0:
        did_strategize[:, is_strategic] = (
            rng.random(size=(n_scn, int(is_strategic.sum()))) < p_act
        )

    markup = np.ones((n_scn, n_gen), dtype=np.float32)
    n_acting = int(did_strategize.sum())
    if n_acting > 0:
        draws = rng.lognormal(mu, sigma, size=n_acting)
        draws = np.maximum(draws, 1.0).astype(np.float32)
        markup[did_strategize] = draws

    return markup, is_strategic, did_strategize


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="case14", choices=list(CASE_NETWORKS))
    parser.add_argument("--n", type=int, default=1000,
                        help="Scenarios to (re)solve. -1 = all available.")
    parser.add_argument("--data-path", default="../level_0_infrastructure/data")
    parser.add_argument("--out", default=None,
                        help="Output NPZ. Default: data/<case>_strategic_a2.npz "
                             "in this folder.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--p-strategic", type=float, default=0.30,
                        help="Layer 1: prob each gen is STRATEGIC-TYPE "
                             "(drawn once, fixed across dataset).")
    parser.add_argument("--p-act", type=float, default=0.30,
                        help="Layer 2: prob a strategic-type gen actually marks "
                             "up in any given scenario.")
    parser.add_argument("--markup-mu", type=float, default=0.10,
                        help="Layer 3: LogNormal log-mean. 0.10 => ~10%% mean markup.")
    parser.add_argument("--markup-sigma", type=float, default=0.10,
                        help="Layer 3: LogNormal log-stddev.")
    args = parser.parse_args()

    data = load_npz(args.case, Path(args.data_path))
    base_mva = float(data["base_mva"])
    pd_all = data["p_d_pu"]
    qd_all = data["q_d_pu"]
    load_bus = data["load_bus"]
    gen_bus = data["gen_bus"]
    c0_npz = data["gen_cost_c0"]
    c1_npz = data["gen_cost_c1"]
    c2_npz = data["gen_cost_c2"]
    n_gen = gen_bus.shape[0]
    n_total = pd_all.shape[0]
    n_scn = n_total if args.n < 0 else min(args.n, n_total)
    n_bus = build_net(args.case).bus.shape[0]

    print(f"{args.case}: {n_total} scenarios available, picking {n_scn}, "
          f"{n_gen} generators, {n_bus} buses, base_mva={base_mva}")

    rng = np.random.default_rng(args.seed)
    idx = (np.arange(n_total) if n_scn == n_total
           else rng.choice(n_total, size=n_scn, replace=False))

    markup, is_strategic, did_strategize = sample_markups(
        rng, n_gen, n_scn,
        p_strategic_type=args.p_strategic,
        p_act=args.p_act,
        mu=args.markup_mu,
        sigma=args.markup_sigma,
    )
    n_strat = int(is_strategic.sum())
    n_acted_total = int(did_strategize.sum())
    n_strat_cells = n_strat * n_scn  # cells where action could have happened
    actual_action_rate = (n_acted_total / n_strat_cells) if n_strat_cells > 0 else 0.0
    print(f"  Strategic-type gens: {n_strat}/{n_gen}  "
          f"(target p_strategic_type={args.p_strategic:.2f})")
    print(f"  Action rate among strategic gens: "
          f"{actual_action_rate:.3f} over {n_strat_cells} cells "
          f"(target p_act={args.p_act:.2f})")
    if n_acted_total > 0:
        active_markups = markup[did_strategize]
        print(f"  Markup when acting: mean={float(active_markups.mean()):.3f}, "
              f"p95={float(np.percentile(active_markups, 95)):.3f}, "
              f"max={float(active_markups.max()):.3f}")
    else:
        print("  No acting cells -- output will be effectively truthful.")

    # One-shot consistency check: do we successfully overwrite all G poly_cost rows?
    test_net = build_net(args.case)
    n_over = overwrite_poly_costs_from_npz(test_net, gen_bus, c0_npz, c1_npz, c2_npz)
    print(f"  Cost overwrite: {n_over}/{n_gen} poly_cost rows synced to PGLearn.")
    if n_over < n_gen:
        print("    (warning: some PGLearn gens have no pandapower cost row -- "
              "they'll keep zero cost. Investigate if you see weird OPF results.)")

    p_g_obs = np.zeros((n_scn, n_gen), dtype=np.float32)
    q_g_obs = np.zeros((n_scn, n_gen), dtype=np.float32)
    v_obs = np.full((n_scn, n_bus), np.nan, dtype=np.float32)
    theta_obs = np.full((n_scn, n_bus), np.nan, dtype=np.float32)
    cost_obs_true = np.full(n_scn, np.nan, dtype=np.float32)
    is_converged = np.zeros(n_scn, dtype=bool)

    t_start = time.perf_counter()
    for i, scn in enumerate(idx):
        net = build_net(args.case)
        overwrite_poly_costs_from_npz(net, gen_bus, c0_npz, c1_npz, c2_npz)

        # Apply this scenario's per-gen markup, keyed by bus.
        markup_by_bus = {int(gen_bus[g]): float(markup[i, g]) for g in range(n_gen)}
        apply_markup_to_costs(net, markup_by_bus)

        apply_scenario(net, pd_all[scn], qd_all[scn], load_bus, base_mva)

        try:
            pp.runopp(net, verbose=False)
            converged = bool(net.OPF_converged)
        except Exception:
            converged = False
        is_converged[i] = converged

        if converged:
            p_g_pu, q_g_pu = extract_dispatch(net, gen_bus, base_mva)
            v, th = extract_state(net, n_bus)
            p_g_obs[i] = p_g_pu
            q_g_obs[i] = q_g_pu
            v_obs[i] = v
            theta_obs[i] = th
            cost_obs_true[i] = reprice_at_true_cost(
                p_g_pu, c0_npz, c1_npz, c2_npz, base_mva
            )

        if (i + 1) % 50 == 0 or (i + 1) == n_scn:
            done = i + 1
            elapsed = time.perf_counter() - t_start
            eta = elapsed / done * (n_scn - done)
            n_conv = int(is_converged[:done].sum())
            print(f"  {done:>5}/{n_scn}  conv={n_conv}/{done}  "
                  f"elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    # ---- Save
    out_path = Path(args.out) if args.out else (
        Path(__file__).parent / "data" / f"{args.case}_strategic_a2.npz"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "strategy_model": np.array("A3"),
        "p_strategic_type": np.float32(args.p_strategic),
        "p_act": np.float32(args.p_act),
        "markup_mu": np.float32(args.markup_mu),
        "markup_sigma": np.float32(args.markup_sigma),
        "markup": markup,
        "is_strategic": is_strategic.astype(np.int8),
        "did_strategize": did_strategize.astype(np.int8),
        "scenario_idx": idx.astype(np.int32),
        "p_g_obs_pu": p_g_obs,
        "q_g_obs_pu": q_g_obs,
        "v_obs_pu": v_obs,
        "theta_obs_rad": theta_obs,
        "cost_obs_true": cost_obs_true,
        "is_converged": is_converged,
    }
    # Preserve every L0 / PGLearn key so downstream scripts don't have to keep
    # the original NPZ around.
    for k in (
        "base_mva", "gen_bus", "load_bus",
        "p_d_pu", "q_d_pu",
        "v_min_pu", "v_max_pu",
        "gen_pmin_pu", "gen_pmax_pu", "gen_qmin_pu", "gen_qmax_pu",
        "gen_cost_c0", "gen_cost_c1", "gen_cost_c2",
        "p_g_pu", "q_g_pu", "v_mag_pu", "theta_rad", "cost",
        "edge_index", "edge_attr", "edge_smax_pu", "bus_types",
    ):
        if k in data:
            payload[k] = data[k]

    np.savez(out_path, **payload)

    elapsed = time.perf_counter() - t_start
    print(f"\nSaved {out_path}")
    print(f"Total: {elapsed:.1f}s, {int(is_converged.sum())}/{n_scn} converged")


if __name__ == "__main__":
    main()
