"""ML-OPF data-distribution figures for the L0 PGLearn datasets.

Visual idiom follows Park & Van Hentenryck (2023) "Compact Optimization Learning
for AC OPF", Fig. 2 -- the standard way the ML-OPF community visualizes dataset
distributions:

    Pool all (scenario, generator) pairs, normalize each generator's dispatch
    to [0, 1] within its own [P_min, P_max], then plot a single log-scale
    histogram. Spikes at 0 and 1 directly visualize "most values lie on their
    extreme limits" -- the central claim that motivates GNN/ML-OPF surrogates
    in the first place.

Per-case figure (1x3 horizontal, slide-shaped):
    [ generator dispatch ]  [ voltage magnitude ]  [ total active demand ]
        normalized,             normalized,            input-side, raw p.u.,
        log-y                   log-y                  marked with min/mean/max

Plus a single "all-cases overlay" figure stacking the dispatch histograms for
case14 / case30 / case57 / case118 on one axes -- the universality plot.

Run:
    python make_plots.py
Output:
    figs/distribution_<case>.png
    figs/distribution_all_cases.png

References:
- Park, S. & Van Hentenryck, P. "Compact Optimization Learning for AC Optimal
  Power Flow." IEEE Transactions on Power Systems (2023).
- Klamkin, M., Tanneau, M., Van Hentenryck, P. "PGLearn: An Open-Source
  Learning Toolkit for Optimal Power Flow." ICLR 2025.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CASES = ["case14", "case30", "case57", "case118"]
HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"
FIG_DIR = HERE / "figs"

# Park & Van Hentenryck use 50 bins on [0, 1] for the overlap histograms.
N_BINS = 50

# Single coherent palette: cool for inputs, warm for outputs, gray for context.
C_INPUT = "#3b6ea5"
C_DISPATCH = "#c1432d"
C_VOLTAGE = "#d8853b"
C_GRID = "0.85"
C_BOUND = "0.4"

# Distinct case colors for the overlay figure.
CASE_COLORS = {
    "case14": "#1f77b4",
    "case30": "#2ca02c",
    "case57": "#ff7f0e",
    "case118": "#d62728",
}


def load_case(case: str) -> dict:
    npz = np.load(DATA_DIR / f"{case}_pglearn_opf.npz")
    return {k: npz[k] for k in npz.files}


def normalized_dispatch(d: dict) -> np.ndarray:
    """Pool all (scenario, active-gen) pairs as (P_g - P_min) / (P_max - P_min).

    Excludes generators with P_max == P_min (reactive-only condensers in
    PGLearn case118 -- their P_g is identically zero). The returned vector is
    flat 1-D, clipped to [0, 1] to absorb tiny numerical overshoots from the
    solver (typically < 1e-6 above the bound).
    """
    p_g = d["p_g_pu"]
    pmin = d["gen_pmin_pu"]
    pmax = d["gen_pmax_pu"]
    rng = pmax - pmin
    keep = rng > 1e-6
    if not keep.any():
        return np.array([], dtype=np.float32)
    norm = (p_g[:, keep] - pmin[keep][None, :]) / rng[keep][None, :]
    return np.clip(norm.reshape(-1), 0.0, 1.0)


def normalized_voltage(d: dict) -> np.ndarray:
    """Pool all (scenario, bus) pairs as (V - V_min) / (V_max - V_min)."""
    v = d["v_mag_pu"]
    vmin = d["v_min_pu"]
    vmax = d["v_max_pu"]
    rng = vmax - vmin
    keep = rng > 1e-6
    if not keep.any():
        return np.array([], dtype=np.float32)
    norm = (v[:, keep] - vmin[keep][None, :]) / rng[keep][None, :]
    return np.clip(norm.reshape(-1), 0.0, 1.0)


def _annotate_bounds(ax, label_lo: str, label_hi: str) -> None:
    """Vertical bound markers + 'binding' labels at the two extremes."""
    ax.axvline(0.0, color=C_BOUND, lw=0.8, ls="--", alpha=0.7)
    ax.axvline(1.0, color=C_BOUND, lw=0.8, ls="--", alpha=0.7)
    ax.text(0.005, 0.97, f"binding\n{label_lo}", transform=ax.transAxes,
            ha="left", va="top", fontsize=8, color=C_BOUND)
    ax.text(0.995, 0.97, f"binding\n{label_hi}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=C_BOUND)


def plot_case(case: str, d: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # 1. Generator dispatch, normalized, log-y.
    ax = axes[0]
    g_norm = normalized_dispatch(d)
    ax.hist(g_norm, bins=N_BINS, range=(0, 1),
            color=C_DISPATCH, edgecolor="white", alpha=0.95, log=True)
    n_active = int((d["gen_pmax_pu"] - d["gen_pmin_pu"] > 1e-6).sum())
    n_g_total = int(d["gen_bus"].shape[0])
    pct_at_lo = float((g_norm < 0.01).mean()) * 100
    pct_at_hi = float((g_norm > 0.99).mean()) * 100
    ax.set_title(
        "generator dispatch  $(P_g - P_{\\min})\\,/\\,(P_{\\max} - P_{\\min})$",
        fontsize=11,
    )
    ax.set_xlabel("normalized dispatch")
    ax.set_ylabel("count (log)")
    ax.set_xlim(-0.02, 1.02)
    _annotate_bounds(ax, "$P_{\\min}$", "$P_{\\max}$")
    ax.text(0.5, 0.04,
            f"{n_active}/{n_g_total} active gens   "
            f"|   {pct_at_lo:.0f}% at $P_{{\\min}}$, "
            f"{pct_at_hi:.0f}% at $P_{{\\max}}$",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8, color="0.3",
            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                      ec=C_GRID, alpha=0.85))

    # 2. Voltage magnitude, normalized, log-y.
    ax = axes[1]
    v_norm = normalized_voltage(d)
    ax.hist(v_norm, bins=N_BINS, range=(0, 1),
            color=C_VOLTAGE, edgecolor="white", alpha=0.95, log=True)
    n_bus = int(d["bus_types"].shape[0])
    pct_at_lo = float((v_norm < 0.01).mean()) * 100
    pct_at_hi = float((v_norm > 0.99).mean()) * 100
    ax.set_title(
        "voltage magnitude  $(|V| - V_{\\min})\\,/\\,(V_{\\max} - V_{\\min})$",
        fontsize=11,
    )
    ax.set_xlabel("normalized voltage")
    ax.set_ylabel("count (log)")
    ax.set_xlim(-0.02, 1.02)
    _annotate_bounds(ax, "$V_{\\min}$", "$V_{\\max}$")
    ax.text(0.5, 0.04,
            f"{n_bus} buses   "
            f"|   {pct_at_lo:.0f}% at $V_{{\\min}}$, "
            f"{pct_at_hi:.0f}% at $V_{{\\max}}$",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8, color="0.3",
            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                      ec=C_GRID, alpha=0.85))

    # 3. Total active demand, raw p.u., linear-y.
    ax = axes[2]
    total_pd = d["p_d_pu"].sum(axis=1)
    ax.hist(total_pd, bins=60, color=C_INPUT, edgecolor="white", alpha=0.95)
    pd_min, pd_med, pd_max = total_pd.min(), np.median(total_pd), total_pd.max()
    for v, lab in [(pd_min, "min"), (pd_med, "median"), (pd_max, "max")]:
        ax.axvline(v, color=C_BOUND, lw=0.8, ls=":", alpha=0.7)
    ax.set_title("total active demand  $\\sum_i P_{d,i}$   (input)",
                 fontsize=11)
    ax.set_xlabel("aggregate demand (p.u.)")
    ax.set_ylabel("scenarios")
    spread_pct = (pd_max - pd_min) / pd_med * 100
    ax.text(0.5, 0.95,
            f"min={pd_min:.2f}   median={pd_med:.2f}   max={pd_max:.2f}\n"
            f"PGLearn sweeps a {spread_pct:.0f}% range of total demand",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="0.3",
            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                      ec=C_GRID, alpha=0.85))

    fig.suptitle(
        f"{case}:  ML-OPF data distribution  "
        f"(N={d['bus_types'].shape[0]}, "
        f"L={d['load_bus'].shape[0]}, "
        f"G={d['gen_bus'].shape[0]}, "
        f"S={d['p_d_pu'].shape[0]:,})",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_all_cases_overlay(per_case: dict[str, dict], out_path: Path) -> None:
    """Single figure: dispatch + voltage histograms overlaid across cases.

    Tells the universality story -- "outputs concentrate at constraint
    boundaries regardless of grid size."
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    for ax, key, title, lo_lab, hi_lab in [
        (axes[0], "g_norm",
         "generator dispatch (normalized)",
         "$P_{\\min}$", "$P_{\\max}$"),
        (axes[1], "v_norm",
         "voltage magnitude (normalized)",
         "$V_{\\min}$", "$V_{\\max}$"),
    ]:
        for case in CASES:
            samples = per_case[case][key]
            counts, edges = np.histogram(samples, bins=N_BINS,
                                         range=(0, 1), density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(centers, counts, color=CASE_COLORS[case],
                    lw=1.8, label=case, alpha=0.9)
            ax.fill_between(centers, counts, 0, color=CASE_COLORS[case],
                            alpha=0.06)
        ax.set_yscale("log")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("normalized value")
        ax.set_ylabel("density (log)")
        ax.set_title(title, fontsize=11)
        _annotate_bounds(ax, lo_lab, hi_lab)
        ax.legend(loc="upper center", fontsize=9, frameon=True, framealpha=0.85)

    fig.suptitle(
        "OPF outputs concentrate at constraint boundaries  —  "
        "consistent across grid sizes",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    print(f"data dir: {DATA_DIR}")
    print(f"fig  dir: {FIG_DIR}")

    per_case: dict[str, dict] = {}
    for case in CASES:
        npz_path = DATA_DIR / f"{case}_pglearn_opf.npz"
        if not npz_path.exists():
            print(f"  [skip] {case}: {npz_path} missing")
            continue
        d = load_case(case)
        plot_case(case, d, FIG_DIR / f"distribution_{case}.png")
        per_case[case] = {
            "g_norm": normalized_dispatch(d),
            "v_norm": normalized_voltage(d),
        }
        print(f"  [{case}]  wrote distribution_{case}.png   "
              f"(S={d['p_d_pu'].shape[0]:,}, "
              f"N={d['bus_types'].shape[0]}, "
              f"G={d['gen_bus'].shape[0]})")

    if len(per_case) == len(CASES):
        plot_all_cases_overlay(per_case, FIG_DIR / "distribution_all_cases.png")
        print(f"  [overlay]  wrote distribution_all_cases.png")


if __name__ == "__main__":
    main()
