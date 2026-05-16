"""Distribution-of-data figures for the OPF dataset.

Produces two slide-ready PNG sets per case (case14/30/57/118):

  Story A — "smooth inputs, structured outputs"
      A 2x2 panel:
        (top-left)  total system active load (input) + Gaussian fit
        (top-right) one per-load active demand (input)
        (bot-left)  one marginal generator's dispatch (output)
        (bot-right) one bus voltage magnitude (output) with its bounds

  Story B — "generator dispatch as a Gaussian mixture"
      Up to a 2x2 panel of representative generators per case. For each gen,
      fit a Gaussian Mixture (K=1..4 chosen by BIC) on the dispatch samples,
      overlay total density + per-component curves, annotate the fraction of
      mass at P_min and P_max so the saturation regimes are obvious.

Outputs land in ./figures/ next to this script.

Usage (from this directory):
    python make_distribution_plots.py
or specific cases:
    python make_distribution_plots.py --cases case14 case118
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.mixture import GaussianMixture


CASES = ["case14", "case30", "case57", "case118"]

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
OUT_DIR = SCRIPT_DIR / "figures"

# Slide-friendly defaults: large fonts, clean white background.
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

INPUT_COLOR = "#4C78A8"   # blue
OUTPUT_COLOR = "#E45756"  # red
COMPONENT_COLORS = ["#54A24B", "#F58518", "#72B7B2", "#B279A2"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_case(case: str) -> dict:
    path = DATA_DIR / f"{case}_pglearn_opf.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset {path}. Run PGLearn ingestion first.")
    return np.load(path)


def gaussian_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sigma = max(sigma, 1e-9)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def _histogram_bin_count(values: np.ndarray, *, max_bins: int = 80) -> int:
    """numpy/matplotlib histogram needs a nonempty value range except when bins == 1."""
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1
    lo, hi = float(np.min(x)), float(np.max(x))
    return 1 if hi <= lo else max_bins


def fit_best_gmm(x: np.ndarray, k_max: int = 4) -> tuple[GaussianMixture, int]:
    """Fit GMMs with K=1..k_max components and return the BIC-best one."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    best_gmm: GaussianMixture | None = None
    best_bic = np.inf
    best_k = 1
    for k in range(1, k_max + 1):
        try:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=0,
                max_iter=300,
                reg_covar=1e-6,
                n_init=2,
            ).fit(x)
        except Exception:
            continue
        bic = gmm.bic(x)
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm
            best_k = k
    assert best_gmm is not None, "GMM fit failed for all K."
    return best_gmm, best_k


# ---------------------------------------------------------------------------
# Story A: smooth inputs vs structured outputs
# ---------------------------------------------------------------------------

def _pick_marginal_generator(data) -> int:
    """Pick a generator whose dispatch is interior, not pinned at a limit."""
    pg = data["p_g_pu"]
    pmin = data["gen_pmin_pu"]
    pmax = data["gen_pmax_pu"]
    spread = pmax - pmin
    valid = spread > 0.05

    stds = pg.std(axis=0)
    means = pg.mean(axis=0)
    # closer to 0.5 = mostly interior; closer to 0/1 = saturated low/high
    rel_pos = np.where(spread > 0, (means - pmin) / np.maximum(spread, 1e-9), 0.5)
    interior_score = 1.0 - np.abs(rel_pos - 0.5) * 2.0  # 1 = interior, 0 = at edge
    score = stds * np.where(valid, 1.0, 0.0) * np.maximum(interior_score, 0.1)
    return int(np.argmax(score))


def _pick_binding_bus(data) -> int:
    """Pick a bus whose voltage piles up against a bound."""
    vm = data["v_mag_pu"]
    vmin = data["v_min_pu"]
    vmax = data["v_max_pu"]
    eps = 1e-3
    frac_at_max = (vm > vmax - eps).mean(axis=0)
    frac_at_min = (vm < vmin + eps).mean(axis=0)
    binding = np.maximum(frac_at_max, frac_at_min)
    stds = vm.std(axis=0)
    # prefer buses with non-trivial spread AND meaningful binding mass
    score = binding + 0.5 * stds
    # avoid degenerate buses (constant voltage)
    score[stds < 1e-5] = -1
    idx = int(np.argmax(score))
    if score[idx] < 0:
        # Voltages essentially flat everywhere for this corpus — avoid argmax([-1,..., -1])->0
        return int(np.argmax(stds))
    return idx


def make_story_a(case: str, data, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # --- (a) total system active load -------------------------------------
    total_load = data["p_d_pu"].sum(axis=1)
    ax = axes[0, 0]
    ax.hist(total_load, bins=_histogram_bin_count(total_load), density=True,
            color=INPUT_COLOR, edgecolor="white", alpha=0.85)
    mu, sigma = float(total_load.mean()), float(total_load.std())
    xs = np.linspace(total_load.min(), total_load.max(), 400)
    ax.plot(xs, gaussian_pdf(xs, mu, sigma), color="black", lw=2.0,
            label=fr"Gaussian fit ($\mu={mu:.2f},\ \sigma={sigma:.2f}$)")
    ax.set_xlabel("Total active load $\\sum_k P_{d,k}$ (pu)")
    ax.set_ylabel("Density")
    ax.set_title("(a) System-wide load — INPUT (we sample this)")
    ax.legend(loc="upper right", frameon=False)

    # --- (b) one per-load active demand -----------------------------------
    pd = data["p_d_pu"]
    # pick the load with the highest mean — cleanest, most representative
    load_idx = int(pd.mean(axis=0).argmax())
    pd_k = pd[:, load_idx]
    ax = axes[0, 1]
    ax.hist(pd_k, bins=_histogram_bin_count(pd_k), density=True,
            color=INPUT_COLOR, edgecolor="white", alpha=0.85)
    ax.set_xlabel(f"Active demand at load {load_idx} (pu)")
    ax.set_ylabel("Density")
    ax.set_title(f"(b) Single load {load_idx} — INPUT (PGLearn-perturbed)")

    # --- (c) marginal generator dispatch ----------------------------------
    pg = data["p_g_pu"]
    pmin = data["gen_pmin_pu"]
    pmax = data["gen_pmax_pu"]
    g = _pick_marginal_generator(data)
    pg_g = pg[:, g]
    ax = axes[1, 0]
    ax.hist(pg_g, bins=_histogram_bin_count(pg_g), density=True,
            color=OUTPUT_COLOR, edgecolor="white", alpha=0.85)
    ax.axvline(float(pmin[g]), color="black", linestyle="--", lw=1.4,
               label=fr"$P_{{\min}}={float(pmin[g]):.2f}$")
    ax.axvline(float(pmax[g]), color="black", linestyle="--", lw=1.4,
               label=fr"$P_{{\max}}={float(pmax[g]):.2f}$")
    ax.set_xlabel(f"Active dispatch of generator {g} (pu)")
    ax.set_ylabel("Density")
    ax.set_title(f"(c) Generator {g} dispatch — OUTPUT (OPF-produced)")
    ax.legend(loc="best", frameon=False)

    # --- (d) bus voltage with binding bound -------------------------------
    vm = data["v_mag_pu"]
    vmin = data["v_min_pu"]
    vmax = data["v_max_pu"]
    b = _pick_binding_bus(data)
    vm_b = vm[:, b]
    ax = axes[1, 1]
    ax.hist(vm_b, bins=_histogram_bin_count(vm_b), density=True,
            color=OUTPUT_COLOR, edgecolor="white", alpha=0.85)
    ax.axvline(float(vmin[b]), color="black", linestyle="--", lw=1.4,
               label=fr"$V_{{\min}}={float(vmin[b]):.2f}$")
    ax.axvline(float(vmax[b]), color="black", linestyle="--", lw=1.4,
               label=fr"$V_{{\max}}={float(vmax[b]):.2f}$")
    ax.set_xlabel(f"Voltage magnitude at bus {b} (pu)")
    ax.set_ylabel("Density")
    ax.set_title(f"(d) Bus {b} voltage — OUTPUT (OPF-produced)")
    ax.legend(loc="best", frameon=False)

    fig.suptitle(
        f"{case}: smooth inputs, structured outputs",
        fontsize=15, fontweight="bold", y=0.995,
    )
    fig.text(
        0.5, 0.955,
        "Top row: what we feed the OPF (broad, smooth distributions). "
        "Bottom row: what the OPF returns (truncation, saturation, mass on bounds).",
        ha="center", va="top", fontsize=10, color="#444444",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Story B: GMM fits on per-generator dispatch
# ---------------------------------------------------------------------------

def _select_generators_for_gmm(data, n_max: int = 4) -> list[int]:
    """Pick up to n_max real generators with the most non-trivial dispatch spread."""
    pg = data["p_g_pu"]
    pmin = data["gen_pmin_pu"]
    pmax = data["gen_pmax_pu"]
    spread = pmax - pmin
    stds = pg.std(axis=0)
    valid = (spread > 0.05) & (stds > 1e-3)
    candidates = np.where(valid)[0]
    if len(candidates) == 0:
        return []
    order = candidates[np.argsort(-stds[candidates])]
    return [int(g) for g in order[:n_max]]


def _plot_gmm_panel(ax, x: np.ndarray, pmin: float, pmax: float,
                    gen_idx: int, c1: float) -> None:
    """One generator panel: histogram + total GMM density + per-component curves."""
    gmm, k = fit_best_gmm(x, k_max=4)

    # histogram
    span = max(pmax - pmin, x.std() * 4, 0.01)
    lo = min(pmin - 0.05 * span, x.min() - 0.02 * span)
    hi = max(pmax + 0.05 * span, x.max() + 0.02 * span)
    ax.hist(x, bins=70, density=True, color="#9DB7D6", edgecolor="white",
            alpha=0.85, range=(lo, hi))

    # GMM curves
    xs = np.linspace(lo, hi, 600)
    total = np.exp(gmm.score_samples(xs.reshape(-1, 1)))
    for j in range(gmm.n_components):
        mu = float(gmm.means_[j, 0])
        sigma = float(np.sqrt(gmm.covariances_[j, 0, 0]))
        w = float(gmm.weights_[j])
        c = COMPONENT_COLORS[j % len(COMPONENT_COLORS)]
        ax.plot(xs, w * gaussian_pdf(xs, mu, sigma), "--", color=c, lw=1.4,
                alpha=0.95,
                label=fr"$w_{j+1}={w:.2f},\ \mu={mu:.2f},\ \sigma={sigma:.2f}$")
    ax.plot(xs, total, color="black", lw=2.0, label=f"K={k} mixture")

    # bounds
    ax.axvline(pmin, color="#666666", linestyle=":", lw=1.0, alpha=0.7)
    ax.axvline(pmax, color="#666666", linestyle=":", lw=1.0, alpha=0.7)

    # saturation annotation
    eps = 0.005 * max(pmax - pmin, 1e-3)
    frac_at_min = float((x < pmin + eps).mean())
    frac_at_max = float((x > pmax - eps).mean())
    ax.text(
        0.97, 0.97,
        f"{frac_at_max:.0%} @ $P_{{\\max}}$\n{frac_at_min:.0%} @ $P_{{\\min}}$",
        transform=ax.transAxes, va="top", ha="right",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.9),
    )

    ax.set_xlim(lo, hi)
    ax.set_xlabel(f"$P_g$ for generator {gen_idx} (pu)")
    ax.set_ylabel("Density")
    ax.set_title(f"gen {gen_idx}  •  K={k} BIC-best  •  $c_1$={c1:.1f}")
    ax.legend(loc="upper left", frameon=False, fontsize=8)


def make_story_b(case: str, data, out_path: Path) -> None:
    selected = _select_generators_for_gmm(data, n_max=4)
    if not selected:
        print(f"  [{case}] no non-degenerate generators — skipping Story B.")
        return

    n = len(selected)
    if n >= 4:
        nrows, ncols = 2, 2
    elif n == 3:
        nrows, ncols = 1, 3
    elif n == 2:
        nrows, ncols = 1, 2
    else:
        nrows, ncols = 1, 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.3 * ncols, 4.6 * nrows))
    flat = np.array(axes).reshape(-1) if nrows * ncols > 1 else np.array([axes])

    pg = data["p_g_pu"]
    pmin = data["gen_pmin_pu"]
    pmax = data["gen_pmax_pu"]
    c1 = data["gen_cost_c1"]

    for ax, g in zip(flat, selected):
        _plot_gmm_panel(ax, pg[:, g], float(pmin[g]), float(pmax[g]), g, float(c1[g]))

    for ax in flat[n:]:
        ax.axis("off")

    fig.suptitle(
        f"{case}: per-generator dispatch as Gaussian mixtures",
        fontsize=15, fontweight="bold", y=0.995,
    )
    fig.text(
        0.5, 0.955,
        "Each generator's $P_g$ distribution is fit with a Gaussian mixture "
        "(K=1..4, chosen by BIC). Components correspond to operating regimes: "
        "saturated at $P_{\\max}$, saturated at $P_{\\min}$, or marginal/interior.",
        ha="center", va="top", fontsize=10, color="#444444",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=CASES,
                        help="Cases to plot (e.g. case14 case118)")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for case in args.cases:
        print(f"[{case}] loading...")
        data = load_case(case)
        a_path = out_dir / f"story_a_{case}.png"
        b_path = out_dir / f"story_b_{case}.png"
        print(f"  Story A -> {a_path.name}")
        make_story_a(case, data, a_path)
        print(f"  Story B -> {b_path.name}")
        make_story_b(case, data, b_path)

    print(f"\nAll figures written to {out_dir}")


if __name__ == "__main__":
    main()
