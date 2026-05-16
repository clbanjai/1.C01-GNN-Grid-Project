from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# -------------------------
# Aesthetic palette
# -------------------------
BG = "#F7F8FC"          # soft off-white / light lavender background
PANEL_BG = "#F7F8FC"
DEEP_PURPLE = "#1210A3" # title / main purple
MID_PURPLE = "#6C63D9"
LAVENDER = "#DCCBFF"
PALE_LAVENDER = "#EEE7FF"
GOLD = "#F2A51A"
PALE_GOLD = "#FFDDA3"
TEXT = "#111827"
MUTED = "#6B7280"
GRID = "#D9DCE8"

CASE_SOLVE_COLORS = {
    "case14": MID_PURPLE,
    "case118": GOLD,
}

CASE_SPEEDUP_COLORS = {
    "case14": MID_PURPLE,
    "case118": GOLD,
}

INFER_FACE = PALE_LAVENDER
INFER_EDGE = "#B7A6F2"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL_BG,
    "savefig.facecolor": BG,

    "axes.edgecolor": "#C9CBD6",
    "axes.labelcolor": TEXT,
    "axes.titlecolor": DEEP_PURPLE,

    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,

    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.color": TEXT,
    "ytick.color": TEXT,

    "legend.fontsize": 9,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.grid": True,
    "grid.color": GRID,
    "grid.alpha": 0.45,
    "grid.linewidth": 0.8,

    "font.family": "DejaVu Sans",
})


# Only the architectures you wanted
DISPLAY_MODELS = [
    ("linear", "Linear"),
    ("mlp", "MLP"),
    ("owerko", "Global GNN"),
    ("mpnn", "MPNN"),
]

DISPLAY_KEYS = [k for k, _ in DISPLAY_MODELS]
DISPLAY_NAMES = [v for _, v in DISPLAY_MODELS]

_GLOBAL_GNN_ALIASES = frozenset({"global_gnn", "global-gnn"})


def _canonical_model(raw: str) -> str:
    m = raw.strip().lower()
    if m in _GLOBAL_GNN_ALIASES:
        return "owerko"
    return m


def _load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def _case_numeric_id(blob: dict) -> int:
    raw = str(blob.get("case", "case0"))
    head = raw.split("_")[0]
    m = re.search(r"(\d+)$", head)
    return int(m.group(1)) if m else 0


def _case_name(blob: dict) -> str:
    raw = str(blob.get("case", "case"))
    return raw.split("_")[0]


def _model_summary_map(blob: dict) -> dict[str, dict]:
    out = {}

    for s in blob.get("summaries") or []:
        model = _canonical_model(s["model"])

        if model in DISPLAY_KEYS:
            out[model] = s

    return out


def _extract_case_metrics(blob: dict) -> dict:
    base = blob.get("baseline_summary") or {}
    model_map = _model_summary_map(blob)

    infer = []
    solve = []
    speedup = []

    flat_time = float(base.get("secs_mean", 0.0))

    for model in DISPLAY_KEYS:
        s = model_map.get(model)

        if s is None:
            infer.append(np.nan)
            solve.append(np.nan)
            speedup.append(np.nan)
            continue

        infer_s = float(s.get("infer_ms_per_scn", 0.0)) / 1000.0
        solve_s = float(s.get("solve_secs_mean", 0.0))
        total_s = infer_s + solve_s

        infer.append(infer_s)
        solve.append(solve_s)
        speedup.append(flat_time / total_s if total_s > 0 else np.nan)

    return {
        "case_name": _case_name(blob),
        "flat_time": flat_time,
        "infer": np.asarray(infer, dtype=float),
        "solve": np.asarray(solve, dtype=float),
        "speedup": np.asarray(speedup, dtype=float),
    }


def _annotate_stacked_bar(ax, x_center: float, infer: float, solve: float, ymax: float):
    total = infer + solve

    # Inference label at the bottom of the bar
    if np.isfinite(infer):
        y_inf = max(infer * 0.5, ymax * 0.035)
        ax.text(
            x_center,
            y_inf,
            f"inf\n{infer:.3f}s",
            ha="center",
            va="center",
            fontsize=7,
            color=TEXT,
        )

    # Solve label inside the main part of the bar
    if np.isfinite(solve):
        y_solve = infer + solve * 0.5
        ax.text(
            x_center,
            y_solve,
            f"solve\n{solve:.3f}s",
            ha="center",
            va="center",
            fontsize=7,
            color="white",
            fontweight="bold",
        )

    # Total label on top
    if np.isfinite(total):
        ax.text(
            x_center,
            total + ymax * 0.018,
            f"{total:.3f}s",
            ha="center",
            va="bottom",
            fontsize=8,
            color=DEEP_PURPLE,
            fontweight="bold",
        )


def plot_warmstart_figure(json_paths: list[Path], dpi: int = 200):
    if len(json_paths) != 2:
        raise ValueError("Please pass exactly 2 JSON files, for example case14 and case118.")

    blobs = [_load(p) for p in json_paths]
    blobs.sort(key=_case_numeric_id)

    case_data = [_extract_case_metrics(b) for b in blobs]

    fig, (ax_time, ax_speed) = plt.subplots(
        1,
        2,
        figsize=(14.5, 5.8),
        dpi=dpi,
    )

    x = np.arange(len(DISPLAY_NAMES))
    width = 0.34
    offsets = [-width / 2, width / 2]

    # -------------------------
    # Plot 1: compute time
    # -------------------------
    ymax_time = 0.0

    for cd in case_data:
        totals = cd["infer"] + cd["solve"]
        finite = totals[np.isfinite(totals)]

        if finite.size:
            ymax_time = max(ymax_time, float(np.max(finite)))

    ymax_time = max(ymax_time, 1e-6)

    for idx, cd in enumerate(case_data):
        case_name = cd["case_name"]
        solve_color = CASE_SOLVE_COLORS.get(
            case_name,
            MID_PURPLE if idx == 0 else GOLD,
        )

        xpos = x + offsets[idx]

        ax_time.bar(
            xpos,
            cd["infer"],
            width=width,
            color=INFER_FACE,
            edgecolor=INFER_EDGE,
            linewidth=0.8,
            zorder=3,
        )

        ax_time.bar(
            xpos,
            cd["solve"],
            bottom=cd["infer"],
            width=width,
            color=solve_color,
            edgecolor=solve_color,
            linewidth=0.8,
            zorder=3,
        )

        for xi, infer, solve in zip(xpos, cd["infer"], cd["solve"]):
            if np.isfinite(infer) and np.isfinite(solve):
                _annotate_stacked_bar(
                    ax_time,
                    xi,
                    float(infer),
                    float(solve),
                    ymax_time,
                )

    ax_time.set_xticks(x)
    ax_time.set_xticklabels(DISPLAY_NAMES)
    ax_time.set_ylabel("Mean time per scenario (s)")
    ax_time.set_title("Compute Time by Architecture", pad=15)
    ax_time.set_ylim(0, ymax_time * 1.25)

    time_legend = [
        mpatches.Patch(
            facecolor=INFER_FACE,
            edgecolor=INFER_EDGE,
            label="Inference",
        ),
        mpatches.Patch(
            facecolor=CASE_SOLVE_COLORS.get(case_data[0]["case_name"], MID_PURPLE),
            edgecolor=CASE_SOLVE_COLORS.get(case_data[0]["case_name"], MID_PURPLE),
            label=f"{case_data[0]['case_name']} solve",
        ),
        mpatches.Patch(
            facecolor=CASE_SOLVE_COLORS.get(case_data[1]["case_name"], GOLD),
            edgecolor=CASE_SOLVE_COLORS.get(case_data[1]["case_name"], GOLD),
            label=f"{case_data[1]['case_name']} solve",
        ),
    ]

    ax_time.legend(
        handles=time_legend,
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D8D5EA",
        framealpha=0.95,
    )

    # -------------------------
    # Plot 2: speedup
    # -------------------------
    for idx, cd in enumerate(case_data):
        case_name = cd["case_name"]
        color = CASE_SPEEDUP_COLORS.get(
            case_name,
            MID_PURPLE if idx == 0 else GOLD,
        )

        xpos = x + offsets[idx]

        bars = ax_speed.bar(
            xpos,
            cd["speedup"],
            width=width,
            color=color,
            edgecolor=color,
            linewidth=0.8,
            zorder=3,
            label=case_name,
            alpha=0.95,
        )

        for b, sp in zip(bars, cd["speedup"]):
            if np.isfinite(sp):
                ax_speed.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.025,
                    f"{sp:.2f}×",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=DEEP_PURPLE,
                    fontweight="bold",
                )

    ax_speed.axhline(
        1.0,
        color=DEEP_PURPLE,
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
    )

    ax_speed.set_xticks(x)
    ax_speed.set_xticklabels(DISPLAY_NAMES)
    ax_speed.set_ylabel("E2E speedup vs flat")
    ax_speed.set_title("Warm-Start Speedup vs Flat Solve", pad=15)

    all_speedups = np.concatenate(
        [cd["speedup"][np.isfinite(cd["speedup"])] for cd in case_data]
    )

    ymax_speed = max(
        1.05,
        float(np.max(all_speedups)) * 1.18 if all_speedups.size else 1.2,
    )

    ax_speed.set_ylim(0, ymax_speed)

    ax_speed.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D8D5EA",
        framealpha=0.95,
    )

    # Clean soft border color
    for ax in (ax_time, ax_speed):
        ax.spines["left"].set_color("#C9CBD6")
        ax.spines["bottom"].set_color("#C9CBD6")
        ax.tick_params(axis="both", which="both", length=0)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Warm-Started OPF Timing Comparison",
        fontsize=20,
        fontweight="bold",
        color=DEEP_PURPLE,
        y=1.03,
    )

    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Plot warm-start timing figure for 2 cases."
    )

    parser.add_argument(
        "json_files",
        nargs=2,
        type=Path,
        help="Two JSON files, e.g. case14 and case118.",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("runs/warmstart_2panel_case14_case118_aesthetic.png"),
    )

    parser.add_argument("--dpi", type=int, default=200)

    args = parser.parse_args()

    for p in args.json_files:
        if not p.is_file():
            raise SystemExit(f"Missing file: {p}")

    fig = plot_warmstart_figure(args.json_files, dpi=args.dpi)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()