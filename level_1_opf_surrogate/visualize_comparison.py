"""Visualize pooled evaluation metrics from ``evaluate.py`` output.

Reads ``comparison.csv`` or ``comparison.json`` (same schema as evaluate writes
under ``--runs-root``) and renders a slide-ready summary figure (panels A, B,
D, E: signed optimality gap; violation rates; feasibility / target distance;
total training time).

Usage (from ``level_1_opf_surrogate/``):

    python visualize_comparison.py
    python visualize_comparison.py --comparison runs_cloud/runs/comparison.csv \\
        --output figures/case_comparison.png --dpi 200

By default **Linear**, **MLP**, **Global GNN** (Owerko et al., ICASSP 2020;
``owerko`` / ``global_gnn``), and **edge-conditioned MPNN** are plotted. Pass
``--models all`` to include every row (e.g. GraphSAGE).

If ``comparison.csv`` omits a model (often ``owerko``) but sibling folders such
as ``case14_pglearn_owerko/`` hold checkpoints, **fill-missing is on by default**
and metrics are computed with the same code path as ``evaluate.py``. Disable with
``--no-fill-missing``, or regenerate the CSV with ``evaluate.py``. Use
``--data-path`` if configs still point at a cloud-only path.

If the table contains multiple ``case`` values, one PNG is written per case
(stem ``comparison_figure_<case>.png`` when the default output path is used).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import yaml

# Presentation defaults (aligned with level_0 visualizations).
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
})

# Distinct categorical colors; keyed by canonical model id (see ``_canonical_model``).
MODEL_PALETTE = {
    "linear": "#79706E",
    "mlp": "#4C78A8",
    "owerko": "#B279A2",
    "mpnn": "#E45756",
    "sage": "#54A24B",
}

# Bar order: non-spatial baselines, then Global GNN (adjacency-only + dense readout),
# then edge-conditioned MPNN (``MPNNModel`` in ``models.py``).
MODEL_ORDER_RANK = {"linear": 0, "mlp": 1, "owerko": 2, "mpnn": 3, "sage": 4}

# Canonical name for runs saved as ``global_gnn`` (see ``models.py``).
_GLOBAL_GNN_ALIASES = frozenset({"global_gnn", "global-gnn"})

# ``owerko`` implements the polynomial-filter + dense-readout architecture from Owerko, Gama,
# Ribeiro, "Optimal Power Flow Using Graph Neural Networks," ICASSP 2020  (``models.py``).
def _canonical_model(raw: str) -> str:
    m = raw.strip().lower()
    if m in _GLOBAL_GNN_ALIASES:
        return "owerko"
    return m


def _tick_label(canonical: str) -> str:
    """Axis tick text; contrasts Global GNN (Owerko) vs edge-conditioned MPNN."""
    if canonical == "owerko":
        return "Global GNN\n(Owerko et al. '20)"
    if canonical == "mpnn":
        return "MPNN\n(edge-conditioned)"
    if canonical == "sage":
        return "GraphSAGE"
    if canonical == "linear":
        return "Linear"
    if canonical == "mlp":
        return "MLP"
    return canonical.upper()


def _scatter_label(canonical: str) -> str:
    """Short point label for panel F (single line)."""
    if canonical == "owerko":
        return "Global GNN (Owerko '20)"
    if canonical == "mpnn":
        return "MPNN (edge-conditioned)"
    return _tick_label(canonical).replace("\n", " ")


def _load_comparison(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing comparison file: {path}")
    if path.suffix.lower() == ".json":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        df = pd.json_normalize(raw)
        df = df.rename(columns={c: c.replace(".", "_") for c in df.columns if "." in c})
        return df
    return pd.read_csv(path)


def _colors_for(canonical_ids: list[str]) -> list[str]:
    return [MODEL_PALETTE.get(m, "#888888") for m in canonical_ids]


def _parse_models_filter(spec: str) -> frozenset[str] | None:
    """None means plot every model row; else canonical ids."""
    s = spec.strip().lower()
    if s == "all":
        return None
    parts = {_canonical_model(p) for p in spec.replace(";", ",").split(",") if p.strip()}
    return frozenset(parts)


DEFAULT_SLIDE_MODELS = frozenset({"linear", "mlp", "owerko", "mpnn"})


def _warn_if_graph_baselines_missing(
    df: pd.DataFrame,
    requested: frozenset[str] | None,
    *,
    case_label: str | None = None,
) -> None:
    """When the default slide set is requested, nudge if Global GNN or MPNN lacks a row."""
    if requested is None or requested != DEFAULT_SLIDE_MODELS:
        return
    canon = df["model"].astype(str).map(_canonical_model)
    have = set(canon.unique().tolist())
    prefix = f"{case_label}: " if case_label else ""
    if "owerko" not in have:
        warnings.warn(
            f"{prefix}comparison has no `owerko`/`global_gnn` row — "
            "Global GNN (Owerko et al., ICASSP 2020) will not appear.",
            stacklevel=2,
        )
    if "mpnn" not in have:
        warnings.warn(
            f"{prefix}comparison has no `mpnn` row — edge-conditioned MPNN will not appear.",
            stacklevel=2,
        )


def apply_models_filter(df: pd.DataFrame, allowed: frozenset[str] | None) -> pd.DataFrame:
    if allowed is None:
        return df
    canon = df["model"].astype(str).map(_canonical_model)
    out = df.loc[canon.isin(allowed)].copy()
    if out.empty:
        raise ValueError(
            f"No rows left after --models filter {sorted(allowed)!r}. "
            "Use --models all or align names with csv (linear, mlp, owerko/mpnn/global_gnn, …)."
        )
    return out


def _ensure_evaluate_importable() -> None:
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _discover_run_dir(runs_root: Path, case_name: str, canonical_model: str) -> Path | None:
    """Mirror ``evaluate.py``: subdir with ``config.yaml`` matching ``case_name`` / ``model``."""
    canon = canonical_model.lower()
    hits: list[Path] = []
    if not runs_root.is_dir():
        return None
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        cfg_path = d / "config.yaml"
        if not cfg_path.is_file():
            continue
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("case_name") != case_name:
            continue
        if _canonical_model(str(cfg.get("model", ""))) != canon:
            continue
        hits.append(d)
    if len(hits) > 1:
        warnings.warn(
            f"Multiple run dirs under {runs_root} for case={case_name!r}, model={canon!r}; "
            f"using {hits[0].name!r}",
            stacklevel=2,
        )
    return hits[0] if hits else None


def augment_comparison_from_disk(
    df: pd.DataFrame,
    *,
    runs_root: Path,
    requested: frozenset[str] | None,
    device: str,
    data_path_override: str | None,
) -> pd.DataFrame:
    """Evaluate any ``requested`` model missing from ``df`` using checkpoints under ``runs_root``."""
    if requested is None or "case" not in df.columns:
        return df

    extras: list[dict] = []
    _ensure_evaluate_importable()
    import evaluate as ev  # noqa: E402
    from dataset import load_scenarios  # noqa: E402

    resolved_device = ev.pick_device(device)

    for case_name in sorted(df["case"].astype(str).unique()):
        subset = df.loc[df["case"].astype(str) == case_name]
        present = set(subset["model"].astype(str).map(_canonical_model))
        for m in sorted(requested):
            if m in present:
                continue
            run_dir = _discover_run_dir(runs_root, case_name, m)
            if run_dir is None:
                warnings.warn(
                    f"No run directory under {runs_root} matched case={case_name!r}, model={m!r}; "
                    f"skipping {_scatter_label(m)}.",
                    stacklevel=2,
                )
                continue
            cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
            if data_path_override:
                cfg = {**cfg, "data_path": data_path_override}
            data_dir = ev._effective_data_directory(str(cfg["data_path"]), data_path_override)
            npz = data_dir / f"{cfg['case_name']}_opf.npz"
            if not npz.exists():
                warnings.warn(
                    f"{run_dir.name}: missing dataset {npz}. "
                    "Pass --data-path to your Level-0 NPZ folder (parent of *_opf.npz).",
                    stacklevel=2,
                )
                continue
            data_list, meta = load_scenarios(npz)
            result = ev.evaluate_run(run_dir, data_list, meta, cfg, resolved_device)
            if int(result.get("n_eval") or 0) == 0:
                warnings.warn(
                    f"{run_dir.name}: evaluate_run returned n_eval=0 (missing checkpoints?).",
                    stacklevel=2,
                )
                continue
            extras.append(ev._flatten(result))

    if not extras:
        return df

    extra_df = pd.DataFrame(extras)
    print(f"Filled {len(extras)} missing model row(s) from checkpoints under {runs_root}.")
    return pd.concat([df, extra_df], ignore_index=True)


def plot_case_panels(case_df: pd.DataFrame) -> plt.Figure:
    df = case_df.copy()
    df["_canon"] = df["model"].astype(str).map(_canonical_model)
    df["_rk"] = df["_canon"].map(lambda m: MODEL_ORDER_RANK.get(m, 99))
    df = df.sort_values(["_rk", "_canon"]).drop(columns=["_rk"])
    canon_ids = df["_canon"].tolist()
    tick_labels = [_tick_label(m) for m in canon_ids]
    colors = _colors_for(canon_ids)
    x = np.arange(len(canon_ids))

    fig = plt.figure(figsize=(11.4, 7.35), constrained_layout=False)
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28,
                          left=0.08, right=0.97, top=0.93, bottom=0.09)

    case_name = str(df["case"].iloc[0]) if "case" in df.columns else ""
    fig.suptitle(
        f"{f' — {case_name}' if case_name else ''}",
        fontsize=14,
        fontweight="600",
        color="#111111",
    )

    width = 0.36

    # --- Panel A: signed optimality gap (mean vs heavy-tail) ---
    ax_a = fig.add_subplot(gs[0, 0])
    bars1 = ax_a.bar(x - width / 2, df["opt_gap_mean"], width,
                     label="mean gap", color=colors, edgecolor="white", linewidth=0.8)
    bars2 = ax_a.bar(x + width / 2, df["opt_gap_p95"], width,
                     label="gap p95", color=colors, edgecolor="white", linewidth=0.8,
                     alpha=0.55)
    for b in bars2:
        b.set_hatch("///")
    ax_a.axhline(0.0, color="#888888", linewidth=0.9, linestyle="-", alpha=0.85)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(tick_labels, fontweight="500", fontsize=8.5)
    ax_a.set_ylabel(r"gap $= (c_{\mathrm{pred}} - c^\star) / |c^\star|$")
    ax_a.set_title("(A) Cost optimality gap")
    h1 = mpatches.Patch(facecolor="#666666", edgecolor="white", label="mean")
    h2 = mpatches.Patch(facecolor="#666666", hatch="///", edgecolor="white",
                        alpha=0.55, label="p95")
    ax_a.legend(handles=[h1, h2], loc="upper right", framealpha=0.95)

    # --- Panel B: constraint violation rates ---
    ax_b = fig.add_subplot(gs[0, 1])
    w3 = width * 0.9
    ax_b.bar(x - w3, df["viol_V_rate"], w3, label=r"$|V|$", color="#72B7B2")
    ax_b.bar(x, df["viol_Pg_rate"], w3, label=r"$P_g$", color="#F58518")
    ax_b.bar(x + w3, df["viol_Qg_rate"], w3, label=r"$Q_g$", color="#9D755D")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(tick_labels, fontweight="500", fontsize=8.5)
    ax_b.set_ylabel("violation rate")
    ax_b.set_title("(B) Bound violation rate")
    ax_b.legend(loc="upper right", ncol=3, columnspacing=0.8)
    ax_b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    # --- Panel D: distance to feasibility / optimum ---
    ax_d = fig.add_subplot(gs[1, 0])
    ax_d.bar(x - width / 2, df["dist_feas_joint_mean"], width,
             label="dist to feasible box", color=colors,
             edgecolor="white", linewidth=0.8)
    bars_do = ax_d.bar(x + width / 2, df["dist_opt_joint_mean"], width,
                       label="dist to target $x^\star$",
                       color=colors, alpha=0.55, edgecolor="white",
                       linewidth=0.8, hatch="//")
    for b in bars_do:
        b.set_hatch("//")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(tick_labels, fontweight="500", fontsize=8.5)
    ax_d.set_ylabel(r"$L_2$ distance (pu)")
    ax_d.set_title("(D) Proximity Target")
    h3 = mpatches.Patch(facecolor="#666666", edgecolor="white", label="feas distance")
    h4 = mpatches.Patch(facecolor="#666666", hatch="//", alpha=0.55, edgecolor="white",
                        label=r"dist $x^\star$")
    ax_d.legend(handles=[h3, h4], loc="upper right", framealpha=0.95)

    # --- Panel E: training wall-clock only ---
    ax_e = fig.add_subplot(gs[1, 1])
    b_train = ax_e.bar(
        x,
        df["train_secs"],
        width=width * 1.85,
        color=colors,
        edgecolor="white",
        linewidth=0.85,
    )
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(tick_labels, fontweight="500", fontsize=8.5)
    ax_e.set_ylabel("train time (total over folds, s)")
    ax_e.set_title("(E) Training wall-clock")
    ax_e.bar_label(b_train, fmt="%.0f s", fontsize=7.5, padding=2)

    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot L1 model comparison charts.")
    ap.add_argument(
        "--comparison",
        type=str,
        default="runs/comparison.csv",
        help="Path to comparison.csv or comparison.json.",
    )
    ap.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output PNG path. Default: <comparison-dir>/comparison_figure.png",
    )
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument(
        "--models",
        type=str,
        default="linear,mlp,owerko,mpnn",
        help="Comma-separated model ids to include, or 'all'. "
             "global_gnn → Global GNN (Owerko et al., ICASSP 2020); "
             "mpnn → edge-conditioned MPNN (line impedances in messages).",
    )
    ap.add_argument(
        "--runs-root",
        type=str,
        default=None,
        help="Folder containing trained run dirs when filling CSV gaps "
             "(defaults to comparison file's directory).",
    )
    ap.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Override cfg ``data_path`` when evaluating missing models (fixes Modal paths).",
    )
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument(
        "--no-fill-missing",
        dest="fill_missing",
        action="store_false",
        help="Do not evaluate missing checkpoints to fill gaps in comparison.csv.",
    )
    ap.set_defaults(fill_missing=True)
    args = ap.parse_args()
    models_filter = _parse_models_filter(args.models)

    comp_path = Path(args.comparison)
    df = _load_comparison(comp_path)

    needed = (
        "model", "opt_gap_mean", "opt_gap_p95", "viol_V_rate", "viol_Pg_rate",
        "viol_Qg_rate",
        "dist_feas_joint_mean", "dist_opt_joint_mean", "train_secs",
    )
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"comparison table missing columns: {missing}")

    if "case" not in df.columns:
        df = df.assign(case="combined")

    runs_root = Path(args.runs_root) if args.runs_root else comp_path.resolve().parent
    if args.fill_missing and models_filter is not None:
        df = augment_comparison_from_disk(
            df,
            runs_root=runs_root,
            requested=models_filter,
            device=args.device,
            data_path_override=args.data_path,
        )

    df = apply_models_filter(df, models_filter)

    out_path = Path(args.output) if args.output else comp_path.parent / "comparison_figure.png"

    if "case" not in df.columns:
        df = df.assign(case="combined")
    groups = list(df.groupby("case", sort=False))

    for case_name, sub_raw in groups:
        sub = sub_raw.reset_index(drop=True)
        cl = str(case_name) if len(groups) > 1 else None
        _warn_if_graph_baselines_missing(sub, models_filter, case_label=cl)
        target = (
            out_path
            if len(groups) == 1
            else out_path.with_name(
                f"{out_path.stem}_{str(case_name).replace(' ', '_')}{out_path.suffix}"
            )
        )
        fig = plot_case_panels(sub)
        fig.savefig(target, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {target}")


if __name__ == "__main__":
    main()
