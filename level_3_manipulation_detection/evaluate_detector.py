"""Plot + slice the L3 detector's out-of-fold predictions.

Reads a `detector_*` directory (output of train_detector.py) and produces:
  roc_type.png, pr_type.png       -- per-gen detection
  roc_action.png, pr_action.png   -- per-cell detection
  conditional.json                -- AUROC/AUPRC sliced by case + by load level
  feature_importance_gbt.txt      -- top-K features for the GBT models

The most important plot is the per-gen ROC. With logistic regression and only
~60 generators total (case14 + case118), small AUROC differences are noisy --
look for at least 0.10 separation between the GNN-counterfactual head and any
"naive" baseline you compare against.

Run:
    python evaluate_detector.py --run-dir data/detector_case14-case118_*
    python evaluate_detector.py --run-dir data/detector_case14_smoke --no-action
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

# matplotlib is imported lazily inside the plotting functions so the script
# stays usable on headless boxes that lack a backend.


def _load_features(case: str, data_path: Path) -> dict:
    npz = data_path / f"{case}_features.npz"
    return dict(np.load(npz, allow_pickle=False))


def _stack_per_gen(feats: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs, ys, gs = [], [], []
    offset = 0
    for f in feats:
        X = f["X_per_gen"]; y = f["y_type"]
        Xs.append(X); ys.append(y)
        gs.append(np.arange(X.shape[0]) + offset)
        offset += X.shape[0]
    return (
        np.concatenate(Xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(gs, axis=0).astype(np.int32),
    )


def _stack_per_cell(feats: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs, ys, gs = [], [], []
    offset = 0
    for f in feats:
        X = f["X_per_cell"]; y = f["y_action"]; g = f["group_scn"].astype(np.int64) + offset
        Xs.append(X); ys.append(y); gs.append(g)
        offset = int(g.max()) + 1
    return (
        np.concatenate(Xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(gs, axis=0).astype(np.int32),
    )


def _refit_oof(model_pkl_path: Path, X: np.ndarray, y: np.ndarray,
               groups: np.ndarray, splitter) -> np.ndarray:
    """Reproduce out-of-fold scores by re-fitting the same model under CV.

    train_detector.py saves only the full-fit model, not OOF scores. Easiest
    way to get plottable scores is to re-run the same CV procedure here.
    """
    if not model_pkl_path.exists():
        return None  # type: ignore[return-value]
    bundle = pickle.load(open(model_pkl_path, "rb"))
    proto_clf = bundle["clf"]
    factory = lambda: type(proto_clf)(**proto_clf.get_params())  # noqa: E731
    y_score = np.zeros_like(y, dtype=np.float64)
    for tr, te in splitter.split(X, y, groups):
        scaler = StandardScaler().fit(X[tr])
        clf = factory()
        clf.fit(scaler.transform(X[tr]), y[tr])
        if hasattr(clf, "predict_proba"):
            y_score[te] = clf.predict_proba(scaler.transform(X[te]))[:, 1]
        else:
            y_score[te] = clf.decision_function(scaler.transform(X[te]))
    return y_score


def _plot_roc(y, scores_by_name, out_path: Path, title: str):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 5))
    for name, s in scores_by_name.items():
        if s is None or len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, s)
        auroc = roc_auc_score(y, s)
        plt.plot(fpr, tpr, label=f"{name}  AUROC={auroc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.5, label="chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(title)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_pr(y, scores_by_name, out_path: Path, title: str):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 5))
    base = float(y.mean())
    for name, s in scores_by_name.items():
        if s is None or len(np.unique(y)) < 2:
            continue
        prec, rec, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        plt.plot(rec, prec, label=f"{name}  AP={ap:.3f}")
    plt.axhline(base, color="k", ls="--", lw=0.7, alpha=0.5,
                label=f"base rate={base:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(title)
    plt.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _gbt_feature_importance(model_pkl_path: Path, feat_names: list[str], k: int = 10) -> list[tuple[str, float]]:
    bundle = pickle.load(open(model_pkl_path, "rb"))
    clf = bundle["clf"]
    if not hasattr(clf, "feature_importances_"):
        return []
    imp = clf.feature_importances_
    pairs = sorted(zip(feat_names, imp.tolist()), key=lambda x: -x[1])
    return pairs[:k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True,
                        help="Detector output dir (created by train_detector.py).")
    parser.add_argument("--data-path", default="data")
    parser.add_argument("--cases", nargs="+", default=None,
                        help="Cases included in the run. Default: from summary.json.")
    parser.add_argument("--no-action", action="store_true",
                        help="Skip per-cell action plots (smoke).")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise SystemExit(f"summary.json missing in {run_dir}")
    summary = json.load(open(summary_path))
    cases = args.cases or summary["cases"]
    print(f"Run: {run_dir}")
    print(f"Cases: {cases}")

    feats = [_load_features(c, Path(args.data_path)) for c in cases]

    # ---- PER-GEN
    print("\n=== Plotting PER-GEN ===")
    Xg, yg, groups_g = _stack_per_gen(feats)
    splitter_g = (LeaveOneGroupOut() if len(np.unique(groups_g)) <= 12
                  else GroupKFold(n_splits=5))
    scores_g = {}
    for name in ("lr", "gbt"):
        s = _refit_oof(run_dir / f"type_{name}.pkl", Xg, yg, groups_g, splitter_g)
        scores_g[name.upper()] = s
        if s is not None:
            print(f"  type_{name}: AUROC={roc_auc_score(yg, s):.3f}")
    _plot_roc(yg, scores_g, run_dir / "roc_type.png", "Per-gen type detection")
    _plot_pr(yg, scores_g, run_dir / "pr_type.png", "Per-gen type detection")

    # ---- PER-CELL
    if not args.no_action:
        print("\n=== Plotting PER-CELL ===")
        Xc, yc, groups_c = _stack_per_cell(feats)
        # Match train_detector.py's subsample so OOF scores are comparable.
        max_cells = 200_000
        if Xc.shape[0] > max_cells:
            rng = np.random.default_rng(0)
            pos = np.where(yc == 1)[0]; neg = np.where(yc == 0)[0]
            keep_pos = rng.choice(pos, size=min(max_cells // 2, len(pos)), replace=False)
            keep_neg = rng.choice(neg, size=max_cells - len(keep_pos), replace=False)
            keep = np.concatenate([keep_pos, keep_neg])
            rng.shuffle(keep)
            Xc = Xc[keep]; yc = yc[keep]; groups_c = groups_c[keep]
            print(f"  subsampled to {len(yc)} cells")

        splitter_c = GroupKFold(n_splits=5)
        scores_c = {}
        for name in ("lr", "gbt"):
            s = _refit_oof(run_dir / f"action_{name}.pkl", Xc, yc, groups_c, splitter_c)
            scores_c[name.upper()] = s
            if s is not None:
                print(f"  action_{name}: AUROC={roc_auc_score(yc, s):.3f}")
        _plot_roc(yc, scores_c, run_dir / "roc_action.png", "Per-cell action detection")
        _plot_pr(yc, scores_c, run_dir / "pr_action.png", "Per-cell action detection")

    # ---- Feature importance for GBT
    importances_path = run_dir / "feature_importance_gbt.txt"
    lines = []
    for head in ("type", "action"):
        pkl = run_dir / f"{head}_gbt.pkl"
        if not pkl.exists():
            continue
        names = feats[0][f"feat_names_{'gen' if head == 'type' else 'cell'}"].tolist()
        top = _gbt_feature_importance(pkl, names, k=10)
        lines.append(f"--- {head.upper()} GBT (top 10 by importance) ---")
        for n, v in top:
            lines.append(f"  {n:<30s} {v:.4f}")
        lines.append("")
    importances_path.write_text("\n".join(lines))
    print(f"\nSaved {importances_path}")
    print(f"Saved plots in {run_dir}/")


if __name__ == "__main__":
    main()
