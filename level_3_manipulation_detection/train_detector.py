"""Train + cross-validate L3 detectors on the residual-based features.

Two heads, each with two model families:

  Head A: PER-GEN type detection      (X_per_gen, y_type)
    - LogisticRegression (interpretable, BBW-style baseline)
    - GradientBoostingClassifier (sklearn, no extra deps)

  Head B: PER-CELL action detection   (X_per_cell, y_action)
    - LogisticRegression
    - GradientBoostingClassifier

CV strategy:
  - Per-gen: small-n problem (case14 = 5 gens, case118 = 54 gens). Train across
    cases jointly: stack feature matrices, use leave-one-gen-out CV (LOGO).
    More signal, more variance per fold, but the only honest way to evaluate
    when each grid has so few generators.
  - Per-cell: large-n. Use GroupKFold(scenario), so the same scenario doesn't
    appear in both train and test.

Outputs:
  <data-path>/<run_name>/
    summary.json    -- AUROC, AUPRC, F1@best-thresh per head x model x case
    type_lr.pkl     -- pickled fitted LogReg for the type head
    type_gbt.pkl    -- pickled fitted GBT for the type head
    action_lr.pkl
    action_gbt.pkl

Run:
    python train_detector.py --cases case14 case118
    python train_detector.py --cases case14 --skip-action      # type only
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler


def load_features(case: str, data_path: Path) -> dict:
    npz = data_path / f"{case}_features.npz"
    if not npz.exists():
        raise SystemExit(f"Features NPZ not found: {npz}. Run compute_features.py.")
    f = dict(np.load(npz, allow_pickle=False))
    f["case"] = case
    return f


def stack_per_gen(features_per_case: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Stack per-gen feature matrices across cases. Pads gen indices for grouping."""
    Xs, ys, groups = [], [], []
    feat_names = features_per_case[0]["feat_names_gen"].tolist()
    for case_data in features_per_case:
        X = case_data["X_per_gen"]
        y = case_data["y_type"]
        g = np.arange(X.shape[0]) + len(groups)  # globally unique gen idx
        # ensure feature schemas match across cases
        names_here = case_data["feat_names_gen"].tolist()
        if names_here != feat_names:
            raise SystemExit(
                f"feat_names_gen mismatch on case={case_data['case']}; "
                f"all cases must use the same feature schema."
            )
        Xs.append(X)
        ys.append(y)
        groups.extend(g.tolist())
    return (
        np.concatenate(Xs, axis=0),
        np.concatenate(ys, axis=0),
        np.array(groups, dtype=np.int32),
        feat_names,
    )


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def _best_f1(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Return (best F1, threshold). Sweeps 21 evenly-spaced thresholds."""
    if len(np.unique(y_true)) < 2:
        return float("nan"), 0.5
    thresholds = np.linspace(y_score.min(), y_score.max(), 21)
    best = (-1.0, 0.5)
    for t in thresholds:
        pred = (y_score >= t).astype(np.int8)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best[0]:
            best = (f1, float(t))
    return best


def cv_evaluate(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_factory, splitter,
) -> dict:
    """Run grouped CV; return pooled out-of-fold metrics + fold-level breakdown."""
    y_score_oof = np.zeros_like(y, dtype=np.float64)
    y_pred_oof = np.zeros_like(y, dtype=np.int8)
    fold_metrics = []
    n_splits = splitter.get_n_splits(X, y, groups)
    for k, (tr, te) in enumerate(splitter.split(X, y, groups)):
        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = model_factory()
        clf.fit(Xtr, y[tr])
        if hasattr(clf, "predict_proba"):
            score = clf.predict_proba(Xte)[:, 1]
        else:
            score = clf.decision_function(Xte)
        y_score_oof[te] = score
        y_pred_oof[te] = (score >= 0.5).astype(np.int8)
        fold_metrics.append(
            {
                "fold": k,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "auroc": _safe_auroc(y[te], score),
                "auprc": _safe_auprc(y[te], score),
                "pos_rate_test": float(y[te].mean()) if len(te) > 0 else float("nan"),
            }
        )
    f1_best, thresh_best = _best_f1(y, y_score_oof)
    pooled = {
        "n": int(len(y)),
        "pos_rate": float(y.mean()),
        "auroc": _safe_auroc(y, y_score_oof),
        "auprc": _safe_auprc(y, y_score_oof),
        "f1_at_best_thresh": f1_best,
        "best_thresh": thresh_best,
        "n_splits": int(n_splits),
        "folds": fold_metrics,
    }
    return pooled, y_score_oof


def fit_full(model_factory, X: np.ndarray, y: np.ndarray):
    """Fit one model on the full data + return (scaler, fitted_model)."""
    scaler = StandardScaler().fit(X)
    clf = model_factory()
    clf.fit(scaler.transform(X), y)
    return scaler, clf


def lr_factory():
    return LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")


def gbt_factory():
    return GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["case14", "case118"],
                        help="Cases to include in the joint training set.")
    parser.add_argument("--data-path", default="data")
    parser.add_argument("--run-name", default=None,
                        help="Subdir under data-path for outputs. "
                             "Default: detector_<cases>_<timestamp>.")
    parser.add_argument("--skip-action", action="store_true",
                        help="Skip per-cell action head (faster for smoke).")
    parser.add_argument("--max-cells", type=int, default=200_000,
                        help="Cap per-cell training cells (random subsample). "
                             "GBT is slow on millions of rows; 200k is plenty.")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    if args.run_name:
        run_name = args.run_name
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        run_name = f"detector_{'-'.join(args.cases)}_{ts}"
    out_dir = data_path / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {out_dir}")

    # ---- Load all cases
    feats = []
    for c in args.cases:
        f = load_features(c, data_path)
        print(f"  {c}: X_per_gen={f['X_per_gen'].shape}, "
              f"X_per_cell={f['X_per_cell'].shape}, "
              f"pos_type={float(f['y_type'].mean()):.3f}, "
              f"pos_action={float(f['y_action'].mean()):.4f}")
        feats.append(f)

    summary = {"cases": args.cases, "results": {}}

    # ---- Head A: per-gen type
    print("\n=== Head A: PER-GEN type detection ===")
    Xg, yg, groups_g, names_g = stack_per_gen(feats)
    print(f"  stacked: X={Xg.shape}, y pos_rate={float(yg.mean()):.3f}")

    if len(np.unique(yg)) < 2 or yg.sum() < 2:
        print("  Skipping: need at least 2 positive and 2 negative gens.")
    else:
        logo = LeaveOneGroupOut()
        # LOGO would mean N folds. For >50 gens that's already a lot of fits.
        # If groups too many, fall back to GroupKFold(5).
        if logo.get_n_splits(Xg, yg, groups_g) > 12:
            splitter_g = GroupKFold(n_splits=5)
            print("  CV: GroupKFold(5) by gen (LOGO would be too many folds).")
        else:
            splitter_g = logo
            print("  CV: LeaveOneGroupOut by gen.")

        for name, factory in [("lr", lr_factory), ("gbt", gbt_factory)]:
            t0 = time.time()
            pooled, y_score = cv_evaluate(Xg, yg, groups_g, factory, splitter_g)
            print(f"  {name.upper()}: AUROC={pooled['auroc']:.3f}, "
                  f"AUPRC={pooled['auprc']:.3f}, "
                  f"F1@best={pooled['f1_at_best_thresh']:.3f}  "
                  f"({time.time()-t0:.1f}s)")
            scaler, clf = fit_full(factory, Xg, yg)
            with open(out_dir / f"type_{name}.pkl", "wb") as fh:
                pickle.dump({"scaler": scaler, "clf": clf,
                             "feat_names": names_g}, fh)
            summary["results"].setdefault("type", {})[name] = pooled

    # ---- Head B: per-cell action
    if not args.skip_action:
        print("\n=== Head B: PER-CELL action detection ===")
        # Stack across cases; gens within case keep their own indices but we use
        # scenario_idx as the group, since per-cell labels are per scenario-gen.
        # Concatenate: build a per-case combined dataset with (S*G, F_cell).
        Xc_list, yc_list, group_scn_list = [], [], []
        offset = 0
        for f in feats:
            Xc = f["X_per_cell"]; yc = f["y_action"]; gs = f["group_scn"].astype(np.int64) + offset
            Xc_list.append(Xc); yc_list.append(yc); group_scn_list.append(gs)
            offset = int(gs.max()) + 1
        Xc = np.concatenate(Xc_list, axis=0)
        yc = np.concatenate(yc_list, axis=0)
        groups_c = np.concatenate(group_scn_list, axis=0)
        print(f"  stacked: X={Xc.shape}, y pos_rate={float(yc.mean()):.4f}")

        # Subsample cells (preserve class balance) to keep GBT tractable
        if Xc.shape[0] > args.max_cells:
            rng = np.random.default_rng(0)
            pos = np.where(yc == 1)[0]
            neg = np.where(yc == 0)[0]
            keep_pos = rng.choice(pos, size=min(args.max_cells // 2, len(pos)), replace=False)
            keep_neg = rng.choice(neg, size=args.max_cells - len(keep_pos), replace=False)
            keep = np.concatenate([keep_pos, keep_neg])
            rng.shuffle(keep)
            Xc = Xc[keep]; yc = yc[keep]; groups_c = groups_c[keep]
            print(f"  subsampled to {len(yc)} cells, pos rate now {float(yc.mean()):.4f}")

        if len(np.unique(yc)) < 2:
            print("  Skipping action head: only one class in subsample.")
        else:
            splitter_c = GroupKFold(n_splits=5)
            for name, factory in [("lr", lr_factory), ("gbt", gbt_factory)]:
                t0 = time.time()
                pooled, _ = cv_evaluate(Xc, yc, groups_c, factory, splitter_c)
                print(f"  {name.upper()}: AUROC={pooled['auroc']:.3f}, "
                      f"AUPRC={pooled['auprc']:.3f}, "
                      f"F1@best={pooled['f1_at_best_thresh']:.3f}  "
                      f"({time.time()-t0:.1f}s)")
                scaler, clf = fit_full(factory, Xc, yc)
                with open(out_dir / f"action_{name}.pkl", "wb") as fh:
                    pickle.dump({"scaler": scaler, "clf": clf,
                                 "feat_names": feats[0]["feat_names_cell"].tolist()}, fh)
                summary["results"].setdefault("action", {})[name] = pooled
    else:
        print("\nSkipping per-cell action head (--skip-action).")

    # ---- Save summary
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
