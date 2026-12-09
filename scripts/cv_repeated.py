"""Repeated cross-validation benchmark for the calcination and milling R3 models.

One split gives a noisy RMSE (fold-to-fold spread of 20-35 J/g), so the split is
repeated over several seeds. Every model sees the same folds for a given seed,
so models are compared with paired differences to a reference model (Ridge).

Splits:
  grouped  K folds over parent_clay_id (no clay in both train and test)
  random   shuffled KFold over rows (clay leakage, reference for the report)
  loso     leave-one-source-out over reference (deterministic, run once)

Outputs in results/: cv_repeated_raw.csv (one row per run) and
cv_repeated_summary.csv (mean / std over seeds, paired comparison to Ridge).
With --missing-indicators (ablation), the files get the suffix _with_indicators.

Usage:
    python scripts/cv_repeated.py
    python scripts/cv_repeated.py --datasets calcination --feature-sets all --n-repeats 50
    python scripts/cv_repeated.py --missing-indicators
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as clay_data
from models import get_default_models

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SPLITS = ("grouped", "random", "loso")
N_SPLITS = 5


def grouped_folds(groups, n_splits, seed):
    """Shuffle the clays, then put each one in the fold with the fewest rows."""
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    fold_rows = np.zeros(n_splits, dtype=int)
    fold_of = {}
    for i in rng.permutation(len(uniq)):
        k = int(np.argmin(fold_rows))
        fold_of[uniq[i]] = k
        fold_rows[k] += counts[i]
    fold_id = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(fold_id != k), np.flatnonzero(fold_id == k)) for k in range(n_splits)]


def make_folds(split, X, groups, sources, seed):
    if split == "grouped":
        return grouped_folds(groups, N_SPLITS, seed)
    if split == "random":
        return list(KFold(N_SPLITS, shuffle=True, random_state=seed).split(X))
    return list(LeaveOneGroupOut().split(X, groups=sources))


def evaluate(model, X, y, groups, folds):
    oof = np.empty(len(y))
    leaked = 0
    for train, test in folds:
        oof[test] = clone(model).fit(X.iloc[train], y[train]).predict(X.iloc[test])
        leaked += np.isin(groups[test], groups[train]).sum()
    return {
        "rmse": np.sqrt(mean_squared_error(y, oof)),
        "r2": r2_score(y, oof),
        "leaked_test_rows_pct": 100 * leaked / len(y),
    }


def run(datasets, feature_sets, splits, n_repeats, missing_indicators=False):
    models = get_default_models()
    rows = []
    for kind in datasets:
        base = clay_data.load_dataset(DATA_DIR, kind)
        for fs in feature_sets:
            df, cols = clay_data.build_features(base, kind, fs, missing_indicators)
            X, y = df[cols], df[clay_data.TARGET].to_numpy()
            groups = df[clay_data.CLAY].astype(str).to_numpy()
            sources = df[clay_data.SOURCE].astype(str).to_numpy()
            for split in splits:
                seeds = [-1] if split == "loso" else range(n_repeats)
                for seed in seeds:
                    folds = make_folds(split, X, groups, sources, seed)
                    for name, model in models.items():
                        rows.append({"dataset": kind, "feature_set": fs, "split": split,
                                     "seed": seed, "model": name,
                                     **evaluate(model, X, y, groups, folds)})
                print(f"done: {kind} | {fs} | {split}", flush=True)
    return pd.DataFrame(rows)


def summarise(raw):
    keys = ["dataset", "feature_set", "split", "model"]
    ref = raw[raw["model"] == "Ridge"][keys[:3] + ["seed", "rmse"]]
    raw = raw.merge(ref, on=keys[:3] + ["seed"], suffixes=("", "_ref"))
    raw["delta_vs_ridge"] = raw["rmse"] - raw["rmse_ref"]
    raw["beats_ridge"] = 100 * (raw["delta_vs_ridge"] < 0)
    return (raw.groupby(keys, sort=False)
               .agg(n_seeds=("seed", "size"), rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                    r2_mean=("r2", "mean"),
                    leaked_test_rows_pct=("leaked_test_rows_pct", "mean"),
                    delta_vs_ridge_mean=("delta_vs_ridge", "mean"),
                    delta_vs_ridge_std=("delta_vs_ridge", "std"),
                    beats_ridge_pct=("beats_ridge", "mean"))
               .reset_index().round(3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(clay_data.KINDS))
    p.add_argument("--feature-sets", nargs="+", default=list(clay_data.FEATURE_SETS))
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--n-repeats", type=int, default=20)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--missing-indicators", action="store_true",
                   help="add missingness indicators (ablation; off by default)")
    args = p.parse_args()

    raw = run(args.datasets, args.feature_sets, args.splits, args.n_repeats, args.missing_indicators)
    summary = summarise(raw)
    suffix = "_with_indicators" if args.missing_indicators else ""
    args.out_dir.mkdir(exist_ok=True)
    raw.to_csv(args.out_dir / f"cv_repeated_raw{suffix}.csv", index=False)
    summary.to_csv(args.out_dir / f"cv_repeated_summary{suffix}.csv", index=False)
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
