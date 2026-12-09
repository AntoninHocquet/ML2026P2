"""Nested grouped cross-validation for hyperparameter tuning and positivity constraints.

Reuses scripts/data.py and the exact outer splits from scripts/cv_repeated.py
(5-fold grouped by parent_clay_id over 20 seeds, plus leave-one-source-out).
Hyperparameters are selected strictly inside each outer training fold via
repeated 5-fold grouped CV over parent_clay_id (no leakage, no selection bias).

Outputs in results/:
  - tuning_raw.csv          one row per (dataset, feature_set, split, seed, model)
  - tuning_summary.csv      mean / std metrics, negative-prediction counts, paired delta vs default Ridge
  - tuning_best_params.csv  hyperparameters selected on each outer fold
With --missing-indicators (ablation), the files get the suffix _with_indicators.

Usage:
    python scripts/tune_models.py
    python scripts/tune_models.py --datasets calcination --n-repeats 10
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as clay_data
from cv_repeated import DATA_DIR, REPO_ROOT, grouped_folds, make_folds
from models import get_default_models

INNER_SPLITS = 5
INNER_REPEATS_FAST = 5
INNER_REPEATS_TREE = 2
RIDGE_ALPHAS = [1.0, 2.0, 4.0, 7.0, 10.0, 15.0, 25.0, 40.0, 70.0]


class ClippedRegressor(BaseEstimator, RegressorMixin):
    """Wrap any regressor and clip predictions to [low, high]."""

    def __init__(self, estimator=None, low=0.0, high=None):
        self.estimator = estimator
        self.low = low
        self.high = high

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.estimator_.predict(X), self.low, self.high)


def _nonneg_sq(z):
    return np.square(np.maximum(z, 0.0))


def _make_ridge_pipe():
    return Pipeline([
        ("imputer", clay_data.make_imputer()),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0)),
    ])


def get_candidates():
    """Return dict of name -> (estimator, param_grid or None, refit_overrides or None, inner_repeats)."""
    defaults = get_default_models()
    ridge_pipe = _make_ridge_pipe()

    return {
        # Untuned baselines (raw linear Ridge + default tree models)
        "Ridge (default)": (ridge_pipe, None, None, 0),
        "Ridge (default, clip>=0)": (ClippedRegressor(estimator=ridge_pipe, low=0.0), None, None, 0),
        "RandomForest (default)": (
            Pipeline([
                ("imputer", clay_data.make_imputer()),
                ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1)),
            ]),
            None,
            None,
            0,
        ),
        "HistGradientBoosting (default)": (defaults["HistGradientBoosting"], None, None, 0),

        # Tuned versions of the existing models
        "Ridge (tuned)": (
            ridge_pipe,
            {"model__alpha": RIDGE_ALPHAS},
            None,
            INNER_REPEATS_FAST,
        ),
        "RandomForest (tuned)": (
            Pipeline([
                ("imputer", clay_data.make_imputer()),
                ("model", RandomForestRegressor(n_estimators=60, random_state=42, n_jobs=1)),
            ]),
            {
                "model__max_depth": [5, None],
                "model__min_samples_leaf": [1, 3],
                "model__max_features": ["sqrt", 0.6, 1.0],
            },
            {"model__n_estimators": 300},
            INNER_REPEATS_TREE,
        ),
        "HistGradientBoosting (tuned)": (
            HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, random_state=42),
            {
                "max_depth": [2, 3, 4],
                "min_samples_leaf": [5, 8],
                "l2_regularization": [0.0, 5.0],
            },
            {"max_iter": 200},
            INNER_REPEATS_TREE,
        ),

        # Positivity constraints / target transforms on tuned Ridge
        "Ridge (tuned, clip>=0)": (
            ClippedRegressor(estimator=ridge_pipe, low=0.0),
            {"estimator__model__alpha": RIDGE_ALPHAS},
            None,
            INNER_REPEATS_FAST,
        ),
        "Ridge (tuned, sqrt target)": (
            TransformedTargetRegressor(
                regressor=ridge_pipe, func=np.sqrt, inverse_func=_nonneg_sq, check_inverse=False
            ),
            {"regressor__model__alpha": RIDGE_ALPHAS},
            None,
            INNER_REPEATS_FAST,
        ),
        "Ridge (tuned, log target)": (
            TransformedTargetRegressor(
                regressor=ridge_pipe, func=np.log, inverse_func=np.exp, check_inverse=False
            ),
            {"regressor__model__alpha": RIDGE_ALPHAS},
            None,
            INNER_REPEATS_FAST,
        ),
    }


def _repeated_inner_cv(groups, n_repeats):
    n_inner = min(INNER_SPLITS, len(np.unique(groups)))
    folds = []
    for s in range(n_repeats):
        folds.extend(grouped_folds(groups, n_inner, seed=s))
    return folds


def _evaluate_fold(seed, fold_idx, train, test, X, y, groups):
    """Evaluate all candidate models on a single outer fold."""
    candidates = get_candidates()
    X_tr, y_tr, g_tr = X.iloc[train], y[train], groups[train]
    X_te = X.iloc[test]
    inner_cv_cache = {}

    preds = {}
    param_rows = []
    with threadpool_limits(limits=1):
        for name, (estimator, grid, refit_overrides, inner_repeats) in candidates.items():
            if grid is None:
                fitted = clone(estimator).fit(X_tr, y_tr)
            else:
                if inner_repeats not in inner_cv_cache:
                    inner_cv_cache[inner_repeats] = _repeated_inner_cv(g_tr, inner_repeats)
                search = GridSearchCV(
                    clone(estimator),
                    grid,
                    cv=inner_cv_cache[inner_repeats],
                    scoring="neg_root_mean_squared_error",
                    n_jobs=1,
                    refit=refit_overrides is None,
                )
                search.fit(X_tr, y_tr)
                if refit_overrides is None:
                    fitted = search.best_estimator_
                else:
                    fitted = clone(estimator).set_params(**search.best_params_, **refit_overrides)
                    fitted.fit(X_tr, y_tr)
                param_rows.append({
                    "seed": seed,
                    "fold": fold_idx,
                    "model": name,
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                })
            preds[name] = fitted.predict(X_te)
    return seed, fold_idx, test, preds, param_rows


def run(datasets, feature_sets, splits, n_repeats, n_jobs, missing_indicators=False):
    model_names = list(get_candidates().keys())
    all_rows = []
    all_params = []

    for kind in datasets:
        base = clay_data.load_dataset(DATA_DIR, kind)
        for fs in feature_sets:
            df, cols = clay_data.build_features(base, kind, fs, missing_indicators)
            X, y = df[cols], df[clay_data.TARGET].to_numpy()
            groups = df[clay_data.CLAY].astype(str).to_numpy()
            sources = df[clay_data.SOURCE].astype(str).to_numpy()

            for split in splits:
                t0 = time.time()
                seeds = [-1] if split == "loso" else list(range(n_repeats))
                tasks = [
                    (s, fold_idx, tr, te)
                    for s in seeds
                    for fold_idx, (tr, te) in enumerate(make_folds(split, X, groups, sources, s))
                ]
                fold_results = Parallel(n_jobs=n_jobs)(
                    delayed(_evaluate_fold)(s, fidx, tr, te, X, y, groups)
                    for s, fidx, tr, te in tasks
                )

                oofs = {s: {m: np.empty(len(y)) for m in model_names} for s in seeds}
                for s, fidx, te, preds, p_rows in fold_results:
                    for m, p in preds.items():
                        oofs[s][m][te] = p
                    for pr in p_rows:
                        all_params.append({"dataset": kind, "feature_set": fs, "split": split, **pr})

                for s in seeds:
                    for m in model_names:
                        oof = oofs[s][m]
                        all_rows.append({
                            "dataset": kind,
                            "feature_set": fs,
                            "split": split,
                            "seed": s,
                            "model": m,
                            "rmse": float(np.sqrt(mean_squared_error(y, oof))),
                            "mae": float(mean_absolute_error(y, oof)),
                            "r2": float(r2_score(y, oof)),
                            "n_neg": int((oof < 0).sum()),
                            "min_pred": float(oof.min()),
                        })
                print(
                    f"done: {kind} | {fs} | {split} ({len(seeds)} seeds, {len(tasks)} folds) in {time.time() - t0:.1f}s",
                    flush=True,
                )
    return pd.DataFrame(all_rows), pd.DataFrame(all_params)


def summarise(raw):
    keys = ["dataset", "feature_set", "split", "model"]
    ref = raw[raw["model"] == "Ridge (default)"][keys[:3] + ["seed", "rmse"]]
    raw = raw.merge(ref, on=keys[:3] + ["seed"], suffixes=("", "_ref"))
    raw["delta_vs_ridge"] = raw["rmse"] - raw["rmse_ref"]
    raw["beats_ridge"] = 100.0 * (raw["delta_vs_ridge"] < 0)
    return (
        raw.groupby(keys, sort=False)
        .agg(
            n_seeds=("seed", "size"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
            n_neg_mean=("n_neg", "mean"),
            min_pred_min=("min_pred", "min"),
            delta_vs_ridge_mean=("delta_vs_ridge", "mean"),
            delta_vs_ridge_std=("delta_vs_ridge", "std"),
            beats_ridge_pct=("beats_ridge", "mean"),
        )
        .reset_index()
        .round(3)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(clay_data.KINDS))
    p.add_argument("--feature-sets", nargs="+", default=["all"])
    p.add_argument("--splits", nargs="+", default=["grouped", "loso"])
    p.add_argument("--n-repeats", type=int, default=20)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--missing-indicators", action="store_true",
                   help="add missingness indicators (ablation; off by default)")
    args = p.parse_args()

    raw, best_params = run(args.datasets, args.feature_sets, args.splits, args.n_repeats, args.n_jobs,
                           args.missing_indicators)
    summary = summarise(raw)
    suffix = "_with_indicators" if args.missing_indicators else ""
    args.out_dir.mkdir(exist_ok=True)
    raw.to_csv(args.out_dir / f"tuning_raw{suffix}.csv", index=False)
    summary.to_csv(args.out_dir / f"tuning_summary{suffix}.csv", index=False)
    best_params.to_csv(args.out_dir / f"tuning_best_params{suffix}.csv", index=False)

    cols = [
        "dataset", "split", "model", "rmse_mean", "rmse_std",
        "mae_mean", "r2_mean", "n_neg_mean", "min_pred_min",
        "delta_vs_ridge_mean", "beats_ridge_pct",
    ]
    print(summary[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
