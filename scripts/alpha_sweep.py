"""Grouped-CV RMSE of ridge for several values of alpha (sensitivity check).

Same model (sqrt target), features and 20 grouped splits as scripts/cv_repeated.py.
This curve uses the test folds, so it only shows how sensitive the error is to alpha;
the selection without bias is the nested CV in scripts/tune_models.py.

Output: results/alpha_sweep.csv (mean / std over seeds).

Usage:
    python scripts/alpha_sweep.py
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as clay_data
from cv_repeated import DATA_DIR, N_SPLITS, REPO_ROOT, evaluate, grouped_folds
from models import get_default_models

ALPHAS = (1, 3, 10, 30, 100)
N_REPEATS = 20


def main():
    ridge = get_default_models()["Ridge"]
    rows = []
    for kind in clay_data.KINDS:
        df, cols = clay_data.build_features(clay_data.load_dataset(DATA_DIR, kind), kind, "all")
        X, y = df[cols], df[clay_data.TARGET].to_numpy()
        groups = df[clay_data.CLAY].astype(str).to_numpy()
        for alpha in ALPHAS:
            model = clone(ridge).set_params(regressor__model__alpha=alpha)
            for seed in range(N_REPEATS):
                scores = evaluate(model, X, y, groups, grouped_folds(groups, N_SPLITS, seed))
                rows.append({"dataset": kind, "alpha": alpha, "rmse": scores["rmse"]})
    summary = (pd.DataFrame(rows).groupby(["dataset", "alpha"], sort=False)["rmse"]
               .agg(n_seeds="size", rmse_mean="mean", rmse_std="std").reset_index().round(3))
    summary.to_csv(REPO_ROOT / "results" / "alpha_sweep.csv", index=False)
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
