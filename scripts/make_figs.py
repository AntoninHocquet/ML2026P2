"""Figures of the report, and the descriptive numbers quoted in its text.

Uses the same features (no missingness indicators), models and grouped folds as
scripts/cv_repeated.py. Run scripts/cv_repeated.py first: the ablation figure
reads results/cv_repeated_summary.csv.

Outputs in figs/: eda.pdf (Fig. 1), ablation.pdf (Fig. 2), parity.pdf (Fig. 3).

Usage:
    python scripts/make_figs.py
    python scripts/make_figs.py --out-dir path/to/report/figs
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as clay_data
from cv_repeated import DATA_DIR, N_SPLITS, REPO_ROOT, grouped_folds
from models import get_default_models

N_REPEATS = 20
LOW_PREDICTION = 50.0  # J/g, threshold used in the error analysis
TITLES = {"calcination": "Calcination", "mechanical": "Milling"}
COLORS = {"calcination": "#b6542d", "mechanical": "#226f91"}
MODEL_STYLE = {  # name in results/ -> (label, colour)
    "Dummy (mean)": ("Mean", "0.6"),
    "Ridge": ("Ridge", "#4c72b0"),
    "RandomForest": ("RF", "#55a868"),
    "HistGradientBoosting": ("HGB", "#c44e52"),
}
FEATURE_SET_LABELS = {"process": "process", "process+mineralogy": "+mineralogy", "all": "+oxides/LOI"}


def print_dataset_stats(kind, df):
    target = df[clay_data.TARGET]
    per_clay = df.groupby(clay_data.CLAY).size()
    composition = clay_data.MINERALOGY + clay_data.OXIDES
    print(f"\n{TITLES[kind]}: {len(df)} rows, {df[clay_data.CLAY].nunique()} clays, "
          f"{df[clay_data.SOURCE].nunique()} sources")
    print(f"  target {target.min():.0f}-{target.max():.0f} J/g, mean {target.mean():.0f}")
    print(f"  rows per clay: {per_clay.min()}-{per_clay.max()}, median {per_clay.median():.0f}")
    print(f"  complete mineralogy: {df[clay_data.MINERALOGY].notna().all(axis=1).sum()} rows; "
          f"no composition at all: {df[composition].isna().all(axis=1).sum()} rows")
    column, value = (("calcination_temp_c", 800) if kind == "calcination" else ("milling_time_min", 60))
    same = df.loc[df[column] == value, clay_data.TARGET]
    print(f"  heat at {column} = {value}: {same.min():.0f}-{same.max():.0f} J/g")


def plot_eda(datasets, path):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6), layout="constrained")
    for ax, kind, column in zip(axes, datasets, ["calcination_temp_c", "milling_time_min"]):
        df = datasets[kind]
        ax.scatter(df[column], df[clay_data.TARGET], s=6, alpha=0.6, c=COLORS[kind])
        ax.grid(alpha=0.2)
    axes[0].set(xlabel="Calcination temperature (°C)", ylabel="R$^3$ heat 7 d (J/g)")
    axes[1].set(xscale="log", xlabel="Milling time (min, log)")
    fig.savefig(path)
    plt.close(fig)


def plot_ablation(summary, path):
    summary = summary[summary["split"] == "grouped"]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0), layout="constrained")
    x = np.arange(len(FEATURE_SET_LABELS))
    for ax, kind in zip(axes, clay_data.KINDS):
        for j, (name, (label, color)) in enumerate(MODEL_STYLE.items()):
            rows = summary[(summary["dataset"] == kind) & (summary["model"] == name)]
            rows = rows.set_index("feature_set").loc[list(FEATURE_SET_LABELS)]
            ax.errorbar(x + (j - 1.5) * 0.15, rows["rmse_mean"], yerr=rows["rmse_std"],
                        fmt="o", ms=3, capsize=1.5, color=color, label=label)
        ax.set(title=TITLES[kind])
        ax.set_xticks(x, FEATURE_SET_LABELS.values(), rotation=20)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Grouped-CV RMSE (J/g)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="outside lower center")
    fig.savefig(path)
    plt.close(fig)


def ridge_oof(X, y, groups, seed):
    """Out-of-fold ridge predictions with the grouped folds of `seed`."""
    model = get_default_models()["Ridge"]
    oof = np.empty(len(y))
    for train, test in grouped_folds(groups, N_SPLITS, seed):
        oof[test] = clone(model).fit(X.iloc[train], y[train]).predict(X.iloc[test])
    return oof


def plot_parity(datasets, path):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.8), layout="constrained")
    for ax, (kind, base) in zip(axes, datasets.items()):
        df, cols = clay_data.build_features(base, kind, "all")
        X, y = df[cols], df[clay_data.TARGET].to_numpy()
        groups = df[clay_data.CLAY].astype(str).to_numpy()
        oof = np.array([ridge_oof(X, y, groups, seed) for seed in range(N_REPEATS)])

        high = max(y.max(), oof[0].max()) * 1.05
        ax.scatter(y, oof[0], s=5, alpha=0.6, c=COLORS[kind])
        ax.plot([0, high], [0, high], "--", c="0.5", lw=0.8)
        ax.set(xlim=(0, high), ylim=(0, high), title=TITLES[kind], xlabel="Measured (J/g)", aspect="equal")
        ax.grid(alpha=0.2)

        low = oof < LOW_PREDICTION
        measured = y[np.nonzero(low)[1]]
        print(f"\n{TITLES[kind]}, ridge: {low.sum(axis=1).mean():.2f} predictions below "
              f"{LOW_PREDICTION:.0f} J/g per seed ({N_REPEATS} seeds); "
              f"measured heat of these rows {measured.min():.0f}-{measured.max():.0f} J/g")
        fitted = clone(get_default_models()["Ridge"]).fit(X, y)
        coef = pd.Series(fitted.regressor_.named_steps["model"].coef_, index=cols)
        print("Standardised ridge coefficients (sqrt target, fit on all rows):")
        print(coef.sort_values(key=abs, ascending=False).round(2).to_string())
    axes[0].set_ylabel("Predicted, OOF (J/g)")
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figs")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})

    datasets = {kind: clay_data.load_dataset(DATA_DIR, kind) for kind in clay_data.KINDS}
    for kind, df in datasets.items():
        print_dataset_stats(kind, df)
    plot_eda(datasets, args.out_dir / "eda.pdf")
    plot_ablation(pd.read_csv(REPO_ROOT / "results" / "cv_repeated_summary.csv"),
                  args.out_dir / "ablation.pdf")
    plot_parity(datasets, args.out_dir / "parity.pdf")
    print(f"\nFigures written to {args.out_dir}")


if __name__ == "__main__":
    main()
