"""Models compared in the cross-validation (scripts/cv_repeated.py, notebooks)."""

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import data as clay_data


def get_default_models():
    """Mean baseline, Ridge, random forest and gradient boosting (fresh, unfitted)."""
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "Ridge": Pipeline([
            ("imputer", clay_data.make_imputer()),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForest": Pipeline([
            ("imputer", clay_data.make_imputer()),
            ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
        ]),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200,
            max_depth=4,
            min_samples_leaf=8,
            learning_rate=0.05,
            random_state=42,
        ),
    }
