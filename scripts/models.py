"""Models compared in the cross-validation (scripts/cv_repeated.py, notebooks)."""

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import data as clay_data


def _nonneg_square(z):
    """Inverse of sqrt clamped at 0 so predicted R3 heat is never negative."""
    return np.square(np.maximum(z, 0.0))


def get_default_models():
    """Mean baseline, Ridge (sqrt-target, non-negative), random forest and gradient boosting."""
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "Ridge": TransformedTargetRegressor(
            regressor=Pipeline([
                ("imputer", clay_data.make_imputer()),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]),
            func=np.sqrt,
            inverse_func=_nonneg_square,
            check_inverse=False,
        ),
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
