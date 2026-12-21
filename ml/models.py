"""Regression models and their hyperparameter tuning.

Every model predicts log10(runtime) from three inputs:
log10(file size), log10(CPU), log10(RAM).
A separate instance of every model is trained for EACH ALGORITHM -
algorithms are never mixed or compared with each other.

Model families:
  * Lookup        - untrained baseline (nearest measured CPU level)
  * Ridge         - linear on the log scale (a power law)
  * Random Forest - averaged decision trees
  * LightGBM      - sequentially built trees (gradient boosting)
  * SVR           - smooth function with an RBF kernel
  * kNN           - distance-weighted mean of the nearest neighbours
  * MLP           - small neural network

Tuning (:func:`tune`): for every hyperparameter combination of the grid the
model is trained on the TRAINING set and scored (MAE) on the VALIDATION set;
the combination with the lowest validation error wins. The test set is not
used.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from config import RANDOM_STATE

try:
    from lightgbm import LGBMRegressor
except ImportError:
    raise SystemExit("[ERROR] lightgbm is not installed. Install it with: pip install lightgbm")


class NearestCpuLookup(BaseEstimator, RegressorMixin):
    """Baseline: for a given file size, the mean log-runtime (over RAM) at the
    NEAREST measured CPU level of the training set.

    On a tie (e.g. CPU 50 between 25 and 100 on the log scale) the mean of both
    levels is used.
    """

    def fit(self, X: pd.DataFrame, y):
        table = X[["log_file_size", "log_cpu"]].copy()
        table["y"] = y
        table = table.groupby(["log_file_size", "log_cpu"], as_index=False)["y"].mean()
        self.lookup_ = {size: g[["log_cpu", "y"]].to_numpy()
                        for size, g in table.groupby("log_file_size")}
        self.global_mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(X))
        for i, (size, cpu) in enumerate(X[["log_file_size", "log_cpu"]].to_numpy()):
            measured = self.lookup_.get(size)
            if measured is None:
                out[i] = self.global_mean_
                continue
            distance = np.abs(measured[:, 0] - cpu)
            out[i] = measured[np.isclose(distance, distance.min()), 1].mean()
        return out


def get_models() -> dict:
    """Model name -> (estimator, hyperparameter grid)."""
    return {
        "Lookup": (NearestCpuLookup(), {}),

        "Ridge": (
            Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
            {"model__alpha": [0.01, 0.1, 1, 10]},
        ),

        "Random Forest": (
            RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            {"min_samples_leaf": [1, 3, 5], "max_features": [1.0, 0.67]},
        ),

        "LightGBM": (
            LGBMRegressor(n_estimators=400, random_state=RANDOM_STATE, verbose=-1, n_jobs=1),
            {"num_leaves": [7, 15], "min_child_samples": [3, 10],
             "learning_rate": [0.05, 0.1]},
        ),

        "SVR": (
            Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf"))]),
            {"model__C": [1, 10, 100], "model__gamma": [0.1, 0.5, 1.0],
             "model__epsilon": [0.02, 0.05]},
        ),

        "kNN": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", KNeighborsRegressor(weights="distance"))]),
            {"model__n_neighbors": [2, 3, 5, 8]},
        ),

        "MLP": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", MLPRegressor(activation="relu", solver="adam",
                                             learning_rate_init=0.003, max_iter=3000,
                                             random_state=RANDOM_STATE))]),
            {"model__hidden_layer_sizes": [(32, 32), (64, 64)],
             "model__alpha": [1e-4, 1e-2]},
        ),
    }


def _mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def tune(model, grid: dict, X_train, y_train, X_val, y_val) -> tuple[dict, float]:
    """Grid search: train on the training set, score MAE on the validation set.

    Returns (best parameters, validation MAE).
    """
    best_params, best_mae = {}, np.inf
    for params in ParameterGrid(grid) if grid else [{}]:
        estimator = clone(model).set_params(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator.fit(X_train, y_train)
        mae = _mae(y_val, estimator.predict(X_val))
        if mae < best_mae:
            best_params, best_mae = params, mae
    return best_params, best_mae


def fit(model, params: dict, X, y):
    """Train a fresh copy of ``model`` with the given hyperparameters."""
    estimator = clone(model).set_params(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(X, y)
    return estimator
