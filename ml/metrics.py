"""Model evaluation metrics.

A) Regression metrics (how well a model predicts the RUNTIME)
   y = log10(measured time), y_hat = log10(predicted time)

   R2            = 1 - sum (y - y_hat)^2 / sum (y - mean(y))^2   1.0 = perfect
   MAE [log10 s] = mean |y_hat - y|          10^MAE = typical error factor
                                             (0.1 -> x1.26, 0.3 -> x2)
   MdAPE [%]     = median |t_hat - t| / t * 100%   typical percentage error
   FAC2 [0-1]    = share of predictions within t/2 ... 2t (factor of two)

B) Decision metrics - confusion matrix (does the model detect SATURATION?)
   For every point (algorithm, file, CPU) the question is whether the
   resource is already saturated, i.e. whether a further CPU increase would
   improve the statistic (mean or p95) by less than the threshold:

       G(c) = 1 - min_{c' >= c} t(c') / t(c)       saturated  <=>  G(c) < tau

   By definition 0 <= G(c) < 1 (the minimum over c' >= c includes c itself and
   runtimes are positive); no monotonicity assumption is needed.

   TRUE label - from the measurements, PREDICTED label - from the model curve.

                         predicted: NO           predicted: YES
     true: NO            TN                      FP (too little CPU -> risk)
     true: YES           FN (too much CPU)       TP

   FP = the model says "enough" while the measurements show a large possible
        gain -> under-provisioning (the more harmful error).
   FN = the model says "not enough" while it already was -> waste.

   Accuracy          = (TP + TN) / all
   Balanced accuracy = (TP/(TP+FN) + TN/(TN+FP)) / 2   (robust to class imbalance)
   Precision         = TP / (TP + FP)
   Recall            = TP / (TP + FN)
   F1                = 2 P R / (P + R)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, r2_score

from config import NOISE_K, THRESHOLDS

POINT_KEYS = ["algorithm", "file", "cpu"]


# ---------------------------------------------------------------------------
# A) Regression
# ---------------------------------------------------------------------------

def regression_metrics(y_true_log, y_pred_log) -> dict:
    """R2, MAE, MdAPE and FAC2 for log10-scale targets and predictions."""
    y_true_log = np.asarray(y_true_log)
    y_pred_log = np.asarray(y_pred_log)
    error = y_pred_log - y_true_log
    t_true, t_pred = 10 ** y_true_log, 10 ** y_pred_log
    return {
        "R2": float(r2_score(y_true_log, y_pred_log)),
        "MAE_log10": float(np.mean(np.abs(error))),
        "MdAPE_pct": float(np.median(np.abs(t_pred - t_true) / t_true * 100)),
        "FAC2": float(np.mean(np.abs(error) <= np.log10(2))),
    }


# ---------------------------------------------------------------------------
# B) Saturation and confusion matrix
# ---------------------------------------------------------------------------

def remaining_gain(t) -> np.ndarray:
    """G = 1 - (minimum time at this and all larger CPU levels) / time.

    ``t`` must be sorted by increasing CPU.
    """
    t = np.asarray(t, dtype=float)
    tail_min = np.minimum.accumulate(t[::-1])[::-1]
    return 1.0 - tail_min / t


def _robust_log_spread(values) -> float:
    """Robust spread (1.4826 x MAD) of the logarithms, divided by sqrt(k).

    The MAD ignores a single outlying RAM level.
    """
    logs = np.log(np.asarray(values, dtype=float))
    if len(logs) < 3:
        return 0.0
    mad = np.median(np.abs(logs - np.median(logs)))
    return 1.4826 * mad / np.sqrt(len(logs))


def effective_thresholds(frame: pd.DataFrame, stat: str, tau_min: float | None = None,
                         k: float | None = None) -> dict:
    """Saturation threshold for every (algorithm, file) pair.

        tau = max(THRESHOLDS[stat], NOISE_K x uncertainty of the point)

    ``tau_min`` and ``k`` override the values from config.py (sensitivity
    analysis).

    The uncertainty of a point (algorithm, file, CPU) - a value averaged over
    k RAM levels - is estimated in two ways and the LARGER one is used:
      1) bootstrap within the series of 100 runs:  sqrt(mean(relse^2)) / sqrt(k)
      2) spread between series (different RAM at the same CPU; RAM has almost
         no effect on runtime, so the differences are mostly between-series
         variability): robust spread of the log values / sqrt(k)
    Method 2 captures what the bootstrap cannot see: the same configuration
    measured in another series gives a slightly different result.
    The median over the CPU levels is taken.
    """
    grouped = frame.groupby(POINT_KEYS)
    within = grouped[f"relse_{stat}"].agg(lambda s: np.sqrt(np.mean(s ** 2)) / np.sqrt(len(s)))
    between = grouped[stat].agg(_robust_log_spread)
    noise = np.maximum(within, between).groupby(["algorithm", "file"]).median()
    tau_min = THRESHOLDS[stat] if tau_min is None else tau_min
    k = NOISE_K if k is None else k
    return {key: max(tau_min, k * v) for key, v in noise.items()}


def evaluation_thresholds(frame: pd.DataFrame, stat: str, tau_min: float | None = None,
                          k: float | None = None) -> dict:
    """Thresholds for EVALUATING the models (validation and test).

    Computed from training and validation points only (column ``split``), so
    no information from the test measurements - neither their values nor their
    spread - affects the labels the test set is scored with.
    Every (algorithm, file) pair has training points (the extreme CPU levels
    are always in training), so a threshold exists for every pair.
    The final recommendations (optimum.py) use thresholds from ALL data,
    because the final curves are not evaluated on the test set.
    """
    return effective_thresholds(frame[frame["split"] != "test"], stat, tau_min, k)


def saturation_labels(frame: pd.DataFrame, time_column: str,
                      threshold=THRESHOLDS["mean"]) -> pd.DataFrame:
    """G(c) and the saturation label of every point (algorithm, file, CPU).

    The value of a point is the geometric mean over the RAM levels.
    ``threshold`` is a number or a dict ``{(algorithm, file): threshold}``.
    """
    points = (frame.assign(log_t=np.log10(frame[time_column]))
                   .groupby(POINT_KEYS, as_index=False)
                   .agg(log_t=("log_t", "mean"), split=("split", "first")))
    points["t"] = 10 ** points["log_t"]
    points = points.sort_values(POINT_KEYS)
    points["gain"] = points.groupby(["algorithm", "file"])["t"].transform(
        lambda s: pd.Series(remaining_gain(s.to_numpy()), index=s.index))
    if isinstance(threshold, dict):
        limit = points.apply(lambda r: threshold[(r["algorithm"], r["file"])], axis=1)
    else:
        limit = threshold
    points["threshold"] = limit
    points["saturated"] = points["gain"] < limit
    return points


def classification_metrics(true_labels, pred_labels) -> tuple[dict, np.ndarray]:
    """Decision metrics and the 2x2 confusion matrix (labels: False, True)."""
    cm = confusion_matrix(true_labels, pred_labels, labels=[False, True])
    tn, fp, fn, tp = cm.ravel()

    def safe(a, b):
        return float(a / b) if b else float("nan")

    precision = safe(tp, tp + fp)
    recall = safe(tp, tp + fn)
    specificity = safe(tn, tn + fp)
    return {
        "accuracy": safe(tp + tn, cm.sum()),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "F1": safe(2 * precision * recall, precision + recall),
        "FP_under_provisioning": int(fp),
        "FN_over_provisioning": int(fn),
    }, cm
