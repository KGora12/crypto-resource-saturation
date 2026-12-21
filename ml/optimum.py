"""Optimal resources: performance (mean) + stability (p95).

Criteria (each with its own curve and its own saturation point):
  * mean      - typical encryption runtime (performance),
  * p95       - time within which 95% of the runs finish (stability: how long
                the slowest runs take).
The standard deviation and CV = std / mean are reported descriptively.

Saturation point of a statistic S:

      G(c) = 1 - min_{c' >= c} S(c') / S(c),     c*_S = min { c : G(c) < tau }

G(c) is the remaining possible gain: by how much S can still improve at any
larger CPU limit (the integral of -d log S / d log c from c to the maximum
CPU). Threshold tau = max(5%, 2 x relative measurement uncertainty of S).

OPTIMAL CPU = the smallest CPU at which BOTH
      G_mean(c) < tau_mean   and   G_p95(c) < tau_p95
OPTIMAL RAM = within the CPU saturation region, the larger of the results for
the mean and the p95.

Curve S(c): the best model for the statistic (selected on validation), trained
on all data of the algorithm, plus a residual correction that pulls the curve
to the measurements (the model error is comparable to the threshold), and
finally a monotonicity constraint (isotonic regression): more CPU cannot
increase the runtime.

Data separation: the curves of this module (trained on ALL data, with the
residual correction) are used only for the final recommendations. The test
metrics in run_all.py are computed separately, on the bare model trained on
train+val, WITHOUT the residual correction and isotonic regression, with
saturation thresholds from train+val only (metrics.evaluation_thresholds) -
no test measurement (neither its value nor its spread) affects the
evaluation. Thresholds in this module come from all data because they serve
only the recommendations.

CPU in cores (--cpus), see CPU_BASE_MHZ in config.py.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from config import GRID_POINTS, ROUND_CPU_TO, TAIL
from data import features_of, format_size, make_features, parse_file_size, target_of
from metrics import effective_thresholds, remaining_gain
from models import fit

CRITERIA = ("mean", TAIL)


def round_cpu_up(cpu: float, step: float = ROUND_CPU_TO) -> float:
    """Round CPU up to a multiple of ``step``.

    The inner ``round(..., 6)`` removes floating-point error: 0.1 / 0.02 is
    5.000000000000001 and ``math.ceil`` would give 6 instead of 5.
    """
    return round(math.ceil(round(cpu / step, 6)) * step, 6)


def find_knee(grid, values, threshold: float):
    """Smallest grid point with G < threshold.

    Returns (point, saturated within the grid?, G along the grid).
    """
    gain = remaining_gain(np.asarray(values, dtype=float))
    first = int(np.argmax(gain < threshold))
    return grid[first], first < len(grid) - 1, gain


def _min_measured_cpu(sizes: np.ndarray, min_cpu: dict, file_bytes: float) -> float:
    """Smallest measured CPU for a file size; for an unmeasured size, the larger
    of the values of the two neighbouring measured sizes."""
    lo = sizes[sizes <= file_bytes]
    hi = sizes[sizes >= file_bytes]
    lo = lo.max() if len(lo) else sizes[0]
    hi = hi.min() if len(hi) else sizes[-1]
    return max(min_cpu[lo], min_cpu[hi])


class StatisticCurve:
    """Curve of one statistic (mean or p95) for one algorithm."""

    def __init__(self, algorithm: str, data: pd.DataFrame, stat: str, model_name: str,
                 model, params: dict):
        self.algorithm = algorithm
        self.stat = stat
        self.data = data.reset_index(drop=True)
        self.model_name = model_name
        self.params = params
        self.model = fit(model, params, features_of(self.data), target_of(self.data, stat))

        self.cpu_levels = np.sort(self.data["cpu"].unique())
        self.ram_levels = np.sort(self.data["ram"].unique())
        self.sizes = np.sort(self.data["file_bytes"].unique())
        self.min_cpu = self.data.groupby("file_bytes")["cpu"].min().to_dict()
        self._monotone = {}            # cache: file size -> monotone curve on a fixed grid
        self.set_thresholds()
        self._build_residuals()

    def set_thresholds(self, tau_min: float | None = None, k: float | None = None) -> None:
        """Saturation thresholds per file size.

        Without arguments the values from config.py are used; other
        ``tau_min`` / ``k`` serve the sensitivity analysis. The curves do not
        change.
        """
        size_of = self.data.groupby("file")["file_bytes"].first()
        self.thresholds = {size_of[file]: v for (_, file), v in
                           effective_thresholds(self.data, self.stat, tau_min, k).items()}

    def _model_value(self, file_bytes, cpu, ram) -> np.ndarray:
        file_bytes, cpu, ram = np.broadcast_arrays(np.asarray(file_bytes, float),
                                                   np.asarray(cpu, float),
                                                   np.asarray(ram, float))
        X = make_features(file_bytes.ravel(), cpu.ravel(), ram.ravel())
        return (10 ** self.model.predict(X)).reshape(cpu.shape)

    def _build_residuals(self) -> None:
        """Residuals r = log S_measured - log S_model, averaged over RAM."""
        d = self.data
        r = np.log10(d[self.stat].to_numpy()) - np.log10(
            self._model_value(d["file_bytes"], d["cpu"], d["ram"]))
        d = d.assign(r=r)
        self.residuals = {
            size: (d[d["file_bytes"] == size].groupby("cpu")["r"].mean()
                   .reindex(self.cpu_levels).bfill().ffill().to_numpy())
            for size in self.sizes
        }

    def _residual(self, file_bytes: float, cpu):
        log_c = np.log10(np.asarray(cpu, float))
        levels = np.log10(self.cpu_levels)

        def at(size):
            return np.interp(log_c, levels, self.residuals[size])

        if file_bytes <= self.sizes[0]:
            return at(self.sizes[0])
        if file_bytes >= self.sizes[-1]:
            return at(self.sizes[-1])
        i = np.searchsorted(self.sizes, file_bytes)
        lo, hi = self.sizes[i - 1], self.sizes[i]
        w = (math.log10(file_bytes) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        return (1 - w) * at(lo) + w * at(hi)

    def _raw(self, file_bytes: float, cpu):
        """Model (geometric mean over RAM) + residual correction, log10 scale."""
        logs = [np.log10(self._model_value(file_bytes, cpu, m)) for m in self.ram_levels]
        return np.mean(logs, axis=0) + self._residual(file_bytes, cpu)

    def min_measured_cpu(self, file_bytes: float) -> float:
        """Smallest measured CPU for a file size (see :func:`_min_measured_cpu`)."""
        return _min_measured_cpu(self.sizes, self.min_cpu, file_bytes)

    def predict(self, file_bytes: float, cpu):
        """Statistic [s] as a function of CPU, constrained to be NON-INCREASING.

        Isotonic regression: a larger CPU limit cannot increase the runtime.
        Single dips and bumps of the measurements (noise of a few %) are
        averaged with their neighbours and do not move the saturation point.
        Because of monotonicity G(c) decreases with CPU, the saturation point
        is unique, and the joint condition equals max(c*_mean, c*_p95).

        The isotonic regression is fitted ONLY over the measured CPU range of
        the given file size; extrapolating below the smallest measured CPU
        (RSA, 1 MB / 10 MB) would pull the curve down.
        """
        if file_bytes not in self._monotone:
            grid = np.geomspace(self.min_measured_cpu(file_bytes), self.cpu_levels[-1], 600)
            fitted = IsotonicRegression(increasing=False).fit_transform(
                np.log10(grid), self._raw(file_bytes, grid))
            self._monotone[file_bytes] = (np.log10(grid), fitted)
        log_grid, fitted = self._monotone[file_bytes]
        return 10 ** np.interp(np.log10(np.asarray(cpu, float)), log_grid, fitted)

    def threshold(self, file_bytes: float) -> float:
        """Threshold of the measured size nearest (on the log scale) to ``file_bytes``."""
        nearest = self.sizes[np.argmin(np.abs(np.log10(self.sizes) - math.log10(file_bytes)))]
        return self.thresholds[nearest]

    def knee(self, file_bytes: float, grid) -> dict:
        """Saturation point of the statistic on a CPU grid."""
        values = self.predict(file_bytes, grid)
        threshold = self.threshold(file_bytes)
        cpu, saturated, gain = find_knee(grid, values, threshold)
        return {"cpu_exact": float(cpu), "saturated": bool(saturated), "threshold": threshold,
                "curve": {"cpu": grid, "value": values, "gain": gain}}

    def ram_knee(self, file_bytes: float, cpu_opt: float) -> float:
        """Saturation point of RAM: the measured statistic averaged over
        CPU >= c* (less noise)."""
        d = self.data[self.data["file_bytes"] == file_bytes]
        level = d.loc[d["cpu"] >= cpu_opt, "cpu"].min()
        level = d["cpu"].max() if np.isnan(level) else level
        curve = d[d["cpu"] >= level].groupby("ram")[self.stat].mean().sort_index()
        ram, _, _ = find_knee(curve.index.to_numpy(float), curve.to_numpy(),
                              self.threshold(file_bytes))
        return float(ram)


class ResourceOptimizer:
    """Combines the performance (mean) and stability (p95) criteria."""

    def __init__(self, curves: dict):
        self.curves = curves                       # {"mean": ..., "p95": ...}
        first = curves["mean"]
        self.algorithm = first.algorithm
        self.data = first.data
        self.cpu_levels = first.cpu_levels
        self.sizes = first.sizes
        self.min_cpu_measured = self.data.groupby("file_bytes")["cpu"].min().to_dict()

    def min_allowed_cpu(self, file_bytes: float) -> float:
        """Never go below the smallest measured CPU (RSA, large files)."""
        return _min_measured_cpu(self.sizes, self.min_cpu_measured, file_bytes)

    def measured_std(self, file_bytes: float, cpu: float) -> float:
        """Descriptive: measured standard deviation (geometric mean over RAM),
        interpolated on the log scale between measured CPU levels."""
        d = self.data[self.data["file_bytes"] == file_bytes]
        g = d.assign(ls=np.log10(d["std"])).groupby("cpu")["ls"].mean()
        return float(10 ** np.interp(math.log10(cpu), np.log10(g.index.to_numpy(float)),
                                     g.to_numpy()))

    def _optimum_measured(self, file_bytes: float) -> dict:
        grid = np.geomspace(self.min_allowed_cpu(file_bytes), self.cpu_levels[-1], GRID_POINTS)
        knees = {stat: self.curves[stat].knee(file_bytes, grid) for stat in CRITERIA}

        # JOINT CONDITION: both statistics must be saturated at the chosen point
        both_ok = np.logical_and.reduce(
            [k["curve"]["gain"] < k["threshold"] for k in knees.values()])
        first = int(np.argmax(both_ok)) if both_ok.any() else len(grid) - 1
        cpu_exact = float(grid[first])
        decided_by = max(CRITERIA, key=lambda s: knees[s]["cpu_exact"])
        cpu = min(round_cpu_up(cpu_exact), float(self.cpu_levels[-1]))
        ram = max(self.curves[s].ram_knee(file_bytes, cpu_exact) for s in CRITERIA)

        result = {
            "algorithm": self.algorithm,
            "file_size": format_size(file_bytes),
            "file_bytes": file_bytes,
            "cpu": float(cpu),
            "ram": ram,
            "cpu_exact": cpu_exact,
            "decided_by": decided_by,
            "saturated": bool(both_ok.any() and first < len(grid) - 1),
            # optimum = smallest measured CPU -> the true optimum may be lower
            "lower_bound": bool(first == 0),
            # whether the recommended CPU is a MEASURED CPU level for this file;
            # False = value interpolated between measured levels
            "measured_cpu": bool(np.isclose(
                cpu, self.data.loc[self.data["file_bytes"] == file_bytes, "cpu"].unique(),
                atol=1e-9).any()),
            "cpu_saving_pct": (1 - cpu / self.cpu_levels[-1]) * 100,
            "knees": knees,
        }
        for stat in CRITERIA:
            value = float(self.curves[stat].predict(file_bytes, cpu))
            best = float(knees[stat]["curve"]["value"].min())
            result[f"cpu_{stat}"] = knees[stat]["cpu_exact"]
            result[f"{stat}_s"] = value
            result[f"{stat}_best_s"] = best
            result[f"{stat}_excess_pct"] = (value / best - 1) * 100
            # remaining possible gain G(c*) - the same quantity as in the criterion (< threshold)
            result[f"{stat}_gain_pct"] = (1 - best / value) * 100
            result[f"threshold_{stat}_pct"] = knees[stat]["threshold"] * 100
            result[f"model_{stat}"] = self.curves[stat].model_name
        self._describe(result, file_bytes, cpu)
        return result

    def _describe(self, result: dict, file_bytes: float, cpu: float) -> None:
        """Stability description: std, CV = std / mean and p95 / mean at the chosen CPU."""
        result["std_s"] = self.measured_std(file_bytes, cpu)
        result["cv_pct"] = result["std_s"] / result["mean_s"] * 100
        result["tail_ratio"] = result[f"{TAIL}_s"] / result["mean_s"]

    def optimum(self, file_size) -> dict:
        """Main entry point: file size -> optimal CPU and RAM.

        A size between measured sizes gets the (safer) larger of the optima of
        the neighbouring measured sizes; a size outside the measured range gets
        the optimum of the nearest measured size.
        """
        file_bytes = parse_file_size(file_size)
        match = np.isclose(self.sizes, file_bytes)
        if match.any():
            return self._optimum_measured(self.sizes[match][0])

        if not (self.sizes[0] < file_bytes < self.sizes[-1]):
            nearest = self.sizes[0] if file_bytes < self.sizes[0] else self.sizes[-1]
            result = self._optimum_measured(nearest)
            result["warning"] = (f"{format_size(file_bytes)} outside the measured range - "
                                 f"using the optimum for {format_size(nearest)}")
            return result

        i = np.searchsorted(self.sizes, file_bytes)
        lo, hi = self._optimum_measured(self.sizes[i - 1]), self._optimum_measured(self.sizes[i])
        pick = hi if hi["cpu"] >= lo["cpu"] else lo
        result = {**pick, "file_size": format_size(file_bytes), "file_bytes": file_bytes,
                  "ram": max(lo["ram"], hi["ram"]), "knees": None, "measured_cpu": False,
                  "warning": f"unmeasured size - larger of the optima for "
                             f"{lo['file_size']} and {hi['file_size']}"}
        for stat in CRITERIA:
            result[f"{stat}_s"] = float(self.curves[stat].predict(file_bytes, pick["cpu"]))
        # std for an unmeasured size: the larger of the neighbouring sizes (conservative)
        result["std_s"] = max(self.measured_std(s, pick["cpu"])
                              for s in (self.sizes[i - 1], self.sizes[i]))
        result["cv_pct"] = result["std_s"] / result["mean_s"] * 100
        result["tail_ratio"] = result[f"{TAIL}_s"] / result["mean_s"]
        return result
