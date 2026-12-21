"""Supplementary analyses (stage 6 of run_all.py).

All results go to results/5_supplementary_analyses/ (LaTeX tables in the
article format + CSV files).

  1. hyperparameter_tables  - model configuration and selected hyperparameters
  2. confidence_intervals   - bootstrap 95% CIs of the test metrics
  3. ablation               - contribution of the residual correction and the
                              isotonic regression
  4. threshold_sensitivity  - optimal CPU and BA/F1 for other tau and k
  5. excluded_table         - combinations rejected by the consistency filter
  6. filter_sensitivity     - model selection, metrics and optima without the filter

Data separation as in run_all.py: everything EVALUATED on the test set comes
from the model trained on train+val, and the saturation thresholds used for
evaluation come from train+val only (metrics.evaluation_thresholds); the test
measurements serve only as ground truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (ALGORITHMS, CI_BOOTSTRAP_SAMPLES, CI_LEVEL, FILE_SIZES, MODEL_ORDER,
                    NOISE_K, RANDOM_STATE, SENSITIVITY_KS, SENSITIVITY_TAUS, STATISTICS,
                    STAT_SYMBOLS, TAIL, THRESHOLDS, display_name)
from data import format_size
from latex_tables import bold, cpu_fmt, fmt_or_dash, mdpi_table
from metrics import (POINT_KEYS, classification_metrics, evaluation_thresholds,
                     regression_metrics, remaining_gain, saturation_labels)
from models import get_models

STATS = ("mean", TAIL)
KEYS = POINT_KEYS


def _selected(best: dict, stat: str) -> str:
    """Name of the model selected on validation for a statistic."""
    return best[stat]["model"].iloc[0]


def _sym(stat: str) -> str:
    return "$\\mu$" if stat == "mean" else "p95"


def _test_decision(agg: pd.DataFrame, truth: pd.DataFrame, thresholds: dict,
                   column: str) -> pd.DataFrame:
    """Saturation labels (truth vs prediction from ``column``) at the test points."""
    predicted = saturation_labels(agg, column, thresholds)
    merged = truth.merge(predicted[KEYS + ["saturated"]], on=KEYS, suffixes=("_true", "_pred"))
    return merged[merged["split"] == "test"].reset_index(drop=True)


# ===========================================================================
# 1. HYPERPARAMETERS
# ===========================================================================

PARAM_TEX = {
    "alpha": "$\\alpha$", "C": "$C$", "gamma": "$\\gamma$", "epsilon": "$\\varepsilon$",
    "n_neighbors": "$k$", "hidden_layer_sizes": "hidden layers", "random_state": "seed",
}


def _param_name(name: str) -> str:
    name = name.replace("model__", "")
    return PARAM_TEX.get(name, name.replace("_", "\\_"))


def _value(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, tuple):
        return "(" + ", ".join(str(x) for x in v) + ")"
    return str(v)


def _non_default_params(estimator) -> dict:
    """Fixed settings = parameters that differ from the library defaults
    (without n_jobs / verbose)."""
    defaults = type(estimator)().get_params(deep=False)
    return {k: v for k, v in estimator.get_params(deep=False).items()
            if k not in ("n_jobs", "verbose") and defaults.get(k) != v}


def hyperparameter_tables(best: dict, best_params: dict, out) -> None:
    """Configuration of all models and the hyperparameters of the selected ones."""
    rows_cfg, rows_sel = {}, {}
    for name in MODEL_ORDER:
        model, grid = get_models()[name]
        if isinstance(model, Pipeline):
            scaled = any(isinstance(step, StandardScaler) for _, step in model.steps)
            estimator = model.steps[-1][1]
        else:
            scaled, estimator = False, model
        fixed = _non_default_params(estimator)
        if name == "Lookup":
            fixed_text = ("nearest measured CPU level of the training data "
                          "(geometric mean over RAM); no training")
        else:
            fixed_text = ", ".join(f"{_param_name(k)} = {_value(v)}" for k, v in fixed.items()) \
                or "library defaults"
        grid_text = "; ".join(f"{_param_name(k)} $\\in$ \\{{{', '.join(_value(x) for x in v)}\\}}"
                              for k, v in grid.items()) or "--"
        rows_cfg[name] = {"Input scaling": "standardization" if scaled else "--",
                          "Fixed settings": fixed_text, "Tuned hyperparameters": grid_text}
    cfg = pd.DataFrame.from_dict(rows_cfg, orient="index")
    cfg.index.name = "Model"
    cfg.to_csv(out / "model_configuration.csv")
    mdpi_table(cfg, out / "tab_model_configuration.tex",
               "Configuration of the regression models. All models use the same three inputs: "
               "log$_{10}$ of the file size [B], of the CPU limit [cores] and of the RAM limit "
               "[MB]; the target is log$_{10}$ of the statistic [s]. Separate model instances are "
               "trained for each algorithm and for each statistic (mean and 95th percentile "
               "runtime). Hyperparameters were selected by grid search minimizing the MAE "
               "(log$_{10}$ s) on the validation set; random seed 42.",
               "tab:model_configuration", colspec="llXX", small=True)

    for algorithm in [a for a in ALGORITHMS if a in best["mean"].index]:
        row = {}
        for stat in STATS:
            model = _selected(best, stat)
            params = best_params[stat][(algorithm, model)]
            order = list(get_models()[model][1])          # same order as in the grid
            row[f"{model} ({_sym(stat)})"] = ", ".join(
                f"{_param_name(k)} = {_value(params[k])}" for k in order if k in params) or "--"
        rows_sel[display_name(algorithm)] = row
    sel = pd.DataFrame.from_dict(rows_sel, orient="index")
    sel.index.name = "Algorithm"
    sel.to_csv(out / "selected_hyperparameters.csv")
    mdpi_table(sel, out / "tab_selected_hyperparameters.tex",
               "Hyperparameters of the selected models chosen on the validation set for each "
               "algorithm (mean runtime $\\mu$ and 95th percentile p95).",
               "tab:selected_hyperparameters", colspec="lll", small=True)


# ===========================================================================
# 2. CONFIDENCE INTERVALS
# ===========================================================================

def confidence_intervals(reports: dict, orders: dict, best: dict, out) -> None:
    """Bootstrap of the test POINTS (algorithm, file, CPU).

    As many points as the test set has are drawn with replacement; all RAM
    levels of a point are drawn together (as in the data split). The same
    draws are used for all models.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    lo_q, hi_q = (1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100
    metrics = ["R2", "MAE_log10", "MdAPE_pct", "FAC2", "balanced_accuracy", "F1"]
    for stat in STATS:
        report = reports[stat]
        points = report["truth"].loc[report["truth"]["split"] == "test", KEYS].reset_index(drop=True)
        n = len(points)
        index = {tuple(k): i for i, k in enumerate(points.itertuples(index=False))}
        draws = rng.integers(0, n, (CI_BOOTSTRAP_SAMPLES, n))

        rows = []
        for model in orders[stat]:
            r = report["test_rows"][report["test_rows"]["model"] == model]
            pid = np.array([index[k] for k in zip(r["algorithm"], r["file"], r["cpu"])])
            groups = [np.flatnonzero(pid == i) for i in range(n)]
            y, p = np.log10(r["true"].to_numpy()), np.log10(r["pred"].to_numpy())
            dec = _test_decision(report["agg"], report["truth"], report["thresholds"],
                                 f"pred_{model}").merge(points.reset_index(), on=KEYS)
            lab = np.zeros((n, 2), dtype=bool)
            lab[dec["index"], 0] = dec["saturated_true"]
            lab[dec["index"], 1] = dec["saturated_pred"]

            def values(sample):
                combos = np.concatenate([groups[i] for i in sample])
                reg = regression_metrics(y[combos], p[combos])
                cls, _ = classification_metrics(lab[sample, 0], lab[sample, 1])
                return [reg["R2"], reg["MAE_log10"], reg["MdAPE_pct"], reg["FAC2"],
                        cls["balanced_accuracy"], cls["F1"]]

            point = values(np.arange(n))
            boot = np.array([values(s) for s in draws], dtype=float)
            for m, v, col in zip(metrics, point, boot.T):
                ok = col[~np.isnan(col)]
                rows.append({"model": model, "metric": m, "value": v,
                             "ci_low": np.percentile(ok, lo_q) if len(ok) else np.nan,
                             "ci_high": np.percentile(ok, hi_q) if len(ok) else np.nan})
        ci = pd.DataFrame(rows)
        ci.to_csv(out / f"test_ci_{stat}.csv", index=False)

        def cell(model, metric):
            r = ci[(ci["model"] == model) & (ci["metric"] == metric)].iloc[0]
            if pd.isna(r["value"]):
                return "--"
            return f"{r['value']:.3f} ({r['ci_low']:.3f}--{r['ci_high']:.3f})"

        best_model = _selected(best, stat)
        columns = {"$R^2$": "R2", "MAE": "MAE_log10", "BA": "balanced_accuracy", "F1": "F1"}
        rows_tex = {}
        for model in orders[stat]:
            mark = bold if model == best_model else (lambda s: s)
            rows_tex[mark(model)] = {head: mark(cell(model, m)) for head, m in columns.items()}
        table = pd.DataFrame.from_dict(rows_tex, orient="index")
        table.index.name = "Model"
        mdpi_table(table, out / f"tab_test_ci_{stat}.tex",
                   f"Test-set metrics for {STATISTICS[stat].lower()} prediction with "
                   f"{CI_LEVEL * 100:g}\\% bootstrap confidence intervals in parentheses "
                   f"({CI_BOOTSTRAP_SAMPLES} resamples of the {n} test measurement points "
                   "(algorithm, file, CPU); all RAM levels of a point are resampled together). "
                   "The model selected on the validation set is shown in bold.",
                   f"tab:test_ci_{stat}", small=True)
        print(f"  CI [{stat}]: {n} test points, {CI_BOOTSTRAP_SAMPLES} resamples")


# ===========================================================================
# 3. ABLATION: RESIDUAL CORRECTION AND ISOTONIC REGRESSION
# ===========================================================================

VARIANTS = {
    "raw": "Model only",
    "res": "+ residual correction",
    "iso": "+ isotonic regression",
    "both": "+ residual correction + isotonic (final)",
}


def _ablation_stat(report: dict, stat: str, model: str) -> dict:
    """Curves at the points (algorithm, file, CPU) in 4 variants, from the model
    trained on train+val.

    Residual correction: mean log-residual over RAM at the train+val points,
    interpolated linearly in log CPU to the other levels (the extreme CPU
    levels are always in training, so this is interpolation). The test
    measurements are not used.
    """
    agg, truth, thresholds = report["agg"], report["truth"], report["thresholds"]
    d = agg.assign(lp=np.log10(agg[f"pred_{model}"]), lm=np.log10(agg[stat]))
    pts = (d.groupby(KEYS, as_index=False)
             .agg(lp=("lp", "mean"), lm=("lm", "mean"), split=("split", "first"))
             .sort_values(KEYS).reset_index(drop=True))
    for v in VARIANTS:
        pts[v] = np.nan
    for _, g in pts.groupby(["algorithm", "file"]):
        logc = np.log10(g["cpu"].to_numpy())
        fit = g["split"].isin(["train", "val"]).to_numpy()
        raw = g["lp"].to_numpy()
        resid = np.interp(logc, logc[fit], (g["lm"] - g["lp"]).to_numpy()[fit])

        def iso(values):
            return IsotonicRegression(increasing=False).fit_transform(logc, values)

        pts.loc[g.index, "raw"] = raw
        pts.loc[g.index, "res"] = raw + resid
        pts.loc[g.index, "iso"] = iso(raw)
        pts.loc[g.index, "both"] = iso(raw + resid)

    test_combos = d[d["split"] == "test"].merge(pts[KEYS + list(VARIANTS)], on=KEYS)
    limit = pts.apply(lambda r: thresholds[(r["algorithm"], r["file"])], axis=1)
    out = {}
    for v in VARIANTS:
        gain = pts.groupby(["algorithm", "file"])[v].transform(
            lambda s: pd.Series(remaining_gain(10 ** s.to_numpy()), index=s.index))
        test = (pts.assign(pred=gain < limit)[pts["split"] == "test"]
                   .merge(truth[KEYS + ["saturated"]], on=KEYS, how="left"))
        cls, cm = classification_metrics(test["saturated"].to_numpy(dtype=bool),
                                         test["pred"].to_numpy(dtype=bool))
        # at the combination level: the shift of the point applies to every RAM level
        corrected = test_combos["lp"] + (test_combos[v] - test_combos["raw"])
        reg = regression_metrics(test_combos["lm"], corrected)
        out[v] = {**reg, **cls, "n_points": int(cm.sum())}
    return out


def ablation(reports: dict, best: dict, out) -> None:
    """Test-set metrics of the selected models with and without post-processing."""
    results, rows = {}, []
    for stat in STATS:
        model = _selected(best, stat)
        results[stat] = _ablation_stat(reports[stat], stat, model)
        main = reports[stat]["summary"].loc[model]
        check = results[stat]["raw"]
        # consistency check: the "Model only" variant equals the stage-3b test table
        assert np.isclose(check["MAE_log10"], main["MAE_log10"]) and \
            np.isclose(check["balanced_accuracy"], main["balanced_accuracy"]), \
            "Ablation: the variant without post-processing does not match the test table"
        for v, label in VARIANTS.items():
            rows.append({"stat": stat, "model": model, "variant": label, **results[stat][v]})
    pd.DataFrame(rows).to_csv(out / "ablation.csv", index=False)

    table = {}
    for v, label in VARIANTS.items():
        row = {}
        for stat in STATS:
            r = results[stat][v]
            row[f"MAE ({_sym(stat)})"] = f"{r['MAE_log10']:.3f}"
            row[f"BA ({_sym(stat)})"] = fmt_or_dash(r["balanced_accuracy"], "{:.3f}")
            row[f"F1 ({_sym(stat)})"] = fmt_or_dash(r["F1"], "{:.3f}")
        table[label] = row
    df = pd.DataFrame.from_dict(table, orient="index")
    df.index.name = "Curve"
    n = results["mean"]["raw"]["n_points"]
    mdpi_table(df, out / "tab_ablation.tex",
               "Contribution of the post-processing steps to saturation detection on the TEST "
               f"set ({_selected(best, 'mean')} for $\\mu$, {_selected(best, TAIL)} for p95). "
               "Curves are built from the model trained on training + validation data; the "
               "residual correction uses only training + validation measurements, interpolated "
               "in log CPU to the test CPU levels, so no test measurement influences the "
               "evaluated curves. MAE in log$_{10}$ s over the test combinations; BA and F1 for "
               f"saturation detection over {n} test measurement points.",
               "tab:ablation", small=True)


# ===========================================================================
# 4. SENSITIVITY TO THE SATURATION THRESHOLD
# ===========================================================================

def threshold_sensitivity(optimizers: dict, table: pd.DataFrame, reports: dict, best: dict,
                          out) -> None:
    """For every (tau_min, k): optimal CPU of all algorithms and files (curves
    and selected models unchanged) and BA/F1 of saturation detection on the
    test set."""
    base = table.set_index(["algorithm", "file_size"])["cpu"]
    detail, summary = [], {}
    try:
        for tau in SENSITIVITY_TAUS:
            for k in SENSITIVITY_KS:
                for optimizer in optimizers.values():
                    for curve in optimizer.curves.values():
                        curve.set_thresholds(tau, k)
                cpus = {}
                for algorithm, optimizer in optimizers.items():
                    for size in FILE_SIZES:
                        r = optimizer.optimum(size)
                        cpus[(algorithm, r["file_size"])] = r["cpu"]
                        detail.append({"tau_min": tau, "k": k, "algorithm": algorithm,
                                       "file_size": r["file_size"], "cpu": r["cpu"],
                                       "cpu_baseline": base[(algorithm, r["file_size"])]})
                cpu = pd.Series(cpus).reindex(base.index)
                change = (cpu - base).abs()
                row = {"$\\tau_{\\min}$ [\\%]": f"{tau * 100:g}", "$k$": f"{k:g}",
                       "Unchanged [\\%]": f"{np.isclose(cpu, base).mean() * 100:.0f}",
                       "Median $|\\Delta|$ [\\%]": f"{np.median(change / base) * 100:.1f}",
                       "Max $|\\Delta|$ [cores]": cpu_fmt(change.max())}
                for stat in STATS:
                    rep = reports[stat]
                    thr = evaluation_thresholds(rep["agg"], stat, tau, k)   # without test data
                    truth = saturation_labels(rep["agg"], stat, thr)
                    dec = _test_decision(rep["agg"], truth, thr, f"pred_{_selected(best, stat)}")
                    cls, _ = classification_metrics(dec["saturated_true"], dec["saturated_pred"])
                    row[f"BA ({_sym(stat)})"] = fmt_or_dash(cls["balanced_accuracy"], "{:.3f}")
                    row[f"F1 ({_sym(stat)})"] = fmt_or_dash(cls["F1"], "{:.3f}")
                if np.isclose(tau, THRESHOLDS["mean"]) and k == NOISE_K:
                    row = {key: bold(v) for key, v in row.items()}
                summary[(tau, k)] = row
    finally:
        for optimizer in optimizers.values():          # restore the thresholds from config.py
            for curve in optimizer.curves.values():
                curve.set_thresholds()

    pd.DataFrame(detail).to_csv(out / "threshold_sensitivity_details.csv", index=False)
    df = pd.DataFrame(list(summary.values()))
    first = df.columns[0]
    df = df.set_index(first)
    df.index.name = first
    df.to_csv(out / "threshold_sensitivity.csv")
    mdpi_table(df, out / "tab_threshold_sensitivity.tex",
               "Sensitivity of the results to the saturation threshold "
               "$\\tau = \\max\\{\\tau_{\\min},\\, k\\,u\\}$: share of the "
               f"{len(base)} optimal CPU limits unchanged with respect to the baseline "
               f"($\\tau_{{\\min}} = {THRESHOLDS['mean'] * 100:g}\\%$, $k = {NOISE_K}$, in bold), "
               "median relative and maximum absolute change of the optimal CPU limit, and "
               "saturation-detection metrics of the selected models on the test set. Models "
               "and curves are unchanged; only the threshold varies. Thresholds used for "
               "the test-set metrics are estimated from training and validation data only.",
               "tab:threshold_sensitivity", small=True)


# ===========================================================================
# 5-6. CONSISTENCY FILTER
# ===========================================================================

def excluded_table(rejected: pd.DataFrame | None, out) -> None:
    """Combinations rejected by the consistency filter."""
    if rejected is None or rejected.empty:
        print("  The consistency filter rejected nothing - no tab_excluded table")
        return
    r = rejected.assign(order=rejected["algorithm"].map(ALGORITHMS.index))
    r = r.sort_values(["order", "file_bytes", "cpu", "ram"])
    r.drop(columns="order").to_csv(out / "excluded_combinations.csv", index=False)
    df = pd.DataFrame({
        "File": [format_size(b) for b in r["file_bytes"]],
        "CPU [cores]": [cpu_fmt(c) for c in r["cpu"]],
        "RAM [MB]": [f"{m:g}" for m in r["ram"]],
        "$\\mu$ [s]": [f"{v:.3g}" for v in r["mean"]],
        "Median over RAM [s]": [f"{v:.3g}" for v in r["median_over_ram"]],
        "Ratio": [f"{v:.3g}" for v in r["ratio"]],
    }, index=[display_name(a) for a in r["algorithm"]])
    df.index.name = "Algorithm"
    mdpi_table(df, out / "tab_excluded.tex",
               f"Configurations excluded by the consistency filter ({len(df)} of all "
               "combinations): the mean runtime differs by more than a factor of 5 from the "
               "median over the RAM levels of the same algorithm, file and CPU limit.",
               "tab:excluded", small=True)


def filter_sensitivity(main: dict, no_filter: dict, out) -> None:
    """Model selection, test metrics and optimal CPU with and without the filter."""
    rows = []
    for stat in STATS:
        for name, run in (("with", main), ("without", no_filter)):
            model = run["best"][stat]["model"].iloc[0]
            s = run["reports"][stat]["summary"].loc[model]
            rows.append({"Statistic": STAT_SYMBOLS[stat] if stat != "mean" else "$\\mu$",
                         "Filter": name, "Combinations": str(run["n_combinations"]),
                         "Selected model": model, "$R^2$": f"{s['R2']:.3f}",
                         "MAE": f"{s['MAE_log10']:.3f}",
                         "BA": fmt_or_dash(s["balanced_accuracy"], "{:.3f}"),
                         "F1": fmt_or_dash(s["F1"], "{:.3f}")})
    models = pd.DataFrame(rows).set_index("Statistic")
    models.to_csv(out / "filter_sensitivity_models.csv")
    mdpi_table(models, out / "tab_filter_models.tex",
               "Model selection and test-set metrics of the selected model with and without "
               "the consistency filter.", "tab:filter_models", small=True)

    a = main["table"].set_index(["algorithm", "file_size"])["cpu"]
    b = no_filter["table"].set_index(["algorithm", "file_size"])["cpu"].reindex(a.index)
    cells = {}
    for (algorithm, size), va in a.items():
        vb = b[(algorithm, size)]
        text = f"{cpu_fmt(va)} / {cpu_fmt(vb)}"
        cells.setdefault(display_name(algorithm), {})[size] = \
            bold(text) if not np.isclose(va, vb) else text
    sizes = [format_size(s) for s in FILE_SIZES]
    wide = pd.DataFrame.from_dict(cells, orient="index")[sizes]
    wide.index.name = "Algorithm"
    pd.DataFrame({"with_filter": a, "without_filter": b}).to_csv(out / "filter_sensitivity_cpu.csv")
    unchanged = np.isclose(a, b).mean() * 100
    mdpi_table(wide, out / "tab_filter_sensitivity.tex",
               "Optimal CPU limit [cores] with / without the consistency filter; changed values "
               f"in bold ({unchanged:.0f}\\% of the {len(a)} values unchanged).",
               "tab:filter_sensitivity")
    print(f"  Filter: {unchanged:.0f}% of the optimal CPU limits unchanged")
