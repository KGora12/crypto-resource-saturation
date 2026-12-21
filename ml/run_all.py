"""Full study, from the raw measurements to the final figures.

Usage:  python run_all.py

Stage 1. Data and train / validation / test split.
Stage 2. Separately for the MEAN (performance) and the p95 (stability), for
         every algorithm and each of the 7 models:
           (a) tuning and VALIDATION: model trained on train, scored on val,
           (b) TEST: model retrained on train+val, scored once on test.
Stage 3. Selection of the best model for each statistic: multi-criteria
         ranking on VALIDATION (value accuracy + decision quality, equal
         weights). Only then are the test results written (table, confusion
         matrices, predicted-vs-measured figure) with the selected model
         highlighted - the test CONFIRMS the choice but does not influence it.

Consistency of the numbers: the validation values (model-selection table) and
the test values (tab_test_metrics, confusion matrices) DIFFER by design: they
use other CPU points and another model (train vs train+val). Every table and
figure states the subset and n. Both report the same decision metrics: BA
and F1.

Stage 4. Optimal CPU and RAM: the smallest CPU at which the mean and the p95
         are saturated at the same time (std and CV reported descriptively).
Stage 5. Final figures.
Stage 6. Supplementary analyses (supplementary_analyses.py): confidence
         intervals, ablation of the residual correction and isotonic
         regression, sensitivity to the threshold and to the consistency
         filter, hyperparameter tables.

Results: results/ (subfolders 1_... to 5_...).
CPU everywhere in cores (--cpus), with CPU_DECIMALS decimal places.
"""

from __future__ import annotations

import shutil

import joblib
import numpy as np
import pandas as pd

import supplementary_analyses
from config import (ALGORITHMS, DIR_FINAL, DIR_MODELS, DIR_OPTIMUM, DIR_SPLIT,
                    DIR_SUPPLEMENTARY, FILE_SIZES, FINAL_MODELS_FILE, MODEL_ORDER,
                    RUN_FILTER_SENSITIVITY, RUN_SUPPLEMENTARY_ANALYSES, STAT_FOLDERS, STATISTICS,
                    TAIL, display_name)
from data import features_of, format_size, load_dataset, target_of
from latex_tables import cpu_fmt, mdpi_table, write_selection_table, write_test_table
from metrics import (POINT_KEYS, classification_metrics, evaluation_thresholds,
                     regression_metrics, saturation_labels)
from models import fit, get_models, tune
from operating_zones import plot_all_sizes as plot_operating_zones
from optimum import ResourceOptimizer, StatisticCurve
from plots import (plot_algorithm_optimum, plot_all_optimum_curves, plot_confusion_separate,
                   plot_knee_comparison, plot_predicted_vs_measured, plot_resource_map,
                   plot_savings, plot_savings_separate, plot_selection_ranks, plot_split_map)
from split import make_split, split_summary, write_split_table


def header(text: str) -> None:
    print("\n" + "=" * 72 + f"\n  {text}\n" + "=" * 72)


# ===========================================================================
# STAGE 1
# ===========================================================================

def stage_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    header("STAGE 1: data and training / validation / test split")
    # remove the results of the previous run, so no stale figures remain
    for folder in (DIR_SPLIT, DIR_MODELS, DIR_OPTIMUM, DIR_FINAL, DIR_SUPPLEMENTARY):
        shutil.rmtree(folder, ignore_errors=True)
    DIR_SPLIT.mkdir(parents=True, exist_ok=True)

    data, rejected = load_dataset(return_rejected=True)
    agg = make_split(data)
    agg.to_csv(DIR_SPLIT / "dataset_with_split.csv", index=False)

    table, shares = split_summary(agg)
    print(table.to_string())
    print("Share [%]: " + ", ".join(f"{k} {v:.1f}" for k, v in shares.loc["Total"].items()))
    write_split_table(table, shares, DIR_SPLIT / "tab_split.tex")
    plot_split_map(agg, DIR_SPLIT / "split_map.pdf")
    return agg, rejected


# ===========================================================================
# STAGE 2
# ===========================================================================

def stage_compare(agg: pd.DataFrame, stat: str, write: bool = True):
    """Train, tune and evaluate all models for one statistic.

    ``write=False`` - no files are written (rerun without the filter in stage 6).
    """
    header(f"STAGE 2 [{STATISTICS[stat]}]: comparison of 7 models (separately per algorithm)")
    out = DIR_MODELS / STAT_FOLDERS[stat]
    if write:
        out.mkdir(parents=True, exist_ok=True)
    models = get_models()

    agg = agg.copy()
    rows, test_rows = [], []
    best_params = {}

    for algorithm in ALGORITHMS:
        data = agg[agg["algorithm"] == algorithm]
        if data.empty:
            continue
        parts = {s: data[data["split"] == s] for s in ("train", "val", "test")}
        trainval = pd.concat([parts["train"], parts["val"]])
        print(f"\n  {algorithm}  (train {len(parts['train'])}, val {len(parts['val'])}, "
              f"test {len(parts['test'])})")

        for name in MODEL_ORDER:
            model, grid = models[name]
            params, val_mae = tune(model, grid,
                                   features_of(parts["train"]), target_of(parts["train"], stat),
                                   features_of(parts["val"]), target_of(parts["val"], stat))
            # model trained on train ONLY (validation metrics for model selection)
            trained = fit(model, params, features_of(parts["train"]),
                          target_of(parts["train"], stat))
            agg.loc[data.index, f"valcurve_{name}"] = 10 ** trained.predict(features_of(data))

            final = fit(model, params, features_of(trainval), target_of(trainval, stat))

            test_pred = final.predict(features_of(parts["test"]))
            m = regression_metrics(target_of(parts["test"], stat), test_pred)
            rows.append({"algorithm": algorithm, "model": name, "val_MAE": val_mae,
                         "n_val": len(parts["val"]),
                         "params": str(params), **{f"test_{k}": v for k, v in m.items()}})
            best_params[(algorithm, name)] = params

            # predictions for ALL points of the algorithm (model curve)
            agg.loc[data.index, f"pred_{name}"] = 10 ** final.predict(features_of(data))
            test_rows.append(pd.DataFrame({
                "model": name, "algorithm": algorithm,
                "file": parts["test"]["file"].to_numpy(), "cpu": parts["test"]["cpu"].to_numpy(),
                "true": parts["test"][stat].to_numpy(), "pred": 10 ** test_pred}))

            print(f"    {name:<14} val MAE = {val_mae:.3f}   test MAE = {m['MAE_log10']:.3f} "
                  f"(×{10 ** m['MAE_log10']:.2f})   {params}")

    results = pd.DataFrame(rows)
    if write:
        results.to_csv(out / "model_results_per_algorithm.csv", index=False)
    test_rows = pd.concat(test_rows)

    # --- pooled regression metrics (all test combinations) ---
    pooled = {}
    predictions = {}
    for name in MODEL_ORDER:
        t = test_rows[test_rows["model"] == name]
        pooled[name] = regression_metrics(np.log10(t["true"]), np.log10(t["pred"]))
        predictions[name] = {"true": t["true"].to_numpy(), "pred": t["pred"].to_numpy(),
                             "algorithm": t["algorithm"].to_numpy()}

    # --- saturation detection: true labels from the measurements ---
    # thresholds from train+val only: the spread of the test data does not affect evaluation
    thresholds = evaluation_thresholds(agg, stat)
    truth = saturation_labels(agg, stat, thresholds)

    def decision(column, split):
        predicted = saturation_labels(agg, column, thresholds)
        merged = truth.merge(predicted[POINT_KEYS + ["saturated"]],
                             on=POINT_KEYS, suffixes=("_true", "_pred"))
        part = merged[merged["split"] == split]
        return classification_metrics(part["saturated_true"], part["saturated_pred"])

    # TEST: model trained on train+val (bare model - no residual correction, no isotonic fit)
    cms, cls_metrics = {}, {}
    for name in MODEL_ORDER:
        cls_metrics[name], cms[name] = decision(f"pred_{name}", "test")

    # VALIDATION: model trained on train only (basis of the model selection)
    val_rows = agg["split"] == "val"
    val_metrics = {}
    for name in MODEL_ORDER:
        v = agg[val_rows]
        reg = regression_metrics(np.log10(v[stat]), np.log10(v[f"valcurve_{name}"]))
        cls, _ = decision(f"valcurve_{name}", "val")
        val_metrics[name] = {**reg, **cls}
    val_summary = pd.DataFrame(val_metrics).T
    val_summary.index.name = "Model"
    if write:
        val_summary.to_csv(out / "validation_metrics_pooled.csv")

    test_summary = pd.DataFrame({name: {**pooled[name], **cls_metrics[name]}
                                 for name in MODEL_ORDER}).T
    test_summary.index.name = "Model"
    if write:
        test_summary.to_csv(out / "test_metrics_pooled.csv")

    n_info = {
        "val": {"combinations": int(val_rows.sum()),
                "points": int((truth["split"] == "val").sum())},
        "test": {"combinations": int((agg["split"] == "test").sum()),
                 "points": int((truth["split"] == "test").sum())},
    }
    test_report = {"summary": test_summary, "cms": cms, "cls": cls_metrics,
                   "predictions": predictions, "pooled": pooled, "n": n_info,
                   # for stage 6: data with predictions, thresholds, labels and test rows
                   "agg": agg, "thresholds": thresholds, "truth": truth,
                   "test_rows": test_rows}
    return results, best_params, val_summary, test_report


# ===========================================================================
# STAGE 3
# ===========================================================================

# Model-selection criteria (computed on VALIDATION) in two equally weighted groups:
#   value accuracy   - how close the predicted runtime is to the truth,
#   decision quality - how well the model detects resource saturation.
# (column, label, higher is better)
SELECTION_GROUPS = {
    "value accuracy": [("MAE_log10", "MAE", False), ("MdAPE_pct", "MdAPE", False),
                       ("FAC2", "FAC2", True), ("R2", "R²", True)],
    "decision quality": [("balanced_accuracy", "BA", True), ("F1", "F1", True)],
}


def rank_models(val_summary: pd.DataFrame) -> pd.DataFrame:
    """Multi-criteria model ranking on the validation set.

      1. every metric ranks the models (1 = best, ties = average rank);
         ranks are computed from UNROUNDED metric values,
      2. the mean rank is computed within each group,
      3. final score = mean of the two groups (equal weights, so 4 similar
         accuracy metrics do not outvote 2 decision metrics),
      4. the lowest score wins; ties are broken by MAE.
    A missing value (e.g. F1 of a model that never predicts saturation)
    gets the worst rank.
    """
    ranks = pd.DataFrame(index=val_summary.index)
    for group, metrics in SELECTION_GROUPS.items():
        for column, label, higher in metrics:
            values = val_summary[column].astype(float)
            ranks[label] = values.rank(ascending=not higher, method="average",
                                       na_option="bottom")
        ranks[f"{group} (mean rank)"] = ranks[[m[1] for m in metrics]].mean(axis=1)
    ranks["Final score"] = ranks[[f"{g} (mean rank)" for g in SELECTION_GROUPS]].mean(axis=1)
    order = ranks.assign(mae=val_summary["MAE_log10"]).sort_values(["Final score", "mae"])
    return ranks.loc[order.index]


def stage_select(results: pd.DataFrame, val_summary: pd.DataFrame, stat: str, n_info: dict,
                 write: bool = True):
    header(f"STAGE 3 [{STATISTICS[stat]}]: selection of the best model (validation ranking)")
    out = DIR_OPTIMUM / "model_selection"
    ranks = rank_models(val_summary)
    best_model = ranks.index[0]

    show = val_summary.loc[ranks.index, ["MAE_log10", "MdAPE_pct", "FAC2", "R2",
                                         "accuracy", "balanced_accuracy", "F1"]].round(3)
    show["score"] = ranks["Final score"].round(2)
    print("VALIDATION metrics (model trained on train) and final score (lower = better):")
    print(show.to_string())
    print(f"\n  BEST MODEL: {best_model}")
    best = (results[results["model"] == best_model].set_index("algorithm")
            .reindex([a for a in ALGORITHMS if a in results["algorithm"].values]))
    if not write:
        return best.assign(model=best_model), best_model, list(ranks.index)

    out.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(out / f"ranking_{STAT_FOLDERS[stat]}.csv")
    plot_selection_ranks(ranks, val_summary, best_model, stat,
                         out / f"ranking_{STAT_FOLDERS[stat]}.pdf", n_info["val"])

    summary = val_summary.assign(score=ranks["Final score"])
    write_selection_table(summary, list(ranks.index), best_model, stat,
                          out / f"tab_model_selection_{STAT_FOLDERS[stat]}.tex")

    best.to_csv(out / f"selected_model_per_algorithm_{STAT_FOLDERS[stat]}.csv")
    return best.assign(model=best_model), best_model, list(ranks.index)


def stage_test_report(report: dict, stat: str, best_model: str, order: list[str]) -> None:
    """TEST results - written after the model selection, with the selected model
    highlighted. Rows in the order of the validation ranking."""
    header(f"STAGE 3b [{STATISTICS[stat]}]: results on the test set")
    out = DIR_MODELS / STAT_FOLDERS[stat]
    summary = report["summary"]
    print(summary.loc[order, ["R2", "MAE_log10", "MdAPE_pct", "FAC2", "accuracy",
                              "balanced_accuracy", "F1", "FP_under_provisioning",
                              "FN_over_provisioning"]].round(3).to_string())

    write_test_table(summary, order, best_model, stat, out / "tab_test_metrics.tex")

    plot_confusion_separate(report["cms"], report["cls"], out / "confusion_matrices",
                            stat, best_model)
    plot_predicted_vs_measured(report["predictions"], report["pooled"],
                               out / "predicted_vs_measured_test.pdf", stat, best_model)


# ===========================================================================
# STAGE 4
# ===========================================================================

def stage_optimum(agg: pd.DataFrame, best: dict, best_params: dict, write: bool = True):
    header("STAGE 4: optimal resources - performance (μ) and stability (p95)")
    if write:
        DIR_OPTIMUM.mkdir(parents=True, exist_ok=True)
    models = get_models()

    optimizers, results, rows = {}, {}, []
    for algorithm in [a for a in ALGORITHMS if a in agg["algorithm"].unique()]:
        data = agg[agg["algorithm"] == algorithm]
        curves = {}
        for stat in ("mean", TAIL):
            name = best[stat].loc[algorithm, "model"]
            curves[stat] = StatisticCurve(algorithm, data, stat, name, models[name][0],
                                          best_params[stat][(algorithm, name)])
        optimizer = ResourceOptimizer(curves)
        optimizers[algorithm] = optimizer
        results[algorithm] = [optimizer.optimum(s) for s in FILE_SIZES]
        rows += [{k: v for k, v in r.items() if k != "knees"} for r in results[algorithm]]
        if write:
            plot_algorithm_optimum(optimizer, results[algorithm],
                                   DIR_OPTIMUM / f"optimum_{algorithm}.pdf")

    table = pd.DataFrame(rows)
    if not write:
        return optimizers, results, table
    table.to_csv(DIR_OPTIMUM / "optimal_resources.csv", index=False)
    write_optimum_tables(table, list(optimizers))

    joblib.dump(optimizers, FINAL_MODELS_FILE)
    print(f"[OK] Saved final models: {FINAL_MODELS_FILE.relative_to(FINAL_MODELS_FILE.parents[1])}")
    return optimizers, results, table


def write_optimum_tables(table: pd.DataFrame, algorithms: list[str]) -> None:
    """Console summary and LaTeX tables of the optimal resources."""
    sizes = [format_size(s) for s in FILE_SIZES]

    def symbol(r):
        return "μ" if r["decided_by"] == "mean" else "p95"

    print("Optimal CPU [cores] (μ = decided by the mean, p95 = decided by stability):")
    view = table.assign(v=table.apply(lambda r: f"{cpu_fmt(r['cpu'])} {symbol(r)}", axis=1))
    print(view.pivot(index="algorithm", columns="file_size", values="v")
          .reindex(index=algorithms, columns=sizes).to_string())
    share = (table["decided_by"] == TAIL).mean() * 100
    print(f"Stability (p95) required more CPU than the mean in {share:.0f}% of cases")

    def wide_of(cell_fn):
        w = table.assign(cell=table.apply(cell_fn, axis=1)).pivot(
            index="algorithm", columns="file_size", values="cell").reindex(
            index=algorithms, columns=sizes)
        w.index = [display_name(a) for a in w.index]
        w.index.name = "Algorithm"
        return w

    # --- thresholds ---
    mdpi_table(wide_of(lambda r: f"{r['threshold_mean_pct']:.0f} / {r[f'threshold_{TAIL}_pct']:.0f}"),
               DIR_OPTIMUM / "tab_thresholds.tex",
               "Saturation thresholds [\\%] for the mean runtime / 95th percentile: the larger "
               "of 5\\% and twice the relative measurement uncertainty (bootstrap, 200 "
               "resamples of the 100 runs, and between-series spread).", "tab:thresholds", small=True)

    # --- main table: CPU / RAM ---
    def main_cell(r):
        mark = "\\mu" if r["decided_by"] == "mean" else "p95"
        star = ("" if r["saturated"] else "*") + ("\\dagger" if r["lower_bound"] else "")
        return f"{cpu_fmt(r['cpu'])}$^{{{mark}{star}}}$ / {r['ram']:g}"

    mdpi_table(wide_of(main_cell), DIR_OPTIMUM / "tab_optimal_resources.tex",
               "Optimal container resources for each algorithm: CPU limit [cores] / RAM [MB]. "
               "CPU is the smallest allocation beyond which any further increase improves "
               "neither the mean runtime nor its 95th percentile by more than the threshold "
               "(Table~\\ref{tab:thresholds}). Superscript: criterion that required more CPU "
               "($\\mu$ -- mean runtime, p95 -- tail runtime / stability); "
               "$^{*}$~saturation not reached within the measured CPU range; "
               "$^{\\dagger}$~lowest measured CPU for this file size (true optimum may be lower).",
               "tab:optimal_resources", small=True)

    # --- saturation points separately ---
    mdpi_table(wide_of(lambda r: f"{cpu_fmt(r['cpu_mean'])} / {cpu_fmt(r[f'cpu_{TAIL}'])}"),
               DIR_OPTIMUM / "tab_saturation_mean_vs_p95.tex",
               "Saturation points of the mean runtime and of its 95th percentile "
               "(CPU limit [cores], $\\mu$ / p95).", "tab:saturation_mean_p95", small=True)

    # --- performance and stability at the optimum ---
    def ms(seconds):
        """[ms] without scientific notation: 3 significant digits, large values as integers."""
        v = seconds * 1000
        return f"{v:.0f}" if v >= 100 else f"{v:.3g}"

    mdpi_table(wide_of(lambda r: f"{ms(r['mean_s'])} / {ms(r[f'{TAIL}_s'])}"),
               DIR_OPTIMUM / "tab_runtime_at_optimum.tex",
               "Predicted mean runtime / 95th percentile [ms] at the optimal resources.",
               "tab:latency_at_optimum", small=True)
    mdpi_table(wide_of(lambda r: f"{r['cv_pct']:.1f}"),
               DIR_OPTIMUM / "tab_cv_at_optimum.tex",
               "Coefficient of variation CV = $\\sigma/\\mu$ [\\%] at the optimal "
               "resources (descriptive measure of stability).", "tab:cv_at_optimum", small=True)


# ===========================================================================
# STAGE 5
# ===========================================================================

def stage_final_plots(optimizers: dict, results: dict, table: pd.DataFrame) -> None:
    header("STAGE 5: final figures")
    DIR_FINAL.mkdir(parents=True, exist_ok=True)
    plot_resource_map(table, DIR_FINAL / "optimal_resources_map.pdf")
    plot_knee_comparison(table, DIR_FINAL / "saturation_mean_vs_p95.pdf")
    plot_all_optimum_curves(optimizers, results, "mean",
                            DIR_FINAL / "mean_runtime_all_algorithms.pdf")
    plot_all_optimum_curves(optimizers, results, TAIL,
                            DIR_FINAL / "p95_runtime_all_algorithms.pdf")
    plot_savings(table, DIR_FINAL / "cpu_savings_and_cost.pdf")
    plot_savings_separate(table, DIR_FINAL / "cpu_savings_and_cost_separate")
    plot_operating_zones(optimizers)


# ===========================================================================
# STAGE 6
# ===========================================================================

def run_core(agg: pd.DataFrame) -> dict:
    """Stages 2-4 without writing files (rerun on other data, e.g. without the filter)."""
    best, best_params, reports, orders = {}, {}, {}, {}
    for stat in ("mean", TAIL):
        results, best_params[stat], val_summary, reports[stat] = stage_compare(agg, stat,
                                                                               write=False)
        best[stat], _, orders[stat] = stage_select(results, val_summary, stat,
                                                   reports[stat]["n"], write=False)
    _, _, table = stage_optimum(agg, best, best_params, write=False)
    return {"best": best, "reports": reports, "orders": orders, "table": table,
            "n_combinations": len(agg)}


def stage_supplementary(main: dict, optimizers: dict, rejected: pd.DataFrame) -> None:
    header(f"STAGE 6: supplementary analyses (folder {DIR_SUPPLEMENTARY.name})")
    DIR_SUPPLEMENTARY.mkdir(parents=True, exist_ok=True)
    supplementary_analyses.hyperparameter_tables(main["best"], main["best_params"],
                                                 DIR_SUPPLEMENTARY)
    supplementary_analyses.confidence_intervals(main["reports"], main["orders"], main["best"],
                                                DIR_SUPPLEMENTARY)
    supplementary_analyses.ablation(main["reports"], main["best"], DIR_SUPPLEMENTARY)
    supplementary_analyses.threshold_sensitivity(optimizers, main["table"], main["reports"],
                                                 main["best"], DIR_SUPPLEMENTARY)
    supplementary_analyses.excluded_table(rejected, DIR_SUPPLEMENTARY)
    if RUN_FILTER_SENSITIVITY:
        header("STAGE 6b: stages 2-4 rerun WITHOUT the consistency filter (no figures)")
        no_filter = run_core(make_split(load_dataset(factor=None)))
        supplementary_analyses.filter_sensitivity(main, no_filter, DIR_SUPPLEMENTARY)


def main() -> None:
    agg, rejected = stage_split()
    best, best_params, reports, orders = {}, {}, {}, {}
    for stat in ("mean", TAIL):
        results, best_params[stat], val_summary, reports[stat] = stage_compare(agg, stat)
        best[stat], best_model, orders[stat] = stage_select(results, val_summary, stat,
                                                            reports[stat]["n"])
        stage_test_report(reports[stat], stat, best_model, orders[stat])
    optimizers, optimum_results, table = stage_optimum(agg, best, best_params)
    stage_final_plots(optimizers, optimum_results, table)
    if RUN_SUPPLEMENTARY_ANALYSES:
        run = {"best": best, "best_params": best_params, "reports": reports,
               "orders": orders, "table": table, "n_combinations": len(agg)}
        stage_supplementary(run, optimizers, rejected)
    header("DONE - all results in the results/ folder")


if __name__ == "__main__":
    main()
