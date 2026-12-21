"""All figures of the project (one publication style).

Shared conventions, so that the figures are consistent across the paper:
  * family colours: AES - blue, ECC - green, RSA - red, hybrid - gold
    (lighter shade = smaller key / smaller file),
  * model colours: MODEL_COLORS from config.py, same order everywhere,
  * the model SELECTED on validation is always highlighted (frame / "selected"),
  * every model-evaluation figure states the subset and the number of points,
  * the CPU axis is always logarithmic, in cores (--cpus): 0.01, 0.1, 1 ...,
  * 10 algorithms: 3x3 grid + the hybrid centred in the 4th row (algorithm_grid),
  * algorithm names on figures via display_name() from config.py,
  * saved as PDF (vector graphics).

Files:
  1_data_split          split_map.pdf
  2_model_comparison    confusion_matrices/*.pdf, predicted_vs_measured_test.pdf,
                        predicted_vs_measured_knn.pdf
  3_optimal_resources   optimum_<algorithm>_mean.pdf, optimum_<algorithm>_p95.pdf,
                        model_selection/ranking_*.pdf
  4_final_figures       optimal_resources_map.pdf, mean/p95_runtime_all_algorithms.pdf,
                        saturation_mean_vs_p95.pdf, cpu_savings_and_cost(.pdf, _separate/)
"""

from __future__ import annotations

import math
import re

import matplotlib
matplotlib.use("Agg")   # render to files without a GUI (avoids Tkinter errors on Windows)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from config import (ALGORITHMS, COLORS, CPU_DECIMALS, CPU_LABEL, FAMILY_CMAPS, FILE_SIZES,
                    MODEL_COLORS, SPLIT_COLORS, STATISTICS, STAT_SYMBOLS, TAIL, display_name)
from data import format_size

# ===========================================================================
# Settings for 3_optimal_resources/optimum_<algorithm>_<stat>.pdf only.
# Two separate files per algorithm (mean and p95), no titles, legend in a
# column on the right. No other figure uses these settings.
# ===========================================================================
OPTIMUM_FONT_AXIS_LABEL = 20      # axis labels
OPTIMUM_FONT_AXIS_TICKS = 16      # tick labels
OPTIMUM_FONT_LEGEND = 17          # legend entries
OPTIMUM_FONT_LEGEND_TITLE = 18    # legend title ("File size")

OPTIMUM_FIG_SIZE = (11, 7)        # inches; the legend takes the right part
# Fixed axes position [left, bottom, width, height] (figure fractions), so the
# data area has the same size with the legend (p95) and without it (mean).
# Saving with bbox_inches="tight" trims only the empty margins.
OPTIMUM_AXES_RECT = [0.12, 0.13, 0.56, 0.82]
# Legend only on the figures of this statistic.
OPTIMUM_LEGEND_ON = "p95"
OPTIMUM_X_LABEL = CPU_LABEL

# Range of the family colour map (a darker range keeps the lightest curves visible).
OPTIMUM_COLOR_RANGE = (0.40, 1.00)
# Every file size also has its own marker - distinguishable in greyscale.
OPTIMUM_SIZE_MARKERS = ["o", "s", "^", "D", "P"]
OPTIMUM_LINE_WIDTH = 2.4
OPTIMUM_MARKER_SIZE = 55

# ===========================================================================
# Single-model figure - 2_model_comparison/predicted_vs_measured_knn.pdf
# The model name is matched ignoring case and special characters, so "KNN",
# "kNN", "k-NN", "KNN regressor" etc. all match.
# ===========================================================================
SINGLE_MODEL_KEY = "knn"
SINGLE_MODEL_TAG = "knn"          # file-name suffix

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "#d0d0d0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,          # embed fonts as TrueType (required by many publishers)
})

CPU_FORMATTER = mticker.FuncFormatter(lambda v, _: f"{v:g}")


def save_figure(fig, path) -> None:
    """Save a figure as PDF and close it."""
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figure: {path.parent.name}/{path.name}")


def title_color(algorithm: str):
    """Title colour: the algorithm colour darkened, so light shades stay readable."""
    r, g, b = to_rgb(COLORS[algorithm])
    return (r * 0.7, g * 0.7, b * 0.7)


def family(algorithm: str) -> str:
    """AES / ECC / RSA / HYBRID - the part of the name before the first '-'."""
    return algorithm.split("-")[0]


def family_breaks(algorithms: list[str]) -> list[float]:
    """Positions of the lines separating the families (e.g. 2.5, 5.5, 8.5)."""
    return [i - 0.5 for i in range(1, len(algorithms))
            if family(algorithms[i]) != family(algorithms[i - 1])]


def algorithm_handles(algorithms=ALGORITHMS) -> list:
    """Legend handles with the colour of every algorithm."""
    return [Patch(facecolor=COLORS[a], label=display_name(a)) for a in algorithms]


def file_size_colors(algorithm: str, n: int) -> list:
    """``n`` shades of the algorithm family colour map (lighter = smaller file)."""
    cmap = plt.get_cmap(FAMILY_CMAPS[family(algorithm)])
    return [cmap(v) for v in np.linspace(0.35, 0.95, n)]


def algorithm_grid(fig, algorithms=ALGORITHMS, ncols: int = 3, **gridspec_kw):
    """Algorithm panels in a grid of ``ncols`` per row.

    An incomplete last row is CENTRED (10 algorithms: 3x3 + the hybrid centred
    in the 4th row). The grid has 2*ncols half-columns; each panel spans two.

    Returns
    -------
    (dict algorithm -> axes,
     algorithms with no panel below them -> get the x label,
     first panels of the rows -> get the y label)
    """
    n = len(algorithms)
    nrows = math.ceil(n / ncols)
    gs = fig.add_gridspec(nrows, 2 * ncols, **gridspec_kw)
    axes, where = {}, {}
    for i, algorithm in enumerate(algorithms):
        row, col = divmod(i, ncols)
        in_row = min(ncols, n - row * ncols)
        start = (ncols - in_row) + 2 * col
        axes[algorithm] = fig.add_subplot(gs[row, start:start + 2])
        where[algorithm] = (row, start)
    bottom = [a for a, (r, s) in where.items()
              if not any(r2 == r + 1 and abs(s2 - s) < 2 for r2, s2 in where.values())]
    left = [a for a, (r, s) in where.items()
            if s == min(s2 for r2, s2 in where.values() if r2 == r)]
    return axes, bottom, left


def size_handles(sizes: list[str], kind: str = "line") -> list:
    """Legend of the file sizes in shades of grey (lighter = smaller)."""
    grey = plt.get_cmap("Greys")
    shades = np.linspace(0.35, 0.95, len(sizes))
    if kind == "line":
        return [Line2D([0], [0], color=grey(v), linewidth=2.5, label=s)
                for v, s in zip(shades, sizes)]
    return [Patch(facecolor=grey(v), edgecolor="black", linewidth=0.3, label=s)
            for v, s in zip(shades, sizes)]


def log_cpu_axis(ax) -> None:
    """Logarithmic CPU axis [cores]: 0.01, 0.02, 0.05, 0.1 ... 1, 2."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(CPU_FORMATTER)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def _algorithm_of_label(text: str):
    """Display name -> algorithm key (e.g. 'RSA-2048 (hybrid)' -> 'HYBRID-RSA-2048')."""
    return {display_name(a): a for a in COLORS}.get(text)


def color_algorithm_ticks(labels, bold: bool = True) -> None:
    """Colour (and optionally embolden) tick labels that are algorithm names."""
    for label in labels:
        algorithm = _algorithm_of_label(label.get_text())
        if algorithm:
            label.set_color(title_color(algorithm))
            if bold:
                label.set_fontweight("bold")


# ===========================================================================
# 1. DATA SPLIT
# ===========================================================================

def plot_split_map(agg, path) -> None:
    """Split map: for every algorithm a file x CPU grid,
    colour = subset (train / val / test), x = not measured."""
    cpu_levels = np.sort(agg["cpu"].unique())
    sizes = np.sort(agg["file_bytes"].unique())
    codes = {"train": 1, "val": 2, "test": 3}
    cmap = ListedColormap(["white", SPLIT_COLORS["train"], SPLIT_COLORS["val"],
                           SPLIT_COLORS["test"]])

    algorithms = [a for a in ALGORITHMS if a in agg["algorithm"].unique()]
    fig = plt.figure(figsize=(16, 3.35 * math.ceil(len(algorithms) / 3)))
    axes, bottom, left = algorithm_grid(fig, algorithms)
    for algorithm, ax in axes.items():
        points = (agg[agg["algorithm"] == algorithm]
                  .groupby(["file_bytes", "cpu"])["split"].first())
        grid = np.zeros((len(sizes), len(cpu_levels)))
        for (size, cpu), split in points.items():
            grid[np.searchsorted(sizes, size), np.searchsorted(cpu_levels, cpu)] = codes[split]

        ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto", origin="lower")
        for i in range(len(sizes)):
            for j in range(len(cpu_levels)):
                if grid[i, j] == 0:
                    ax.text(j, i, "×", ha="center", va="center", color="grey", fontsize=10)
        ax.set_xticks(range(len(cpu_levels)))
        ax.set_xticklabels([f"{c:g}" for c in cpu_levels], rotation=60, fontsize=8.5)
        ax.set_yticks(range(len(sizes)))
        ax.set_yticklabels([format_size(s) for s in sizes], fontsize=9)
        ax.set_xticks(np.arange(-0.5, len(cpu_levels)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(sizes)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5, linestyle="-")
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        n = points.value_counts()
        ax.set_title(f"{display_name(algorithm)}\n", fontsize=12, color=title_color(algorithm),
                     fontweight="bold")
        ax.text(0.5, 1.02, f"points: train {n.get('train', 0)} · val {n.get('val', 0)} · "
                f"test {n.get('test', 0)}", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=8.5, color="dimgrey")

    for algorithm in bottom:
        axes[algorithm].set_xlabel(CPU_LABEL)
    for algorithm in left:
        axes[algorithm].set_ylabel("File size")

    fig.legend(handles=[
        Patch(facecolor=SPLIT_COLORS["train"], label="Training"),
        Patch(facecolor=SPLIT_COLORS["val"], label="Validation"),
        Patch(facecolor=SPLIT_COLORS["test"], label="Test"),
        Patch(facecolor="white", edgecolor="grey", label="× not measured / removed"),
    ], loc="lower center", ncol=4, fontsize=10.5, bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.tight_layout()
    save_figure(fig, path)


# ===========================================================================
# 2. MODEL COMPARISON (TEST set)
# ===========================================================================

def _fmt(v) -> str:
    return "–" if v != v else f"{v:.3f}"


def plot_confusion_separate(cms: dict, metrics: dict, folder, stat: str, selected: str) -> None:
    """Confusion matrix of saturation detection - one file per model.

    Each cell shows the NUMBER of points (large) and the share of the row
    (small). Below the title: accuracy, balanced accuracy and F1 computed from
    the whole matrix - the same names as in the tables.
    """
    folder.mkdir(parents=True, exist_ok=True)
    labels = ["Not saturated", "Saturated"]
    for model, cm in cms.items():
        share = cm / cm.sum(axis=1, keepdims=True) * 100
        fig, ax = plt.subplots(figsize=(4.8, 4.5))
        ax.imshow(share, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                dark = share[i, j] > 55
                kind = ["TN", "FP", "FN", "TP"][2 * i + j]
                ax.text(j, i - 0.08, f"{cm[i, j]}", ha="center", va="center", fontsize=20,
                        fontweight="bold", color="white" if dark else "black")
                ax.text(j, i + 0.22, f"{kind} · {share[i, j]:.1f}% of row", ha="center",
                        va="center", fontsize=9, color="white" if dark else "dimgrey")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(labels, rotation=90, va="center")
        ax.set_xlabel("Predicted by model")
        ax.set_ylabel("Measured")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

        m = metrics[model]
        tag = "  (selected)" if model == selected else ""
        ax.set_title(f"{model}{tag}", fontsize=12, color=MODEL_COLORS[model],
                     fontweight="bold", pad=34)
        ax.text(0.5, 1.02, f"{STATISTICS[stat]} · test set, n = {int(cm.sum())} points\n"
                f"Acc. = {m['accuracy']:.3f} · BA = {m['balanced_accuracy']:.3f}"
                f" · F1 = {_fmt(m['F1'])}", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=9.5)
        safe = model.lower().replace(" ", "_")
        fig.tight_layout()
        save_figure(fig, folder / f"confusion_{safe}.pdf")


def plot_predicted_vs_measured(predictions: dict, metrics: dict, path, stat: str,
                               selected: str, ncols: int = 3) -> None:
    """Predicted vs measured on the test set - one panel per model.

    Layout: rows of ``ncols`` panels (for 7 models: 3 + 3 + 1); the legend
    fills the free cells of the last row. The model selected on validation
    has a black frame. Fonts are enlarged for the mean only (stat == "mean");
    the p95 figure keeps the default sizes.

    A separate figure of the kNN model alone is written to the same folder
    (predicted_vs_measured_knn.pdf), see _plot_predicted_vs_measured_single.
    """
    enlarge = stat == "mean"
    if enlarge:
        font_title = 16       # model names
        font_metrics = 14     # R2, MAE, FAC2
        font_axis = 17        # axis labels
        font_ticks = 14       # tick labels
        font_legend = 20      # algorithm names in the legend
        font_legend_title = 22
        panel_width, panel_height = 6.8, 6.5
    else:
        font_title = 10.5
        font_metrics = 10.5
        font_axis = None     # global defaults
        font_ticks = None
        font_legend = 10.5
        font_legend_title = 11
        panel_width, panel_height = 4.6, 4.7

    models = list(predictions)
    n_models = len(models)
    nrows = int(np.ceil((n_models + 1) / ncols))        # +1 cell for the legend
    fig = plt.figure(figsize=(panel_width * ncols, panel_height * nrows))
    gs = fig.add_gridspec(nrows, ncols)
    axes = [fig.add_subplot(gs[i // ncols, i % ncols]) for i in range(n_models)]

    all_t = np.concatenate([np.concatenate([p["true"], p["pred"]]) for p in predictions.values()])
    low, high = all_t.min() / 2, all_t.max() * 2
    line = np.array([low, high])
    decades = mticker.LogLocator(base=10, numticks=12)

    for ax, model in zip(axes, models):
        p = predictions[model]
        ax.fill_between(line, line / 2, line * 2, color="grey", alpha=0.15, linewidth=0)
        ax.plot(line, line, color="black", linewidth=0.8)
        for algorithm in ALGORITHMS:
            mask = p["algorithm"] == algorithm
            ax.scatter(p["true"][mask], p["pred"][mask], s=11, alpha=0.8,
                       color=COLORS[algorithm], edgecolors="none")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.xaxis.set_major_locator(decades)
        ax.yaxis.set_major_locator(decades)
        ax.set_aspect("equal")
        ax.grid(which="major")
        if enlarge:
            ax.set_xlabel(f"Measured {STAT_SYMBOLS[stat]} [s]", fontsize=font_axis, labelpad=10)
            ax.set_ylabel(f"Predicted {STAT_SYMBOLS[stat]} [s]", fontsize=font_axis, labelpad=10)
            ax.tick_params(axis="both", which="major", labelsize=font_ticks, pad=6)
        else:
            ax.set_xlabel(f"Measured {STAT_SYMBOLS[stat]} [s]")
            ax.set_ylabel(f"Predicted {STAT_SYMBOLS[stat]} [s]")

        m = metrics[model]
        tag = " (selected)" if model == selected else ""
        if enlarge:
            # Separate lines keep the larger labels from overlapping.
            ax.set_title(f"{model}{tag}", fontsize=font_title,
                         color=MODEL_COLORS[model], fontweight="bold", pad=39)
            ax.text(0.5, 1.015,
                    f"$R^2$ = {m['R2']:.3f} · MAE = {m['MAE_log10']:.3f}\n"
                    f"FAC2 = {m['FAC2']:.3f}",
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=font_metrics, color=MODEL_COLORS[model])
        else:
            ax.set_title(f"{model}{tag}\n$R^2$ = {m['R2']:.3f} · MAE = {m['MAE_log10']:.3f} · "
                         f"FAC2 = {m['FAC2']:.3f}",
                         fontsize=font_title, color=MODEL_COLORS[model], fontweight="bold")
        if model == selected:
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(2.2)

    # Legend in the free cells of the last row (for 7 models: columns 2-3)
    first_free = n_models % ncols
    legend_ax = fig.add_subplot(gs[nrows - 1, first_free:])
    legend_ax.axis("off")
    n = len(next(iter(predictions.values()))["true"])
    handles = algorithm_handles() + [Patch(facecolor="grey", alpha=0.15, label="within 2× band")]
    if enlarge:
        legend_ax.legend(handles=handles, title=f"Test set, n = {n} combinations",
                         loc="center", ncol=2, fontsize=font_legend,
                         title_fontsize=font_legend_title, frameon=False,
                         labelspacing=1.15, columnspacing=1.5, handlelength=2.0)
    else:
        legend_ax.legend(handles=handles, title=f"Test set, n = {n} combinations",
                         loc="center", ncol=2, fontsize=font_legend,
                         title_fontsize=font_legend_title, frameon=False)

    fig.tight_layout()
    save_figure(fig, path)

    # Extra figure: the kNN model alone, same folder, same axis range.
    _plot_predicted_vs_measured_single(predictions, metrics, path, stat, selected,
                                       low, high)


def _normalize_model_name(name) -> str:
    """'k-NN regressor' -> 'knnregressor' (for comparing model names)."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _single_model_path(path):
    """predicted_vs_measured_test.pdf     -> predicted_vs_measured_knn.pdf
    predicted_vs_measured_test_p95.pdf -> predicted_vs_measured_knn_p95.pdf
    any other name                     -> <name>_knn.pdf
    so the mean and p95 figures never overwrite each other."""
    stem = path.stem
    if "test" in stem:
        stem = stem.replace("test", SINGLE_MODEL_TAG, 1)
    else:
        stem = f"{stem}_{SINGLE_MODEL_TAG}"
    return path.with_name(f"{stem}.pdf")


def _plot_predicted_vs_measured_single(predictions: dict, metrics: dict, path, stat: str,
                                       selected: str, low: float, high: float) -> None:
    """Predicted vs measured for one model (kNN) - a separate square figure
    with the legend on the right. Same axis range as the combined figure."""
    model = next((name for name in predictions
                  if _normalize_model_name(name).startswith(SINGLE_MODEL_KEY)), None)
    if model is None:
        print(f"[WARNING] No '{SINGLE_MODEL_KEY}' model among {list(predictions)} - "
              f"skipped {_single_model_path(path).name}")
        return

    enlarge = stat == "mean"
    if enlarge:
        font_title, font_metrics, font_axis, font_ticks = 18, 15, 18, 15
        font_legend, font_legend_title = 15, 16
        figure_size = (10.5, 7.0)
    else:
        font_title, font_metrics, font_axis, font_ticks = 12, 11, 11, 9.5
        font_legend, font_legend_title = 10, 11
        figure_size = (7.5, 5.0)

    p = predictions[model]
    m = metrics[model]
    line = np.array([low, high])
    decades = mticker.LogLocator(base=10, numticks=12)

    fig, ax = plt.subplots(figsize=figure_size)
    ax.fill_between(line, line / 2, line * 2, color="grey", alpha=0.15, linewidth=0)
    ax.plot(line, line, color="black", linewidth=0.8)
    for algorithm in ALGORITHMS:
        mask = p["algorithm"] == algorithm
        ax.scatter(p["true"][mask], p["pred"][mask], s=18, alpha=0.8,
                   color=COLORS[algorithm], edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.xaxis.set_major_locator(decades)
    ax.yaxis.set_major_locator(decades)
    ax.set_aspect("equal")
    ax.grid(which="major")
    ax.set_xlabel(f"Measured {STAT_SYMBOLS[stat]} [s]", fontsize=font_axis, labelpad=10)
    ax.set_ylabel(f"Predicted {STAT_SYMBOLS[stat]} [s]", fontsize=font_axis, labelpad=10)
    ax.tick_params(axis="both", which="major", labelsize=font_ticks, pad=6)

    tag = " (selected)" if model == selected else ""
    ax.set_title(f"{model}{tag}", fontsize=font_title, color=MODEL_COLORS[model],
                 fontweight="bold", pad=40 if enlarge else 32)
    ax.text(0.5, 1.015,
            f"$R^2$ = {m['R2']:.3f} · MAE = {m['MAE_log10']:.3f}\n"
            f"FAC2 = {m['FAC2']:.3f}",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=font_metrics, color=MODEL_COLORS[model])
    if model == selected:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(2.2)

    handles = algorithm_handles() + [Patch(facecolor="grey", alpha=0.15, label="within 2× band")]
    ax.legend(handles=handles, title=f"Test set, n = {len(p['true'])}",
              loc="upper left", bbox_to_anchor=(1.03, 1.0), frameon=False,
              fontsize=font_legend, title_fontsize=font_legend_title)

    fig.tight_layout()
    save_figure(fig, _single_model_path(path))


# ===========================================================================
# 3. MODEL SELECTION - ranking on the validation set
# ===========================================================================

def plot_selection_ranks(ranks, val_summary, best_model: str, stat: str, path,
                         n_val: dict) -> None:
    """Rank map: row = model (best first), column = VALIDATION metric.

    Colour = rank (green = 1); each cell shows the metric value and the rank.
    """
    metric_cols = [("MAE_log10", "MAE", "{:.3f}"), ("MdAPE_pct", "MdAPE [%]", "{:.1f}"),
                   ("FAC2", "FAC2", "{:.3f}"), ("R2", "R²", "{:.3f}"),
                   ("balanced_accuracy", "BA", "{:.3f}"), ("F1", "F1", "{:.3f}")]
    rank_labels = ["MAE", "MdAPE", "FAC2", "R²", "BA", "F1"]
    summary_cols = ["value accuracy (mean rank)", "decision quality (mean rank)", "Final score"]

    models = ranks.index.tolist()
    values = ranks[rank_labels + summary_cols].to_numpy(dtype=float)
    n = len(models)
    cmap = plt.get_cmap("RdYlGn_r")

    fig, ax = plt.subplots(figsize=(18, 0.9 * n + 3.0))
    ax.imshow(values, cmap=cmap, vmin=1, vmax=n, aspect="auto", alpha=0.85)

    def text_color(rank):
        r, g, b, _ = cmap((rank - 1) / (n - 1))
        return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.5 else "black"

    for i in range(n):
        for j, (column, _, fmt) in enumerate(metric_cols):
            v = val_summary.loc[models[i], column]
            text = "–" if np.isnan(v) else fmt.format(v)
            ax.text(j, i, f"{text}\n#{values[i, j]:g}", ha="center", va="center", fontsize=12,
                    color=text_color(values[i, j]))
        for k in range(3):
            j = len(metric_cols) + k
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=13,
                    fontweight="bold" if k == 2 else "normal", color=text_color(values[i, j]))
    best_row = models.index(best_model)
    ax.add_patch(Rectangle((-0.5, best_row - 0.5), values.shape[1], 1, fill=False,
                           edgecolor="black", linewidth=2.5))
    for x in (3.5, 5.5):
        ax.axvline(x, color="white", linewidth=4)

    ax.set_xticks(range(values.shape[1]))
    ax.set_xticklabels([m[1] for m in metric_cols] +
                       ["Value\naccuracy", "Decision\nquality", "Final\nscore"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=13, pad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks(range(n))
    ax.set_yticklabels(models, fontsize=14)
    for label in ax.get_yticklabels():
        label.set_color(MODEL_COLORS[label.get_text()])
        label.set_fontweight("bold")
    ax.set_xlabel(f"{STATISTICS[stat]} – VALIDATION set (models trained on training set only; "
                  f"n = {n_val['combinations']} combinations, {n_val['points']} points for "
                  f"saturation)\nvalue and #rank; green = better", fontsize=13, labelpad=15)
    fig.tight_layout()
    save_figure(fig, path)


# ===========================================================================
# 3. OPTIMAL RESOURCES - curves of one algorithm
# ===========================================================================

def _draw_curves(ax, optimizer, results: list, stat: str, colors=None, markers=None,
                 linewidth: float = 1.9, marker_size: float = 16):
    """Statistic vs CPU for every file size + saturation point.

    ``markers=None`` -> all measurements as circles (combined figures).
    """
    curve = optimizer.curves[stat]
    colors = colors or file_size_colors(optimizer.algorithm, len(results))
    markers = markers or ["o"] * len(results)
    measured = (curve.data.assign(v=np.log10(curve.data[stat]))
                .groupby(["file_bytes", "cpu"], as_index=False)["v"].mean())
    for r, color, marker in zip(results, colors, markers):
        k = r["knees"][stat]
        c = k["curve"]
        ax.plot(c["cpu"], c["value"], color=color, linewidth=linewidth, zorder=2)
        m = measured[measured["file_bytes"] == r["file_bytes"]]
        ax.scatter(m["cpu"], 10 ** m["v"], color=color, s=marker_size, marker=marker,
                   edgecolors="black", linewidths=0.35 if marker_size < 30 else 0.6,
                   zorder=3)
        v_opt = np.interp(np.log(k["cpu_exact"]), np.log(c["cpu"]), c["value"])
        ax.scatter([k["cpu_exact"]], [v_opt], marker="*", s=230, color=color,
                   edgecolors="black", linewidths=0.8, zorder=4)
    log_cpu_axis(ax)
    ax.set_yscale("log")
    ax.grid(which="major")
    return colors


def plot_algorithm_optimum(optimizer, results: list, path) -> None:
    """Statistic vs CPU for one algorithm - TWO separate files:
    <name>_mean.pdf and <name>_<TAIL>.pdf (e.g. optimum_AES-256_p95.pdf).

    No titles and no G sub-panels; the legend (on the p95 figure only) is a
    single column on the right, level with the axes. The axes have a fixed
    position, so both figures have the same data area. Every file size has its
    own colour (darker colour-map range) and its own marker.
    """
    n = len(results)
    cmap = plt.get_cmap(FAMILY_CMAPS[optimizer.algorithm.split("-")[0]])
    colors = [cmap(v) for v in np.linspace(*OPTIMUM_COLOR_RANGE, n)]
    markers = [OPTIMUM_SIZE_MARKERS[i % len(OPTIMUM_SIZE_MARKERS)] for i in range(n)]

    handles = [Line2D([0], [0], color=c, linewidth=OPTIMUM_LINE_WIDTH, marker=mk,
                      markersize=9, markeredgecolor="black", markeredgewidth=0.6,
                      label=r["file_size"])
               for r, c, mk in zip(results, colors, markers)]
    handles.append(Line2D([0], [0], marker="*", color="w", markerfacecolor="grey",
                          markeredgecolor="black", markersize=18, label="Saturation point"))

    for stat in ("mean", TAIL):
        fig = plt.figure(figsize=OPTIMUM_FIG_SIZE)
        ax = fig.add_axes(OPTIMUM_AXES_RECT)
        _draw_curves(ax, optimizer, results, stat, colors=colors, markers=markers,
                     linewidth=OPTIMUM_LINE_WIDTH, marker_size=OPTIMUM_MARKER_SIZE)

        ax.set_xlabel(OPTIMUM_X_LABEL, fontsize=OPTIMUM_FONT_AXIS_LABEL, labelpad=10)
        ax.set_ylabel(f"{STATISTICS[stat]} [s]", fontsize=OPTIMUM_FONT_AXIS_LABEL,
                      labelpad=10)
        ax.tick_params(axis="both", which="major", labelsize=OPTIMUM_FONT_AXIS_TICKS, pad=7)
        ax.tick_params(axis="both", which="minor", labelsize=OPTIMUM_FONT_AXIS_TICKS)

        if stat == OPTIMUM_LEGEND_ON:
            ax.legend(handles=handles, title="File size", loc="upper left",
                      bbox_to_anchor=(1.02, 1.0), ncol=1, frameon=False,
                      fontsize=OPTIMUM_FONT_LEGEND,
                      title_fontsize=OPTIMUM_FONT_LEGEND_TITLE,
                      labelspacing=0.8, handlelength=2.4)

        save_figure(fig, path.with_name(f"{path.stem}_{stat}.pdf"))


# ===========================================================================
# 4. FINAL FIGURES
# ===========================================================================

def plot_all_optimum_curves(optimizers: dict, results: dict, stat: str, path) -> None:
    """One panel per algorithm (3x3 + the hybrid in the 4th row): curves of the
    chosen statistic with the saturation point."""
    algorithms = [a for a in ALGORITHMS if a in optimizers]
    fig = plt.figure(figsize=(15, 4.15 * math.ceil(len(algorithms) / 3)))
    axes, bottom, left = algorithm_grid(fig, algorithms)
    sizes = [format_size(s) for s in FILE_SIZES]
    for algorithm, ax in axes.items():
        _draw_curves(ax, optimizers[algorithm], results[algorithm], stat)
        ax.set_title(display_name(algorithm), color=title_color(algorithm), fontweight="bold")
    for algorithm in bottom:
        axes[algorithm].set_xlabel(CPU_LABEL)
    for algorithm in left:
        axes[algorithm].set_ylabel(f"{STATISTICS[stat]} [s]")
    fig.tight_layout()
    fig.legend(handles=size_handles(sizes) + [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="grey",
               markeredgecolor="black", markersize=7, label="Measured"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="grey",
               markeredgecolor="black", markersize=15,
               label=f"Saturation point of {STAT_SYMBOLS[stat]}"),
    ], title="File size (lighter = smaller, line = model)", loc="lower center", ncol=7,
        fontsize=10.5, bbox_to_anchor=(0.5, -0.05), frameon=False)
    save_figure(fig, path)


def _pivot(table, column: str, algorithms: list[str], sizes: list[str]):
    return table.pivot(index="algorithm", columns="file_size", values=column).reindex(
        index=algorithms, columns=sizes)


def plot_resource_map(table, path) -> None:
    """Resource map: row = algorithm, column = file size.

    Colour = optimal CPU [cores, always CPU_DECIMALS decimals]; each cell shows
    the CPU and the RAM with the deciding criterion, e.g. '512 MB (μ)'.
    CPU marks:
      0.20   - the recommended CPU is a measured CPU level,
      ≈0.26  - value interpolated between measured levels,
      2.00*  - lowest measured CPU for the file (boundary estimate).
    No bold text and no note below the figure - explain μ, p95, ≈ and * in
    the figure caption.
    """
    algorithms = [a for a in ALGORITHMS if a in table["algorithm"].unique()]
    sizes = [format_size(s) for s in FILE_SIZES]
    cpu = _pivot(table, "cpu", algorithms, sizes)
    ram = _pivot(table, "ram", algorithms, sizes)
    lower = _pivot(table, "lower_bound", algorithms, sizes)
    measured = _pivot(table, "measured_cpu", algorithms, sizes)
    by = _pivot(table, "decided_by", algorithms, sizes)

    fig, ax = plt.subplots(figsize=(10.5, 0.85 * len(algorithms) + 0.85))
    norm = LogNorm(vmin=np.nanmin(cpu.values) * 0.8, vmax=np.nanmax(cpu.values) * 1.1)
    im = ax.imshow(cpu.values.astype(float), cmap="YlGnBu", norm=norm, aspect="auto")

    for i in range(len(algorithms)):
        for j in range(len(sizes)):
            value = cpu.values[i, j]
            color = "white" if norm(value) > 0.55 else "black"
            # * = lowest measured CPU for this file (the true optimum may be lower)
            mark = "*" if lower.values[i, j] else ""
            # ≈ = interpolated between measured CPU levels
            approx = "" if measured.values[i, j] else "≈"
            ax.text(j, i - 0.15, f"{approx}{value:.{CPU_DECIMALS}f}{mark}", ha="center",
                    va="center", fontsize=12.5, color=color)
            ax.text(j, i + 0.22, f"{ram.values[i, j]:g} MB ({STAT_SYMBOLS[by.values[i, j]]})",
                    ha="center", va="center", fontsize=9, color=color)

    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels(sizes, fontsize=11)
    ax.set_yticks(range(len(algorithms)))
    ax.set_yticklabels([display_name(a) for a in algorithms], fontsize=11)
    # Family colour only, not bold (the savings figures use bold).
    color_algorithm_ticks(ax.get_yticklabels(), bold=False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y in family_breaks(algorithms):
        ax.axhline(y, color="white", linewidth=4)
    ax.set_xlabel("File size")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    ticks = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 3)
             if norm.vmin <= t <= norm.vmax]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.{CPU_DECIMALS}f}" for t in ticks])
    cbar.minorticks_off()
    cbar.set_label(f"Optimal {CPU_LABEL}")
    fig.tight_layout()
    save_figure(fig, path)


def plot_knee_comparison(table, path) -> None:
    """Saturation point of the mean vs p95. A point above the diagonal means
    that stability (the tail) needs more CPU than performance alone."""
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    markers = dict(zip([format_size(s) for s in FILE_SIZES], ["o", "s", "^", "D", "P"]))
    low = min(table["cpu_mean"].min(), table[f"cpu_{TAIL}"].min()) / 1.5
    high = max(table["cpu_mean"].max(), table[f"cpu_{TAIL}"].max()) * 1.5
    ax.fill_between([low, high], [low, high], [high, high], color="#fdae6b", alpha=0.15,
                    linewidth=0)
    ax.plot([low, high], [low, high], color="black", linewidth=1)
    for _, r in table.iterrows():
        ax.scatter(r["cpu_mean"], r[f"cpu_{TAIL}"], color=COLORS[r["algorithm"]],
                   marker=markers[r["file_size"]], s=85, edgecolors="black", linewidths=0.6,
                   alpha=0.9, zorder=3)
    share = (table[f"cpu_{TAIL}"] > table["cpu_mean"]).mean() * 100
    ax.text(low * 1.25, high / 1.5, f"stability (p95) needs more CPU\n({share:.0f}% of cases)",
            fontsize=10, color="#d94801", va="top")
    ax.text(high / 1.25, low * 1.25, "mean runtime needs more CPU", fontsize=10,
            color="dimgrey", ha="right")
    log_cpu_axis(ax)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(CPU_FORMATTER)
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Saturation point of mean runtime μ – {CPU_LABEL}")
    ax.set_ylabel(f"Saturation point of p95 runtime – {CPU_LABEL}")
    ax.grid(which="major")
    handles = algorithm_handles() + [Line2D([], [], linestyle="none", label=" ")] + [
        Line2D([0], [0], marker=m, color="w", markerfacecolor="grey", markeredgecolor="black",
               markersize=8, label=size) for size, m in markers.items()]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    save_figure(fig, path)


# CPU saving and runtime cost at the optimum.
# Cost = remaining possible gain G(c*) - EXACTLY the quantity used in the
# saturation criterion, so every bar lies below its threshold.
SAVINGS_PANELS = [
    ("cpu_saving_pct", "CPU saving vs. maximum allocation [%]", None, "cpu_savings"),
    ("mean_gain_pct", "Remaining possible reduction of μ\nat optimal CPU [%]", "mean",
     "mean_runtime_cost"),
    (f"{TAIL}_gain_pct", "Remaining possible reduction of p95\nat optimal CPU [%]", TAIL,
     "p95_runtime_cost"),
]


def _savings_bars(ax, table, column: str, stat, algorithms: list[str], sizes: list[str]) -> None:
    width = 0.8 / len(sizes)
    values = _pivot(table, column, algorithms, sizes)
    for j, size in enumerate(sizes):
        positions = np.arange(len(algorithms)) + (j - (len(sizes) - 1) / 2) * width
        colors = [file_size_colors(a, len(sizes))[j] for a in algorithms]
        ax.bar(positions, values[size].to_numpy(dtype=float), width * 0.92, color=colors,
               edgecolor="black", linewidth=0.3)
        if stat:
            limits = _pivot(table, f"threshold_{stat}_pct", algorithms, sizes)
            ax.hlines(limits[size].to_numpy(dtype=float), positions - width * 0.46,
                      positions + width * 0.46, color="black", linewidth=1.8, zorder=3)
    ax.set_xticks(range(len(algorithms)))
    ax.set_xticklabels([display_name(a) for a in algorithms], rotation=30, ha="right")
    color_algorithm_ticks(ax.get_xticklabels())
    ax.grid(axis="y")
    for x in family_breaks(algorithms):
        ax.axvline(x, color="#bdbdbd", linewidth=0.8)


def _savings_legend(stat_present: bool) -> list:
    sizes = [format_size(s) for s in FILE_SIZES]
    handles = size_handles(sizes, kind="patch")
    if stat_present:
        handles.append(Line2D([0], [0], marker="_", color="black", linestyle="none",
                              markersize=12, markeredgewidth=1.6,
                              label="Saturation threshold"))
    return handles


def plot_savings(table, path) -> None:
    """CPU saving and remaining runtime gain at the optimum (three panels)."""
    algorithms = [a for a in ALGORITHMS if a in table["algorithm"].unique()]
    sizes = [format_size(s) for s in FILE_SIZES]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    for ax, (column, label, stat, _) in zip(axes, SAVINGS_PANELS):
        _savings_bars(ax, table, column, stat, algorithms, sizes)
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.legend(handles=_savings_legend(True), title="File size (lighter = smaller, in family "
               "colour)", ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.12),
               frameon=False)
    save_figure(fig, path)


def plot_savings_separate(table, folder) -> None:
    """The panels of :func:`plot_savings` as separate files."""
    folder.mkdir(parents=True, exist_ok=True)
    algorithms = [a for a in ALGORITHMS if a in table["algorithm"].unique()]
    sizes = [format_size(s) for s in FILE_SIZES]
    for column, label, stat, name in SAVINGS_PANELS:
        fig, ax = plt.subplots(figsize=(11, 5.2))
        _savings_bars(ax, table, column, stat, algorithms, sizes)
        ax.set_ylabel(label)
        ax.legend(handles=_savings_legend(bool(stat)),
                  title="File size (lighter = smaller, in family colour)",
                  ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        fig.tight_layout()
        save_figure(fig, folder / f"{name}.pdf")
