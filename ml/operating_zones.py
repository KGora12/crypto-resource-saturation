"""Operating-zone figure of the container.

Uses the models saved by run_all.py (run run_all.py first).

Usage:  python operating_zones.py
Output: results/4_final_figures/operating_zones/operating_zones_<size>.pdf

Layout: 3x3 (AES, ECC, RSA) + the RSA-2048 hybrid centred in the 4th row.
CPU in cores (--cpus), always with CPU_DECIMALS decimal places.
"""

from __future__ import annotations

import math

import joblib
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import (ALGORITHMS, COLORS, CPU_DECIMALS, CPU_LABEL, DIR_FINAL, FILE_SIZES,
                    FINAL_MODELS_FILE, TAIL, display_name)
from data import format_size
from plots import algorithm_grid, log_cpu_axis, plt, save_figure, title_color

OUTPUT_DIR = DIR_FINAL / "operating_zones"

# ===========================================================================
# Appearance
# ===========================================================================
FONT_FAMILY = "Arial"       # e.g. "DejaVu Sans", "Arial", "Times New Roman"
FONT_PANEL_TITLE = 20       # algorithm names
FONT_AXIS_LABEL = 18        # axis labels
FONT_AXIS_TICKS = 16        # tick labels
FONT_INFO_BOX = 16          # optimal CPU / RAM box
FONT_LEGEND = 18            # legend text

FIG_WIDTH = 20              # width of the whole figure [inches]
ROW_HEIGHT = 4.6            # height of one row of panels [inches]
LEGEND_COLUMNS = 4          # 8 entries -> 2 rows (4 + 4)
LEGEND_BOTTOM = 0.01        # vertical position of the legend
LEGEND_SPACE = 0.09         # bottom space reserved for the legend

X_LABEL = CPU_LABEL
Y_LABEL = "Runtime [s]"


def measured_points(optimizer, file_bytes: float):
    """Measured mean and p95 at every CPU level (geometric mean over RAM)."""
    d = optimizer.data[optimizer.data["file_bytes"] == file_bytes]
    g = (d.assign(lm=np.log10(d["mean"]), lt=np.log10(d[TAIL]))
          .groupby("cpu")[["lm", "lt"]].mean())
    return g.index.to_numpy(float), 10 ** g["lm"].to_numpy(), 10 ** g["lt"].to_numpy()


def model_name(optimizers: dict, stat: str) -> str:
    """Name of the model used for a statistic (e.g. 'kNN'); the generic 'model'
    if different algorithms use different models."""
    names = {o.curves[stat].model_name for o in optimizers.values()}
    return names.pop() if len(names) == 1 else "model"


def draw_panel(ax, optimizer, file_bytes: float) -> None:
    """Zones, model curves, measurements and the saturation point of one algorithm."""
    algorithm = optimizer.algorithm
    color = COLORS[algorithm]
    r = optimizer.optimum(file_bytes)

    cpu_low = optimizer.min_allowed_cpu(file_bytes)
    grid = np.geomspace(cpu_low, optimizer.cpu_levels[-1], 300)
    mu = optimizer.curves["mean"].predict(file_bytes, grid)
    tail = optimizer.curves[TAIL].predict(file_bytes, grid)

    # zones
    ax.axvspan(cpu_low, r["cpu"], color="#fcbba1", alpha=0.35, linewidth=0)
    ax.axvspan(r["cpu"], grid[-1], color="#d9d9d9", alpha=0.45, linewidth=0)

    # mean ... p95 band (explained in the figure caption) and both curves
    ax.fill_between(grid, mu, np.maximum(tail, mu), color=color, alpha=0.30, linewidth=0)
    ax.plot(grid, mu, color=color, linewidth=2.2)
    ax.plot(grid, tail, color=color, linewidth=1.3, linestyle="--")

    # measurements
    c, m, t = measured_points(optimizer, file_bytes)
    keep = c >= cpu_low
    ax.scatter(c[keep], m[keep], marker="o", s=18, color="black", zorder=4)
    ax.scatter(c[keep], t[keep], marker="^", s=22, facecolors="white", edgecolors="black",
               linewidths=0.8, zorder=4)

    # saturation point (optimum)
    mu_opt = float(optimizer.curves["mean"].predict(file_bytes, r["cpu"]))
    ax.axvline(r["cpu"], color="black", linestyle="--", linewidth=1.3)
    ax.scatter([r["cpu"]], [mu_opt], marker="*", s=300, color=color,
               edgecolors="black", linewidths=0.9, zorder=5)

    # Info box: optimal values; the deciding criterion in parentheses.
    symbol = "μ" if r["decided_by"] == "mean" else "p95"
    ax.text(0.97, 0.95,
            f"Optimal CPU = {r['cpu']:.{CPU_DECIMALS}f} cores ({symbol})\n"
            f"Optimal RAM = {r['ram']:g} MB\n"
            f"CPU saving {r['cpu_saving_pct']:.0f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=FONT_INFO_BOX,
            bbox=dict(facecolor="white", edgecolor="grey", alpha=0.9))

    log_cpu_axis(ax)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(grid[0], grid[-1])
    ax.grid(which="major")
    ax.tick_params(axis="both", which="major", labelsize=FONT_AXIS_TICKS, pad=5)
    ax.set_title(display_name(algorithm), fontsize=FONT_PANEL_TITLE,
                 color=title_color(algorithm), fontweight="bold")


def legend_handles(optimizers: dict) -> list:
    """Order chosen for column-wise filling (ncol=4):
    col. 1 - predictions, col. 2 - measurements, col. 3 - zones,
    col. 4 - saturation point and band. The mean...p95 band is explicitly
    labelled as NOT a confidence interval."""
    mean_model = model_name(optimizers, "mean")
    tail_model = model_name(optimizers, TAIL)
    return [
        Line2D([0], [0], color="grey", linewidth=2.2,
               label=f"Mean runtime μ  ({mean_model} model)"),
        Line2D([0], [0], color="grey", linewidth=1.3, linestyle="--",
               label=f"95th percentile runtime p95 ({tail_model} model)"),
        Line2D([0], [0], marker="o", color="black", linestyle="none", markersize=5,
               label="Measured mean runtime μ"),
        Line2D([0], [0], marker="^", color="black", markerfacecolor="white",
               linestyle="none", markersize=6,
               label="Measured 95th percentile runtime p95"),
        Patch(facecolor="#fcbba1", alpha=0.6, label="Under-provisioned zone"),
        Patch(facecolor="#d9d9d9", alpha=0.8, label="Over-provisioned zone"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="grey",
               markeredgecolor="black", markersize=15, label="Saturation point"),
        Patch(facecolor="grey", alpha=0.30, label="Range μ–p95 (not a confidence interval)"),
    ]


def plot_operating_zones(optimizers: dict, file_bytes: float, path) -> None:
    """Operating-zone figure of all algorithms for one file size."""
    # Local context: FONT_FAMILY does not affect other figures.
    with plt.rc_context({"font.family": FONT_FAMILY}):
        algorithms = [a for a in ALGORITHMS if a in optimizers]
        n_rows = math.ceil(len(algorithms) / 3)
        fig = plt.figure(figsize=(FIG_WIDTH, ROW_HEIGHT * n_rows / (1 - LEGEND_SPACE)))
        axes, bottom, left = algorithm_grid(fig, algorithms)
        for algorithm, ax in axes.items():
            draw_panel(ax, optimizers[algorithm], file_bytes)
        for algorithm in bottom:
            axes[algorithm].set_xlabel(X_LABEL, fontsize=FONT_AXIS_LABEL, labelpad=9)
        for algorithm in left:
            axes[algorithm].set_ylabel(Y_LABEL, fontsize=FONT_AXIS_LABEL, labelpad=9)

        fig.tight_layout(rect=(0, LEGEND_SPACE, 1, 0.99), h_pad=2.5, w_pad=2.0)
        fig.legend(handles=legend_handles(optimizers),
                   loc="lower center", ncol=LEGEND_COLUMNS, fontsize=FONT_LEGEND,
                   bbox_to_anchor=(0.5, LEGEND_BOTTOM),
                   columnspacing=1.7, labelspacing=1.2, handlelength=2.0, frameon=False)
        save_figure(fig, path)


def plot_all_sizes(optimizers: dict, folder=OUTPUT_DIR) -> None:
    """Operating-zone figures for every measured file size."""
    folder.mkdir(parents=True, exist_ok=True)
    for size in FILE_SIZES:
        plot_operating_zones(optimizers, size, folder / f"operating_zones_{format_size(size)}.pdf")


def main() -> None:
    if not FINAL_MODELS_FILE.exists():
        raise SystemExit("[ERROR] Run first: python run_all.py")
    plot_all_sizes(joblib.load(FINAL_MODELS_FILE))


if __name__ == "__main__":
    main()
