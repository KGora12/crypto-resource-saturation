"""
extra_plots.py – WYKRES "STREF PRACY" KONTENERA
===============================================
Korzysta z modeli zapisanych przez run_all.py (najpierw uruchom run_all.py).

Uruchom: python extra_plots.py
Wynik: wyniki/4_wykresy_koncowe/operating_zones_<rozmiar>.pdf

Układ: 3×3 (AES, ECC, RSA) + hybryda RSA-2048 w 4. wierszu, wyśrodkowana.
CPU w rdzeniach (--cpus), zawsze z CPU_DECIMALS miejscami po przecinku.
"""

import math

import joblib
import matplotlib.ticker as mticker
import numpy as np

from config import (ALGORITHMS, COLORS, CPU_DECIMALS, CPU_LABEL, DIR_FINAL, RESULTS_DIR,
                    TAIL, display_name)
from data import format_size
from plots import algorithm_grid, log_cpu_axis, plt, save_figure, title_color

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FILE_SIZES = [1e3, 1e4, 1e5, 1e6, 1e7]

# =====================================================================
# USTAWIENIA WYGLĄDU – ZMIENIAJ TYLKO TUTAJ
# =====================================================================
FONT_FAMILY = "Arial"       # np. "DejaVu Sans", "Arial", "Times New Roman"
FONT_PANEL_TITLE = 20            # nazwy algorytmów (AES-128 itd.)
FONT_AXIS_LABEL = 18             # podpisy osi CPU limit i Runtime [s]
FONT_AXIS_TICKS = 16             # liczby na obu osiach
FONT_INFO_BOX = 16             # ramka Optimal CPU/RAM, CPU saving, p95/μ
FONT_LEGEND = 18                # tekst legendy na dole

FIG_WIDTH = 20                  # szerokość całego rysunku [cale]
ROW_HEIGHT = 4.6                # wysokość jednego wiersza paneli [cale] (4 wiersze)
LEGEND_COLUMNS = 4              # 8 wpisów -> 2 wiersze (4 + 4)
LEGEND_BOTTOM = 0.01            # wysokość położenia legendy
LEGEND_SPACE = 0.09             # dolne miejsce zarezerwowane na legendę

X_LABEL = CPU_LABEL             # "CPU limit [cores]"
Y_LABEL = "Runtime [s]"


def measured_points(optimizer, file_bytes):
    """Zmierzone μ i p95 dla każdego CPU (średnia geometryczna po RAM)."""
    d = optimizer.data[optimizer.data["file_bytes"] == file_bytes]
    g = (d.assign(lm=np.log10(d["mean"]), lt=np.log10(d[TAIL]))
          .groupby("CPU")[["lm", "lt"]].mean())
    return g.index.to_numpy(float), 10 ** g["lm"].to_numpy(), 10 ** g["lt"].to_numpy()


def model_name(optimizers, stat):
    """Nazwa modelu użytego dla danej statystyki (np. 'kNN').
    Jeśli różne algorytmy używają różnych modeli – ogólne 'model'."""
    names = {o.curves[stat].model_name for o in optimizers.values()}
    return names.pop() if len(names) == 1 else "model"


def draw_panel(ax, optimizer, file_bytes):
    algorithm = optimizer.algorithm
    color = COLORS[algorithm]
    r = optimizer.optimum(file_bytes)

    cpu_low = optimizer.min_allowed_cpu(file_bytes)
    grid = np.geomspace(cpu_low, optimizer.cpu_levels[-1], 300)
    mu = optimizer.curves["mean"].predict(file_bytes, grid)
    tail = optimizer.curves[TAIL].predict(file_bytes, grid)

    # strefy
    ax.axvspan(cpu_low, r["cpu"], color="#fcbba1", alpha=0.35, linewidth=0)
    ax.axvspan(r["cpu"], grid[-1], color="#d9d9d9", alpha=0.45, linewidth=0)

    # pasmo μ … p95 (opis w podpisie rysunku) i obie krzywe
    ax.fill_between(grid, mu, np.maximum(tail, mu), color=color, alpha=0.30, linewidth=0)
    ax.plot(grid, mu, color=color, linewidth=2.2)
    ax.plot(grid, tail, color=color, linewidth=1.3, linestyle="--")

    # pomiary
    c, m, t = measured_points(optimizer, file_bytes)
    keep = c >= cpu_low
    ax.scatter(c[keep], m[keep], marker="o", s=18, color="black", zorder=4)
    ax.scatter(c[keep], t[keep], marker="^", s=22, facecolors="white", edgecolors="black",
               linewidths=0.8, zorder=4)

    # punkt nasycenia (optimum)
    mu_opt = float(optimizer.curves["mean"].predict(file_bytes, r["cpu"]))
    ax.axvline(r["cpu"], color="black", linestyle="--", linewidth=1.3)
    ax.scatter([r["cpu"]], [mu_opt], marker="*", s=300, color=color,
               edgecolors="black", linewidths=0.9, zorder=5)

    # Ramka: wartości optymalne; w nawiasie kryterium, które zdecydowało.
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


def legend_handles(optimizers):
    """Kolejność dobrana do wypełniania kolumnami (ncol=4):
    kol. 1 – predykcje, kol. 2 – pomiary, kol. 3 – strefy, kol. 4 – nasycenie i pasmo.
    Pasmo μ…p95 opisane wprost jako NIE przedział ufności (recenzja R3/22)."""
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


def plot_operating_zones(optimizers, file_bytes, path):
    # Lokalny kontekst: zmiana FONT_FAMILY nie wpływa na inne skrypty/wykresy.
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


if __name__ == "__main__":
    path = RESULTS_DIR / "modele_koncowe.joblib"
    if not path.exists():
        raise SystemExit("[BŁĄD] Najpierw uruchom: python run_all.py")
    optimizers = joblib.load(path)
    DIR_FINAL.mkdir(parents=True, exist_ok=True)
    for size in FILE_SIZES:
        plot_operating_zones(optimizers, size,
                             DIR_FINAL / f"operating_zones_{format_size(size)}.pdf")