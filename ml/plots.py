"""
plots.py – WSZYSTKIE WYKRESY PROJEKTU (jeden styl publikacyjny)
==============================================================
Wspólne zasady, żeby wykresy były spójne w całej pracy:
  * kolory rodzin: AES – niebieskie, ECC – zielone, RSA – czerwone
    (jaśniejszy odcień = mniejszy klucz / mniejszy plik),
  * kolory modeli: MODEL_COLORS z config.py, ta sama kolejność wszędzie,
  * model WYBRANY na walidacji jest zawsze wyróżniony (ramka / "selected"),
  * każdy wykres oceny modelu mówi, na jakim zbiorze i ilu punktach był liczony,
  * oś CPU zawsze logarytmiczna, w rdzeniach (--cpus): 0.01, 0.1, 1 ...,
  * 10 algorytmów: siatka 3×3 + hybryda w 4. wierszu na środku (algorithm_grid),
  * nazwy algorytmów na wykresach przez display_name() z config.py,
  * zapis do PDF (grafika wektorowa).

Pliki:
  1_podzial_danych      split_map.pdf
  2_porownanie_modeli   confusion_matrices_osobno/*.pdf, predicted_vs_measured_test.pdf,
                        predicted_vs_measured_knn.pdf
  3_optymalne_zasoby    optimum_<algorytm>_mean.pdf, optimum_<algorytm>_p95.pdf,
                        wybor_modelu/ranking_*.pdf
  4_wykresy_koncowe     optimal_resources_map.pdf, mean/p95_latency_all_algorithms.pdf (oś Y: runtime),
                        saturation_mean_vs_p95.pdf, cpu_savings_and_cost(.pdf, _osobno/)
"""

import math
import re

import matplotlib
matplotlib.use("Agg")   # zapis do plików bez okien (unika błędu Tkinter na Windows)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import ListedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from config import (ALGORITHMS, COLORS, CPU_DECIMALS, CPU_LABEL, FAMILY_CMAPS, MODEL_COLORS,
                    SPLIT_COLORS, STATISTICS, STAT_SYMBOLS, TAIL, display_name)
from data import format_size

# =====================================================================
# USTAWIENIA – TYLKO WYKRESY 3_optymalne_zasoby/optimum_<algorytm>_<stat>.pdf
# Dwa osobne pliki na algorytm (mean i p95), bez tytułów, legenda w kolumnie
# po prawej. Inne wykresy nie korzystają z tych ustawień.
# =====================================================================
OPTIMUM_FONT_AXIS_LABEL = 20      # Opisy osi
OPTIMUM_FONT_AXIS_TICKS = 16      # Liczby na osiach
OPTIMUM_FONT_LEGEND = 17          # Wpisy legendy
OPTIMUM_FONT_LEGEND_TITLE = 18    # Tytuł legendy ("File size")

OPTIMUM_FIG_SIZE = (11, 7)        # cale; legenda zajmuje prawą część
# Stałe położenie osi [left, bottom, width, height] (ułamki figury) – dzięki temu
# obszar wykresu ma identyczny rozmiar z legendą (p95) i bez niej (mean).
# Zapis z bbox_inches="tight" obcina tylko puste marginesy.
OPTIMUM_AXES_RECT = [0.12, 0.13, 0.56, 0.82]
# Legenda tylko na wykresach tej statystyki (TAIL = p95).
OPTIMUM_LEGEND_ON = "p95"
OPTIMUM_X_LABEL = CPU_LABEL

# Ostrzejsze kolory: szerszy i ciemniejszy zakres mapy rodziny
# (dawniej 0.35–0.95 – najjaśniejsze krzywe prawie znikały).
OPTIMUM_COLOR_RANGE = (0.40, 1.00)
# Każdy rozmiar pliku ma też własny znacznik – rozróżnialne nawet w szarości.
OPTIMUM_SIZE_MARKERS = ["o", "s", "^", "D", "P"]
OPTIMUM_LINE_WIDTH = 2.4
OPTIMUM_MARKER_SIZE = 55

# =====================================================================
# OSOBNY WYKRES JEDNEGO MODELU – 2_porownanie_modeli/predicted_vs_measured_knn.pdf
# Nazwa modelu porównywana bez wielkości liter i znaków specjalnych,
# więc pasuje "KNN", "kNN", "k-NN", "KNN regressor" itp.
# =====================================================================
SINGLE_MODEL_KEY = "knn"
SINGLE_MODEL_TAG = "knn"          # końcówka nazwy pliku

# =====================================================================
# USTAWIENIA – TYLKO WYKRES 4_wykresy_koncowe/optimal_resources_map.pdf
# =====================================================================
RESOURCE_MAP_FONT_RAM = 14           # górna linia komórki: RAM (kryterium)
RESOURCE_MAP_FONT_CPU = 11           # dolna linia komórki: CPU
RESOURCE_MAP_FONT_STAR = 17          # gwiazdka * (zawsze pogrubiona)
RESOURCE_MAP_FONT_TICKS = 12         # nazwy algorytmów, rozmiary plików, liczby na pasku koloru
RESOURCE_MAP_FONT_AXIS_LABEL = 13    # "File size" i opis paska koloru
RESOURCE_MAP_CMAP = "YlGnBu"
# Pasek koloru jest liniowy i zaczyna się od 0. Podpisy są co ten krok, a górny koniec
# to największe optymalne CPU zaokrąglone w górę do tego kroku (np. 2.62 -> 3.0).
RESOURCE_MAP_TICK_STEP = 0.5

FILE_LABEL_SIZES = [1e3, 1e4, 1e5, 1e6, 1e7]

# ---------------------------------------------------------------------
# Wspólny styl
# ---------------------------------------------------------------------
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
    "pdf.fonttype": 42,          # czcionki osadzone jako TrueType (wymóg wielu wydawców)
})

CPU_FORMATTER = mticker.FuncFormatter(lambda v, _: f"{v:g}")


def save_figure(fig, path):
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Zapisano wykres pdf: {path.parent.name}/{path.name}")


def title_color(algorithm):
    """Kolor tytułu: kolor algorytmu przyciemniony, żeby jasne odcienie były czytelne."""
    r, g, b = to_rgb(COLORS[algorithm])
    return (r * 0.7, g * 0.7, b * 0.7)


def family(algorithm):
    """AES / ECC / RSA / HYBRID – część nazwy przed pierwszym '-'."""
    return algorithm.split("-")[0]


def family_breaks(algorithms):
    """Pozycje linii oddzielających rodziny (np. 2.5, 5.5, 8.5)."""
    return [i - 0.5 for i in range(1, len(algorithms))
            if family(algorithms[i]) != family(algorithms[i - 1])]


def algorithm_handles(algorithms=ALGORITHMS):
    return [Patch(facecolor=COLORS[a], label=display_name(a)) for a in algorithms]


def file_size_colors(algorithm, n):
    cmap = plt.get_cmap(FAMILY_CMAPS[family(algorithm)])
    return [cmap(v) for v in np.linspace(0.35, 0.95, n)]


def algorithm_grid(fig, algorithms=ALGORITHMS, ncols=3, **gridspec_kw):
    """
    Panele algorytmów w siatce po `ncols` w wierszu; niepełny ostatni wiersz
    jest WYŚRODKOWANY (10 algorytmów: 3×3 + hybryda w 4. wierszu na środku).
    Siatka ma 2·ncols pół-kolumn, każdy panel zajmuje dwie.
    Zwraca: (słownik algorytm -> oś,
             algorytmy, pod którymi nie ma panelu -> opis osi X,
             pierwsze panele w wierszach -> opis osi Y).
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


def size_handles(sizes, kind="line"):
    """Legenda rozmiarów plików w odcieniach szarości (jaśniej = mniejszy)."""
    grey = plt.get_cmap("Greys")
    shades = np.linspace(0.35, 0.95, len(sizes))
    if kind == "line":
        return [Line2D([0], [0], color=grey(v), linewidth=2.5, label=s)
                for v, s in zip(shades, sizes)]
    return [Patch(facecolor=grey(v), edgecolor="black", linewidth=0.3, label=s)
            for v, s in zip(shades, sizes)]


def log_cpu_axis(ax):
    """Oś CPU [rdzenie] w skali log: 0.01, 0.02, 0.05, 0.1 ... 1, 2."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(CPU_FORMATTER)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def _algorithm_of_label(text):
    """Nazwa wyświetlana -> klucz algorytmu (np. 'RSA-2048 (hybrid)' -> 'HYBRID-RSA-2048')."""
    return {display_name(a): a for a in COLORS}.get(text)


def color_algorithm_ticks(labels, bold=True):
    for label in labels:
        algorithm = _algorithm_of_label(label.get_text())
        if algorithm:
            label.set_color(title_color(algorithm))
            if bold:
                label.set_fontweight("bold")


# =====================================================================
# 1. PODZIAŁ DANYCH
# =====================================================================

def plot_split_map(agg, path):
    """Mapa podziału: dla każdego algorytmu siatka plik × CPU,
    kolor = zbiór (train / val / test), × = brak pomiaru."""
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


# =====================================================================
# 2. PORÓWNANIE MODELI (zbiór TESTOWY)
# =====================================================================

def _fmt(v):
    return "–" if v != v else f"{v:.3f}"


def plot_confusion_separate(cms, metrics, folder, stat, selected):
    """
    Macierz pomyłek detekcji nasycenia – każdy model osobny plik.
    W komórce: LICZBA punktów (duża) i udział w wierszu (mała).
    Pod tytułem trzy metryki liczone z całej macierzy: accuracy,
    balanced accuracy i F1 – te same nazwy co w tabelach.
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


def plot_predicted_vs_measured(predictions, metrics, path, stat, selected, ncols=3):
    """Przewidywanie vs pomiar na zbiorze testowym – każdy model osobny panel.
    Układ: wiersze po `ncols` paneli (dla 7 modeli: 3 + 3 + 1), legenda zajmuje
    wolne komórki ostatniego wiersza. Model wybrany na walidacji ma czarną ramkę.

    Powiększone napisy wyłącznie dla średniej (stat == "mean").
    Wykres p95 zachowuje oryginalny wygląd i rozmiary czcionek.

    Dodatkowo w tym samym folderze powstaje osobny wykres samego modelu KNN
    (predicted_vs_measured_knn.pdf) – patrz _plot_predicted_vs_measured_single.
    """
    enlarge = stat == "mean"
    if enlarge:
        font_title = 16       # nazwy modeli
        font_metrics = 14     # R², MAE, <=2x
        font_axis = 17        # opisy osi X i Y
        font_ticks = 14       # liczby na osiach
        font_legend = 20      # większe nazwy algorytmów w legendzie
        font_legend_title = 22
        panel_width, panel_height = 6.8, 6.5
    else:
        font_title = 10.5
        font_metrics = 10.5
        font_axis = None     # oryginalne ustawienia globalne
        font_ticks = None
        font_legend = 10.5
        font_legend_title = 11
        panel_width, panel_height = 4.6, 4.7

    models = list(predictions)
    n_models = len(models)
    nrows = int(np.ceil((n_models + 1) / ncols))        # +1 miejsce na legendę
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
            # Osobne wiersze zapobiegają nakładaniu się większych napisów.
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

    # Legenda w wolnych komórkach ostatniego wiersza (dla 7 modeli: kolumny 2–3)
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

    # Dodatkowy wykres: sam model KNN, ten sam folder, ta sama skala osi.
    _plot_predicted_vs_measured_single(predictions, metrics, path, stat, selected,
                                       low, high)


def _normalize_model_name(name):
    """'k-NN regressor' -> 'knnregressor' (do porównywania nazw modeli)."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _single_model_path(path):
    """
    predicted_vs_measured_test.pdf     -> predicted_vs_measured_knn.pdf
    predicted_vs_measured_test_p95.pdf -> predicted_vs_measured_knn_p95.pdf
    inna nazwa                         -> <nazwa>_knn.pdf
    Dzięki temu wykresy dla średniej i p95 nie nadpisują się nawzajem.
    """
    stem = path.stem
    if "test" in stem:
        stem = stem.replace("test", SINGLE_MODEL_TAG, 1)
    else:
        stem = f"{stem}_{SINGLE_MODEL_TAG}"
    return path.with_name(f"{stem}.pdf")


def _plot_predicted_vs_measured_single(predictions, metrics, path, stat, selected,
                                       low, high):
    """Przewidywanie vs pomiar dla jednego modelu (KNN) – osobny, kwadratowy wykres
    z legendą po prawej. Skala osi taka sama jak na wykresie zbiorczym."""
    model = next((name for name in predictions
                  if _normalize_model_name(name).startswith(SINGLE_MODEL_KEY)), None)
    if model is None:
        print(f"[UWAGA] Brak modelu '{SINGLE_MODEL_KEY}' wśród: {list(predictions)} – "
              f"pominięto {_single_model_path(path).name}")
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


# =====================================================================
# 3. WYBÓR MODELU – ranking na walidacji
# =====================================================================

def plot_selection_ranks(ranks, val_summary, best_model, stat, path, n_val):
    """
    Mapa rang: wiersz = model (od najlepszego), kolumna = metryka WALIDACYJNA.
    Kolor = ranga (zielony = 1), w komórce wartość metryki i ranga.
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


# =====================================================================
# 3. OPTYMALNE ZASOBY – krzywe dla jednego algorytmu
# =====================================================================

def _draw_curves(ax, optimizer, results, stat, colors=None, markers=None,
                 linewidth=1.9, marker_size=16):
    """Krzywe statystyki vs CPU dla wszystkich rozmiarów pliku + punkt nasycenia.
    markers=None -> wszystkie pomiary jako kółka (zachowanie dla wykresów zbiorczych)."""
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


def plot_algorithm_optimum(optimizer, results, path):
    """Krzywe statystyki vs CPU dla jednego algorytmu – DWA osobne pliki:
    <nazwa>_mean.pdf oraz <nazwa>_<TAIL>.pdf (np. optimum_AES-256_p95.pdf).

    Bez tytułów i bez dolnych podwykresów G; legenda (tylko na wykresie p95)
    w jednej kolumnie po prawej stronie, w linii z wykresem. Osie mają stałe
    położenie, więc oba wykresy mają taki sam rozmiar obszaru danych. Każdy rozmiar pliku ma własny
    kolor (ostrzejszy zakres mapy rodziny) i własny znacznik pomiarów.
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

        # Legenda tylko na wykresie p95: kolumna po prawej, w linii z osiami.
        if stat == OPTIMUM_LEGEND_ON:
            ax.legend(handles=handles, title="File size", loc="upper left",
                      bbox_to_anchor=(1.02, 1.0), ncol=1, frameon=False,
                      fontsize=OPTIMUM_FONT_LEGEND,
                      title_fontsize=OPTIMUM_FONT_LEGEND_TITLE,
                      labelspacing=0.8, handlelength=2.4)

        save_figure(fig, path.with_name(f"{path.stem}_{stat}.pdf"))


# =====================================================================
# 4. WYKRESY KOŃCOWE
# =====================================================================

def plot_all_optimum_curves(optimizers, results, stat, path):
    """Panel na algorytm (3×3 + hybryda w 4. wierszu): krzywe wybranej statystyki
    z punktem nasycenia."""
    algorithms = [a for a in ALGORITHMS if a in optimizers]
    fig = plt.figure(figsize=(15, 4.15 * math.ceil(len(algorithms) / 3)))
    axes, bottom, left = algorithm_grid(fig, algorithms)
    sizes = [format_size(s) for s in FILE_LABEL_SIZES]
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


def _pivot(table, column, algorithms, sizes):
    return table.pivot(index="algorithm", columns="file_size", values=column).reindex(
        index=algorithms, columns=sizes)


def _contrast_text_color(background):
    """"black" albo "white" – ten, który ma większy kontrast (WCAG) z kolorem tła.
    Lepszy z tych dwóch zawsze osiąga co najmniej 4.5:1."""
    rgb = np.array(to_rgb(background[:3]))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = float(linear @ [0.2126, 0.7152, 0.0722])
    contrast_white = 1.05 / (luminance + 0.05)
    contrast_black = (luminance + 0.05) / 0.05
    return "white" if contrast_white > contrast_black else "black"


def plot_resource_map(table, path):
    """Mapa zasobów: wiersz = algorytm, kolumna = rozmiar pliku.
    Kolor = optymalne CPU [rdzenie]. W komórce:
      górna linia (duża) – RAM z kryterium w nawiasie, np. '512 MB (μ)',
      dolna linia (mała) – CPU (pokazane też kolorem).
    Oznaczenia CPU (recenzja R3/10, R3/23):
      0.20   – zalecane CPU to zmierzony poziom CPU,
      ≈0.26  – wartość interpolowana między zmierzonymi poziomami,
      2.00*  – najniższe zmierzone CPU dla pliku (oszacowanie brzegowe);
               gwiazdka celowo większa i pogrubiona.
    Pasek koloru jest liniowy: od 0 do okrągłej wartości, z równymi odstępami
    (RESOURCE_MAP_TICK_STEP). Bez notki pod wykresem – objaśnienia
    (μ, p95, ≈, *) należy umieścić w podpisie rysunku."""
    algorithms = [a for a in ALGORITHMS if a in table["algorithm"].unique()]
    sizes = [format_size(s) for s in FILE_LABEL_SIZES]
    cpu = _pivot(table, "cpu", algorithms, sizes)
    ram = _pivot(table, "ram", algorithms, sizes)
    lower = _pivot(table, "lower_bound", algorithms, sizes)
    measured = _pivot(table, "measured_cpu", algorithms, sizes)
    by = _pivot(table, "decided_by", algorithms, sizes)

    fig, ax = plt.subplots(figsize=(10.5, 0.85 * len(algorithms) + 0.85))
    values = cpu.values.astype(float)
    # skala liniowa od 0 do maksimum zaokrąglonego w górę do pełnego kroku
    n_steps = math.ceil(round(np.nanmax(values) / RESOURCE_MAP_TICK_STEP, 6))
    norm = Normalize(vmin=0, vmax=n_steps * RESOURCE_MAP_TICK_STEP)
    im = ax.imshow(values, cmap=RESOURCE_MAP_CMAP, norm=norm, aspect="auto")

    for i in range(len(algorithms)):
        for j in range(len(sizes)):
            value = values[i, j]
            color = _contrast_text_color(im.cmap(norm(value)))
            ax.text(j, i - 0.14, f"{ram.values[i, j]:g} MB ({STAT_SYMBOLS[by.values[i, j]]})",
                    ha="center", va="center", fontsize=RESOURCE_MAP_FONT_RAM, color=color)
            # ≈ = interpolowane między zmierzonymi poziomami CPU
            approx = "" if measured.values[i, j] else "≈"
            cpu_text = ax.text(j, i + 0.24, f"{approx}{value:.{CPU_DECIMALS}f}", ha="center",
                               va="center", fontsize=RESOURCE_MAP_FONT_CPU, color=color)
            # * = najniższe zmierzone CPU dla tego pliku (prawdziwe optimum może być niżej);
            # osobny napis doczepiony do liczby, dzięki temu może być większy i pogrubiony
            if lower.values[i, j]:
                ax.annotate("*", xy=(1, 1), xycoords=cpu_text, xytext=(1, 3),
                            textcoords="offset points", ha="left", va="top",
                            fontsize=RESOURCE_MAP_FONT_STAR, fontweight="bold", color=color)

    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels(sizes, fontsize=RESOURCE_MAP_FONT_TICKS)
    ax.set_yticks(range(len(algorithms)))
    ax.set_yticklabels([display_name(a) for a in algorithms], fontsize=RESOURCE_MAP_FONT_TICKS)
    # Tylko kolor rodziny, bez pogrubienia (na wykresach oszczędności – pogrubione).
    color_algorithm_ticks(ax.get_yticklabels(), bold=False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y in family_breaks(algorithms):
        ax.axhline(y, color="white", linewidth=4)
    ax.set_xlabel("File size", fontsize=RESOURCE_MAP_FONT_AXIS_LABEL, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_ticks([k * RESOURCE_MAP_TICK_STEP for k in range(n_steps + 1)])
    cbar.minorticks_off()
    cbar.ax.tick_params(labelsize=RESOURCE_MAP_FONT_TICKS)
    cbar.set_label(f"Optimal {CPU_LABEL}", fontsize=RESOURCE_MAP_FONT_AXIS_LABEL)
    fig.tight_layout()
    save_figure(fig, path)


def plot_knee_comparison(table, path):
    """Punkt nasycenia średniej vs p95. Punkt nad przekątną =
    stabilność (ogon rozkładu) wymaga więcej CPU niż sama wydajność."""
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    markers = dict(zip([format_size(s) for s in FILE_LABEL_SIZES], ["o", "s", "^", "D", "P"]))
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


# Oszczędność CPU i koszt czasowy przy optimum.
# Koszt = pozostały możliwy zysk G(c*) – DOKŁADNIE ta wielkość, która jest
# kryterium nasycenia, więc każdy słupek leży poniżej swojego progu.
SAVINGS_PANELS = [
    ("cpu_saving_pct", "CPU saving vs. maximum allocation [%]", None, "cpu_savings"),
    ("mean_gain_pct", "Remaining possible reduction of μ\nat optimal CPU [%]", "mean",
     "mean_latency_cost"),
    (f"{TAIL}_gain_pct", "Remaining possible reduction of p95\nat optimal CPU [%]", TAIL,
     "p95_latency_cost"),
]


def _savings_bars(ax, table, column, stat, algorithms, sizes):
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


def _savings_legend(stat_present):
    sizes = [format_size(s) for s in FILE_LABEL_SIZES]
    handles = size_handles(sizes, kind="patch")
    if stat_present:
        handles.append(Line2D([0], [0], marker="_", color="black", linestyle="none",
                              markersize=12, markeredgewidth=1.6,
                              label="Saturation threshold"))
    return handles


def plot_savings(table, path):
    algorithms = [a for a in ALGORITHMS if a in table["algorithm"].unique()]
    sizes = [format_size(s) for s in FILE_LABEL_SIZES]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    for ax, (column, label, stat, _) in zip(axes, SAVINGS_PANELS):
        _savings_bars(ax, table, column, stat, algorithms, sizes)
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.legend(handles=_savings_legend(True), title="File size (lighter = smaller, in family "
               "colour)", ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.12),
               frameon=False)
    save_figure(fig, path)


def plot_savings_separate(table, folder):
    folder.mkdir(parents=True, exist_ok=True)
    algorithms = [a for a in ALGORITHMS if a in table["algorithm"].unique()]
    sizes = [format_size(s) for s in FILE_LABEL_SIZES]
    for column, label, stat, name in SAVINGS_PANELS:
        fig, ax = plt.subplots(figsize=(11, 5.2))
        _savings_bars(ax, table, column, stat, algorithms, sizes)
        ax.set_ylabel(label)
        ax.legend(handles=_savings_legend(bool(stat)),
                  title="File size (lighter = smaller, in family colour)",
                  ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        fig.tight_layout()
        save_figure(fig, folder / f"{name}.pdf")