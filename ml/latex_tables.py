"""LaTeX tables in the format of the article (MDPI template).

Shared helpers so that all tables look the same:
  * :func:`mdpi_table`            - generic table (algorithm x file size etc.),
  * :func:`write_selection_table` - model selection on the validation set,
  * :func:`write_test_table`      - test-set evaluation of the models.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import CPU_DECIMALS, METRIC_CITES, STATISTICS


def cpu_fmt(value: float) -> str:
    """CPU in cores, always with ``CPU_DECIMALS`` decimal places."""
    return f"{value:.{CPU_DECIMALS}f}"


def fmt_or_dash(v, fmt: str) -> str:
    """Formatted value, or '--' when missing."""
    return "--" if pd.isna(v) else fmt.format(v)


def bold(text: str) -> str:
    """Bold LaTeX text (a '--' placeholder stays as it is)."""
    return text if text == "--" else f"\\textbf{{{text}}}"


def save_lines(lines: list[str], path: Path) -> None:
    """Write table lines to ``path`` and report it."""
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved table: {path.parent.name}/{path.name}")


def mdpi_table(df: pd.DataFrame, path: Path, caption: str, label: str,
               colspec: str | None = None, small: bool = False, wide: bool = False) -> None:
    """Generic MDPI-style table.

    The cells of ``df`` are ready-made strings; the index name is the header of
    the first column. ``wide=True`` produces a full-width MDPI table
    (adjustwidth + \\fulllength, like wide figures) whose C columns wrap long
    headers.
    """
    cols = list(df.columns)
    lines = ["\\begin{table}[H] "]
    if wide:
        lines.append("\\begin{adjustwidth}{-\\extralength}{0cm}")
    if small:
        lines.append("\\small % Change table font size")
    lines += [f"\\caption{{{caption}}}",
              f"\\label{{{label}}}",
              "%\\isPreprints{\\centering}{} % Only used for preprints"]
    if wide:
        lines.append(f"\\begin{{tabularx}}{{\\fulllength}}{{{colspec or 'l' + 'C' * len(cols)}}}")
        end = "\\end{tabularx}\n\\end{adjustwidth}"
    elif colspec and "X" in colspec:
        lines.append(f"\\begin{{tabularx}}{{\\textwidth}}{{{colspec}}}")
        end = "\\end{tabularx}"
    else:
        lines.append(f"\\begin{{tabular}}{{{colspec or 'l' + 'c' * len(cols)}}}")
        end = "\\end{tabular}"
    lines += ["\\toprule",
              f"{df.index.name or ''} & " + " & ".join(cols) + " \\\\",
              "\\midrule"]
    for name, row in df.iterrows():
        lines.append(f"{name} & " + " & ".join(str(v) for v in row) + " \\\\")
    lines += ["\\bottomrule", end, "\\end{table}"]
    save_lines(lines, path)


def _metric_cells(row: pd.Series, with_score: bool) -> list[str]:
    """Cells R2, MAE, MdAPE, FAC2, BA, F1 (+ Score) formatted as in the article."""
    cells = [fmt_or_dash(row["R2"], "{:.3f}"), fmt_or_dash(row["MAE_log10"], "{:.3f}"),
             fmt_or_dash(row["MdAPE_pct"], "{:.1f}"), fmt_or_dash(row["FAC2"], "{:.3f}"),
             fmt_or_dash(row["balanced_accuracy"], "{:.3f}"), fmt_or_dash(row["F1"], "{:.3f}")]
    if with_score:
        cells.append(f"{row['score']:.2f}")
    return cells


def _model_rows(summary: pd.DataFrame, order: list[str], best_model: str,
                with_score: bool) -> list[str]:
    rows = []
    for model in order:
        cells = [model] + _metric_cells(summary.loc[model], with_score)
        if model == best_model:
            cells = [bold(c) for c in cells]
        rows.append(" & ".join(cells) + " \\\\")
    return rows


def write_selection_table(summary: pd.DataFrame, order: list[str], best_model: str,
                          stat: str, path: Path) -> None:
    """Model-selection table (validation-set metrics)."""
    c = METRIC_CITES
    save_lines([
        "\\begin{table}[H]",
        f"\\caption{{Model selection for {STATISTICS[stat].lower()} prediction based on "
        "validation-set metrics.}",
        f"\\label{{tab:model_selection_{stat}}}",
        "",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\renewcommand{\\arraystretch}{1.1}",
        "",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        f"Model & $R^2$ \\cite{{{c['R2']}}} & MAE \\cite{{{c['MAE']}}} &",
        f"MdAPE \\cite{{{c['MdAPE']}}} &",
        f"FAC2 \\cite{{{c['FAC2']}}} &",
        f"BA \\cite{{{c['BA']}}} &",
        f"F1 \\cite{{{c['F1']}}} & Score \\\\",
        "\\midrule",
        *_model_rows(summary, order, best_model, with_score=True),
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\end{table}",
    ], path)


def write_test_table(summary: pd.DataFrame, order: list[str], best_model: str,
                     stat: str, path: Path) -> None:
    """Test-set evaluation table."""
    save_lines([
        "\\begin{table}[H] ",
        "\\small % Change table font size",
        f"\\caption{{Test-set evaluation of the models for {STATISTICS[stat].lower()} "
        "prediction.}",
        f"\\label{{tab:model_test_{stat}}}",
        "",
        "%\\isPreprints{\\centering}{} % Only used for preprints",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Model & $R^2$ & MAE & MdAPE & FAC2 & BA & F1 \\\\",
        "\\midrule",
        *_model_rows(summary, order, best_model, with_score=False),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ], path)
