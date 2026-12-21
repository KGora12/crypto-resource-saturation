"""CPU-saving table.

Uses the models saved by run_all.py (run run_all.py first).

Usage:  python cpu_saving_table.py
Output: results/4_final_figures/cpu_saving.csv
        results/4_final_figures/cpu_saving.tex   (tab:cpu_saving of the article)

Saving = 1 - CPU_optimal / CPU_maximum (Eq. eq:cpu_save); the ratio does not
depend on the CPU unit.
"""

from __future__ import annotations

import joblib
import pandas as pd

from config import ALGORITHMS, DIR_FINAL, FILE_SIZES, FINAL_MODELS_FILE, display_name
from data import format_size

# ===========================================================================
# Table settings
# ===========================================================================
CAPTION = ("CPU savings (Eq. \\ref{eq:cpu_save}) at the optimal CPU limit for each "
           "algorithm and file size.")
LABEL = "tab:cpu_saving"
DECIMALS = 1          # decimal places
BOLD_BEST = False     # True = bold the largest saving in every column


def cpu_saving_table(optimizers: dict) -> pd.DataFrame:
    """Rows = algorithms, columns = file sizes, values = CPU saving [%]."""
    rows = {
        display_name(alg): {format_size(s): optimizers[alg].optimum(s)["cpu_saving_pct"]
                            for s in FILE_SIZES}
        for alg in ALGORITHMS if alg in optimizers
    }
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "Algorithm"
    df["Mean"] = df.mean(axis=1)
    return df


def to_latex(df: pd.DataFrame) -> str:
    """LaTeX table in the MDPI style (tab:cpu_saving of the article)."""
    best = df.max()

    def cell(col, v):
        s = f"{v:.{DECIMALS}f}"
        return f"\\textbf{{{s}}}" if BOLD_BEST and v == best[col] else s

    header = " & ".join(["Algorithm", *df.columns]) + r" \\"
    body = "\n".join(
        f"{alg} & " + " & ".join(cell(col, v) for col, v in row.items()) + r" \\"
        for alg, row in df.iterrows()
    )
    return (
        "\\begin{table}[H] \n"
        f"\\caption{{{CAPTION}}}\n"
        f"\\label{{{LABEL}}}\n"
        "%\\isPreprints{\\centering}{} % Only used for preprints\n"
        f"\\begin{{tabular}}{{l{'c' * df.shape[1]}}}\n"
        "\\toprule\n"
        f"{header}\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def main() -> None:
    if not FINAL_MODELS_FILE.exists():
        raise SystemExit("[ERROR] Run first: python run_all.py")
    table = cpu_saving_table(joblib.load(FINAL_MODELS_FILE))

    DIR_FINAL.mkdir(parents=True, exist_ok=True)
    table.round(DECIMALS).to_csv(DIR_FINAL / "cpu_saving.csv")
    (DIR_FINAL / "cpu_saving.tex").write_text(to_latex(table), encoding="utf-8")

    print(table.round(DECIMALS).to_string())
    print(f"\nSaved: {DIR_FINAL / 'cpu_saving.csv'} and cpu_saving.tex")


if __name__ == "__main__":
    main()
