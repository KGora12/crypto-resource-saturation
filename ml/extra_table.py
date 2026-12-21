"""
extra_table.py – TABELA OSZCZĘDNOŚCI CPU
========================================
Korzysta z modeli zapisanych przez run_all.py (najpierw uruchom run_all.py).

Uruchom: python extra_table.py
Wynik:   wyniki/4_wykresy_koncowe/cpu_saving.csv
         wyniki/4_wykresy_koncowe/cpu_saving.tex   (format tab:cpu_saving z artykułu)

Oszczędność = 1 - CPU_optymalne / CPU_maksymalne (Eq. eq:cpu_save); stosunek
nie zależy od jednostki CPU (rdzenie czy dawne MHz – wynik ten sam).
"""

import joblib
import pandas as pd

from config import ALGORITHMS, DIR_FINAL, RESULTS_DIR, display_name
from data import format_size

FILE_SIZES = [1e3, 1e4, 1e5, 1e6, 1e7]


def cpu_saving_table(optimizers):
    """Wiersze = algorytmy, kolumny = rozmiary plików, wartości = CPU saving [%]."""
    rows = {
        display_name(alg): {format_size(s): optimizers[alg].optimum(s)["cpu_saving_pct"]
                            for s in FILE_SIZES}
        for alg in ALGORITHMS if alg in optimizers
    }
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "Algorithm"
    df["Mean"] = df.mean(axis=1)
    return df


# =====================================================================
# USTAWIENIA TABELI – ZMIENIAJ TYLKO TUTAJ
# =====================================================================
CAPTION = ("CPU savings (Eq. \\ref{eq:cpu_save}) at the optimal CPU limit for each "
           "algorithm and file size.")
LABEL = "tab:cpu_saving"
DECIMALS = 1          # liczba miejsc po przecinku
BOLD_BEST = False     # True = pogrubienie największej oszczędności w każdej kolumnie


def to_latex(df):
    """Tabela LaTeX w stylu MDPI – format tab:cpu_saving z artykułu."""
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


if __name__ == "__main__":
    path = RESULTS_DIR / "modele_koncowe.joblib"
    if not path.exists():
        raise SystemExit("[BŁĄD] Najpierw uruchom: python run_all.py")
    table = cpu_saving_table(joblib.load(path))

    DIR_FINAL.mkdir(parents=True, exist_ok=True)
    table.round(DECIMALS).to_csv(DIR_FINAL / "cpu_saving.csv")
    (DIR_FINAL / "cpu_saving.tex").write_text(to_latex(table), encoding="utf-8")

    print(table.round(DECIMALS).to_string())
    print(f"\nZapisano: {DIR_FINAL / 'cpu_saving.csv'} oraz cpu_saving.tex")
