"""Experimental validation of the recommendations with new measurements.

The recommended optima were measured again at their CPU limits and at the
neighbouring allocation level; the measured mean and p95 are compared with
the model predictions and the saturation thresholds.

Usage (after run_all.py):  python validation_table.py --table

Input: validation_1MB.csv - raw runs, one row per run, with the columns of
data.csv but with CPU in CORES (the --cpus value, e.g. 0.26), not in nominal
MHz. For every algorithm and every size in config.VALIDATION_SIZES up to three
configurations are used, all at the RECOMMENDED RAM
(see results/3_optimal_resources/optimal_resources.csv):
    * "optimum"   - the recommended CPU c*,
    * "below"     - the nearest LOWER CPU level of the measurement grid: there
                    the resource should NOT be saturated yet, which shows that
                    c* is the smallest sufficient limit; absent when c* is the
                    lowest measured level,
    * "reference" - the maximum CPU (3 cores): reference for the remaining gain G.
A missing "below" / "reference" measurement is taken from data.csv (and
reported as such). Mean and p95 are computed as in data.py. Predictions and
thresholds come from the CURRENT results of run_all.py; measurements of other
configurations are skipped with a warning. Missing measurement = "--".

Output (results/5_supplementary_analyses/):
  tab_validation.tex       main text: Algorithm | CPU | RAM | μ: Pred. Meas. Δ |
                           p95: Pred. Meas. Δ | Sat. | Min.
      CPU [cores]  recommended limit (≈ = off the measurement grid)
      Δ [%]        (measured - predicted) / predicted
      Sat.  ✓      at c* the remaining gain to 3 cores G < τ for μ and p95 (Eq. eq:gain)
      Min.  ✓      at the lower level G ≥ τ for at least one statistic, i.e. less
                   CPU is no longer sufficient (c* is minimal at the grid resolution)
  tab_validation_gain.tex  appendix: τ, G at c*, G at the lower level, reference
  validation.csv           all numbers
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from config import (ALGORITHMS, DIR_OPTIMUM, DIR_SPLIT, DIR_SUPPLEMENTARY, RAW_COLUMNS,
                    TIME_COLUMN, VALIDATION_FILE, VALIDATION_SIZES, display_name)
from data import format_size, read_runs
from latex_tables import cpu_fmt, save_lines

KEY = ["algorithm", "file", "cpu", "ram"]


def _ms(seconds) -> str:
    """[ms] without scientific notation (as in tab_runtime_at_optimum)."""
    if pd.isna(seconds):
        return "--"
    v = seconds * 1000
    return f"{v:.0f}" if v >= 100 else f"{v:#.3g}"     # 3.10, not 3.1


def _current_recommendations() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Current recommendations of run_all.py for the sizes in VALIDATION_SIZES."""
    opt_path = DIR_OPTIMUM / "optimal_resources.csv"
    data_path = DIR_SPLIT / "dataset_with_split.csv"
    if not opt_path.exists() or not data_path.exists():
        raise SystemExit("[ERROR] Run first: python run_all.py")
    opt = pd.read_csv(opt_path)
    data = pd.read_csv(data_path)
    file_of = {format_size(b): f for f, b in
               data.groupby("file")["file_bytes"].first().items()}
    sizes = [format_size(s) for s in VALIDATION_SIZES]
    rec = opt[opt["file_size"].isin(sizes)].copy()
    rec["file"] = rec["file_size"].map(file_of)
    rec["order"] = rec["algorithm"].map(ALGORITHMS.index)
    rec = rec.sort_values(["file_bytes", "order"]).reset_index(drop=True)
    return rec, data


def _below_level(data: pd.DataFrame, algorithm: str, file: str, cpu: float):
    """Nearest lower CPU level of the measurement grid of this (algorithm, file) pair."""
    levels = np.sort(data.loc[(data["algorithm"] == algorithm) & (data["file"] == file),
                              "cpu"].unique())
    lower = levels[levels < cpu - 1e-9]
    return float(lower[-1]) if len(lower) else None


def _original(data: pd.DataFrame, algorithm: str, file: str, cpu: float, ram: float):
    """Mean and p95 of the original experiment (data.csv) for a configuration."""
    hit = data[(data["algorithm"] == algorithm) & (data["file"] == file) &
               np.isclose(data["cpu"], cpu) & (data["ram"] == ram)]
    if len(hit):
        return float(hit["mean"].iloc[0]), float(hit["p95"].iloc[0])
    return np.nan, np.nan


def _load_measurements() -> pd.DataFrame:
    """Measured mean, p95 and n per (algorithm, file, CPU, RAM) from the raw runs."""
    if not VALIDATION_FILE.exists():
        raise SystemExit(f"[ERROR] File not found: {VALIDATION_FILE}")
    missing = set(RAW_COLUMNS) - set(pd.read_csv(VALIDATION_FILE, nrows=0).columns.str.strip())
    if missing:
        raise SystemExit(f"[ERROR] {VALIDATION_FILE.name}: missing columns {sorted(missing)} "
                         "(expected the columns of data.csv)")
    raw = read_runs(VALIDATION_FILE, cpu_per_core=1).dropna(subset=[TIME_COLUMN])
    m = (raw.groupby(KEY)[TIME_COLUMN]
            .agg(measured_mean_s="mean", measured_p95_s=lambda s: s.quantile(0.95),
                 n_runs="count")
            .reset_index())
    m["ram"] = m["ram"].astype(float)
    print(f"[OK] {VALIDATION_FILE.name}: {len(raw)} runs -> {len(m)} configurations")
    return m


def _measured(m: pd.DataFrame, data: pd.DataFrame, algorithm: str, file: str, cpu, ram,
              fallback: bool):
    """(mean, p95, n, source): new session; if missing and fallback=True - data.csv."""
    if cpu is None:
        return np.nan, np.nan, np.nan, "n/a"
    hit = m[(m["algorithm"] == algorithm) & (m["file"] == file) &
            np.isclose(m["cpu"], cpu, atol=1e-6) & (m["ram"] == ram)]
    if len(hit):
        h = hit.iloc[0]
        return h["measured_mean_s"], h["measured_p95_s"], h["n_runs"], "same session"
    if fallback:
        mean, p95 = _original(data, algorithm, file, cpu, ram)
        return mean, p95, np.nan, ("original data" if pd.notna(mean) else "missing")
    return np.nan, np.nan, np.nan, "missing"


def _gain(values_from_c) -> float:
    """Eq. (gain): G(c) = 1 - min_{c' >= c} S(c') / S(c); values_from_c = [S(c), S(c' > c) ...]."""
    if any(pd.isna(v) for v in values_from_c):
        return np.nan
    return 1 - min(values_from_c) / values_from_c[0]


def make_table() -> None:
    """Compare the new measurements with the predictions and write the tables."""
    rec, data = _current_recommendations()
    m = _load_measurements()
    cpu_max = float(data["cpu"].max())
    known = set(zip(m["algorithm"], m["file"], m["cpu"].round(6), m["ram"]))
    rows = []
    for _, r in rec.iterrows():
        alg, file, c, ram = r["algorithm"], r["file"], float(r["cpu"]), float(r["ram"])
        below = _below_level(data, alg, file, c)
        expected = {(alg, file, round(x, 6), ram) for x in (c, below, cpu_max) if x is not None}
        stray = {k for k in known if k[:2] == (alg, file)} - expected
        if stray:
            print(f"[WARNING] {alg} {file}: measurements for {sorted((k[2], k[3]) for k in stray)} "
                  f"do not match the current recommendation ({cpu_fmt(c)} cores, {ram:g} MB) "
                  "- skipped")

        mc, pc, n, _ = _measured(m, data, alg, file, c, ram, fallback=False)
        mb, pb, _, below_src = _measured(m, data, alg, file, below, ram, fallback=True)
        mr, pr, _, ref_src = _measured(m, data, alg, file, cpu_max, ram, fallback=True)
        t_mean, t_p95 = r["threshold_mean_pct"] / 100, r["threshold_p95_pct"] / 100
        g_mean, g_p95 = _gain([mc, mr]), _gain([pc, pr])
        gb_mean, gb_p95 = _gain([mb, mc, mr]), _gain([pb, pc, pr])
        rows.append({
            "algorithm": alg, "file_size": r["file_size"], "cpu": c, "ram": ram,
            "cpu_on_grid": bool(r["measured_cpu"]), "decided_by": r["decided_by"],
            "pred_mean_s": r["mean_s"], "meas_mean_s": mc,
            "delta_mean_pct": (mc / r["mean_s"] - 1) * 100,
            "pred_p95_s": r["p95_s"], "meas_p95_s": pc,
            "delta_p95_pct": (pc / r["p95_s"] - 1) * 100, "n_runs": n,
            "tau_mean_pct": t_mean * 100, "tau_p95_pct": t_p95 * 100,
            "G_mean_pct": g_mean * 100, "G_p95_pct": g_p95 * 100,
            "saturation_confirmed": (g_mean < t_mean and g_p95 < t_p95)
            if pd.notna(g_mean) and pd.notna(g_p95) else np.nan,
            "below_cpu": below, "below_mean_s": mb, "below_p95_s": pb, "below_from": below_src,
            "G_below_mean_pct": gb_mean * 100, "G_below_p95_pct": gb_p95 * 100,
            # c* minimal: at the lower level at least one statistic is not saturated
            "minimal_confirmed": (gb_mean >= t_mean or gb_p95 >= t_p95)
            if pd.notna(gb_mean) and pd.notna(gb_p95) else np.nan,
            "ref_mean_s": mr, "ref_p95_s": pr, "reference_from": ref_src,
        })
    v = pd.DataFrame(rows)
    if v["meas_mean_s"].isna().all():
        raise SystemExit(f"[ERROR] {VALIDATION_FILE.name} holds no run of a recommended "
                         "configuration (CPU must be in cores, e.g. 0.26)")
    DIR_SUPPLEMENTARY.mkdir(parents=True, exist_ok=True)
    v.to_csv(DIR_SUPPLEMENTARY / "validation.csv", index=False)
    _write_main_table(v)
    _write_gain_table(v)

    done = v["meas_mean_s"].notna()
    print(f"\nMeasured recommendations: {int(done.sum())} of {len(v)}")
    if done.any():
        print(f"  median |Δμ| = {v.loc[done, 'delta_mean_pct'].abs().median():.1f}%, "
              f"median |Δp95| = {v.loc[done, 'delta_p95_pct'].abs().median():.1f}%")
        for col, what in (("saturation_confirmed", "saturated at c*"),
                          ("minimal_confirmed", "not saturated one level lower")):
            ok = v.loc[done, col]
            print(f"  {what}: {int((ok == True).sum())} of {int(ok.notna().sum())}")  # noqa: E712


def _sources_text(v: pd.DataFrame, column: str) -> str:
    srcs = set(v[column]) - {"missing", "n/a"}
    if srcs == {"same session"}:
        return "measured in the same session"
    if srcs == {"original data"}:
        return "taken from the original measurements"
    return "measured in the same session where available, otherwise taken from the original " \
           "measurements"


def _check(x) -> str:
    return "--" if pd.isna(x) else ("\\checkmark" if x else "$\\times$")


def _delta(x) -> str:
    if pd.isna(x):
        return "--"
    return "0.0" if abs(x) < 0.05 else f"{x:+.1f}"          # avoids "-0.0"


def _wide_table(caption: str, label: str, colspec: str, header: list[str],
                body: list[str]) -> list[str]:
    return ["\\begin{table}[H] ",
            "\\begin{adjustwidth}{-\\extralength}{0cm}",
            "\\small % Change table font size",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "%\\isPreprints{\\centering}{} % Only used for preprints",
            "\\centering",
            f"\\begin{{tabular}}{{{colspec}}}",
            "\\toprule", *header, "\\midrule", *body, "\\bottomrule",
            "\\end{tabular}", "\\end{adjustwidth}", "\\end{table}"]


def _rows(v: pd.DataFrame, cells) -> tuple[list[str], bool]:
    """Table rows; with several file sizes, a File column and a rule between sizes."""
    several = v["file_size"].nunique() > 1
    body, previous = [], None
    for _, r in v.iterrows():
        if several and previous is not None and r["file_size"] != previous:
            body.append("\\midrule")
        previous = r["file_size"]
        first = [display_name(r["algorithm"])] + ([r["file_size"]] if several else [])
        body.append(" & ".join(first + cells(r)) + " \\\\")
    return body, several


def _write_main_table(v: pd.DataFrame) -> None:
    def cells(r):
        cpu = ("" if r["cpu_on_grid"] else "$\\approx$") + cpu_fmt(r["cpu"])
        return [cpu, f"{r['ram']:g}",
                _ms(r["pred_mean_s"]), _ms(r["meas_mean_s"]), _delta(r["delta_mean_pct"]),
                _ms(r["pred_p95_s"]), _ms(r["meas_p95_s"]), _delta(r["delta_p95_pct"]),
                _check(r["saturation_confirmed"]), _check(r["minimal_confirmed"])]

    body, several = _rows(v, cells)
    off = int(several)
    n = v["n_runs"].dropna().unique()
    runs = (f"{int(n[0])} new runs per configuration" if len(n) == 1
            else "new runs at each configuration")
    sizes = ", ".join(v["file_size"].unique())
    files = "files" if several else "file"
    caption = (
        f"Experimental validation of the recommended resources ({sizes} {files}; {runs}). "
        "Pred. -- final model curve at the recommended CPU limit and RAM; Meas. -- new runs "
        "at the same configuration; $\\Delta$ = (Meas. $-$ Pred.) / Pred. Sat. -- saturation "
        "confirmed: the remaining gain to the maximum CPU limit (3 cores, "
        "Equation~\\ref{eq:gain}) is below $\\tau$ for both statistics. Min. -- at the "
        "nearest lower CPU level of the measurement grid the gain still exceeds $\\tau$ for at "
        "least one statistic, i.e., a lower limit would not be sufficient. Values in "
        "Table~\\ref{tab:validation_gain}. $\\approx$ -- CPU limit between the levels of the "
        "original measurement grid.")
    header = [
        f"{' & ' * off} & & \\multicolumn{{3}}{{c}}{{Mean runtime $\\mu$ [ms]}} & "
        "\\multicolumn{3}{c}{95th percentile $p_{95}$ [ms]} & & \\\\",
        f"\\cmidrule(lr){{{4 + off}-{6 + off}}}\\cmidrule(lr){{{7 + off}-{9 + off}}}",
        f"Algorithm & {'File & ' * off}CPU [cores] & RAM [MB] & Pred. & Meas. & "
        "$\\Delta$ [\\%] & Pred. & Meas. & $\\Delta$ [\\%] & Sat. & Min. \\\\",
    ]
    colspec = "l" + "l" * off + "ccrrrrrrcc"
    save_lines(_wide_table(caption, "tab:validation", colspec, header, body),
               DIR_SUPPLEMENTARY / "tab_validation.tex")


def _write_gain_table(v: pd.DataFrame) -> None:
    def g(value, tau, is_contrary):
        """G [%]; bold when the result contradicts the expectation (G ≥ τ at c*,
        or G < τ for both statistics at the lower level)."""
        if pd.isna(value):
            return "--"
        text = f"{value:.1f}"
        return f"\\textbf{{{text}}}" if is_contrary(value, tau) else text

    def cells(r):
        below_bad = (pd.notna(r["G_below_mean_pct"]) and pd.notna(r["G_below_p95_pct"])
                     and r["G_below_mean_pct"] < r["tau_mean_pct"]
                     and r["G_below_p95_pct"] < r["tau_p95_pct"])
        return [
            f"{r['tau_mean_pct']:.1f}", f"{r['tau_p95_pct']:.1f}",
            g(r["G_mean_pct"], r["tau_mean_pct"], lambda x, t: x >= t),
            g(r["G_p95_pct"], r["tau_p95_pct"], lambda x, t: x >= t),
            "--" if pd.isna(r["below_cpu"]) else cpu_fmt(r["below_cpu"]),
            g(r["G_below_mean_pct"], r["tau_mean_pct"], lambda x, t: below_bad),
            g(r["G_below_p95_pct"], r["tau_p95_pct"], lambda x, t: below_bad),
            f"{_ms(r['ref_mean_s'])} / {_ms(r['ref_p95_s'])}",
        ]

    body, several = _rows(v, cells)
    off = int(several)
    caption = (
        "Saturation check for the validated configurations (Table~\\ref{tab:validation}): "
        "threshold $\\tau$ (Equation~\\ref{eq:threshold}) and remaining gain $G$ "
        "(Equation~\\ref{eq:gain}) computed from measured values at the recommended CPU limit "
        "and at the nearest lower CPU level of the measurement grid, with the maximum CPU "
        f"limit (3 cores) as reference (Ref.: $\\mu$ / $p_{{95}}$). Reference "
        f"{_sources_text(v, 'reference_from')}; lower level {_sources_text(v, 'below_from')}. "
        "Bold: result contrary to the expectation ($G \\geq \\tau$ at the recommended limit, "
        "or $G < \\tau$ for both statistics at the lower level).")
    header = [
        f"{' & ' * off} & \\multicolumn{{2}}{{c}}{{$\\tau$ [\\%]}} & "
        "\\multicolumn{2}{c}{$G$ at rec. CPU [\\%]} & "
        "\\multicolumn{3}{c}{Lower CPU level} & Ref. [ms] \\\\",
        f"\\cmidrule(lr){{{2 + off}-{3 + off}}}\\cmidrule(lr){{{4 + off}-{5 + off}}}"
        f"\\cmidrule(lr){{{6 + off}-{8 + off}}}",
        f"Algorithm & {'File & ' * off}$\\mu$ & $p_{{95}}$ & $\\mu$ & $p_{{95}}$ & "
        "CPU & $G_\\mu$ [\\%] & $G_{p95}$ [\\%] & $\\mu$ / $p_{95}$ \\\\",
    ]
    colspec = "l" + "l" * off + "rrrrcrrc"
    save_lines(_wide_table(caption, "tab:validation_gain", colspec, header, body),
               DIR_SUPPLEMENTARY / "tab_validation_gain.tex")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation of the recommendations "
                                                 "with new measurements.")
    parser.add_argument("--table", action="store_true", required=True,
                        help=f"create the LaTeX tables from {VALIDATION_FILE.name}")
    parser.parse_args()
    make_table()


if __name__ == "__main__":
    main()