"""Loading, cleaning and aggregation of the measurements.

Pipeline:
  1. Read data.csv (one row = one encryption run).
  2. Drop duplicated runs (same combination and run number).
  3. Aggregate the 100 runs of each combination (algorithm, file, CPU, RAM):
     mean (performance), p95 (stability / tail), descriptive standard
     deviation and median, plus the bootstrap uncertainty of these statistics
     (needed for the saturation threshold).
  4. Consistency filter: reject combinations that differ by a large factor
     from the same configuration at the other RAM levels.
  5. Build the model inputs: log10(file size), log10(CPU), log10(RAM).

CPU is stored in data.csv as nominal MHz (--cpus x 2500) and converted to
cores (= the --cpus value) on loading; see ``CPU_BASE_MHZ`` in config.py.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import (ALGORITHMS, BOOTSTRAP_SAMPLES, CPU_BASE_MHZ, FILE_SIZE_BASE,
                    INCONSISTENCY_FACTOR, INPUT_FILE, RANDOM_STATE, RAW_COLUMNS, RESULTS_DIR,
                    TIME_COLUMN)

FEATURES = ["log_file_size", "log_cpu", "log_ram"]
GROUP_KEYS = ["algorithm", "file", "cpu", "ram"]
REJECTED_FILE = RESULTS_DIR / "rejected_inconsistent_combinations.csv"


def parse_file_size(value) -> float:
    """Nominal size in bytes: '1kB.txt' -> 1000, '1.5MB' -> 1500000, number -> number."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*(B|kB|KB|kb|MB|mb|GB|gb)", str(value))
    if not match:
        raise ValueError(f"Cannot parse file size: {value!r}")
    number = float(match.group(1).replace(",", "."))
    return number * {"b": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9}[match.group(2).lower()]


def format_size(n_bytes: float) -> str:
    """Nominal size in bytes -> label, e.g. 1e6 -> '1MB'."""
    for unit, factor in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n_bytes >= factor:
            return f"{n_bytes / factor:g}{unit}"
    return f"{n_bytes:g}B"


def to_number(series: pd.Series) -> pd.Series:
    """Numeric column; accepts both '.' and ',' as the decimal separator."""
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False),
                         errors="coerce")


def read_runs(path, cpu_per_core: float = CPU_BASE_MHZ) -> pd.DataFrame:
    """Raw runs in data.csv format with internal column names and CPU in cores.

    ``cpu_per_core`` is the value of the CPU column that means one core:
    2500 for nominal MHz (data.csv), 1 for a file that already stores cores.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.rename(columns=RAW_COLUMNS)
    for column in ("cpu", "ram", TIME_COLUMN):
        df[column] = to_number(df[column])
    # -> cores (--cpus); rounding removes number-formatting noise
    df["cpu"] = (df["cpu"] / cpu_per_core).round(6)
    return df


def load_measurements() -> pd.DataFrame:
    """Raw measurements after cleaning."""
    if not INPUT_FILE.exists():
        raise SystemExit(f"[ERROR] File not found: {INPUT_FILE}")

    df = read_runs(INPUT_FILE)
    unknown = sorted(set(df["algorithm"].dropna()) - set(ALGORITHMS))
    if unknown:
        print(f"[WARNING] Skipped algorithms not listed in config.ALGORITHMS: {unknown}")
    df = df[df["algorithm"].isin(ALGORITHMS)]

    key = ["cpu", "ram", "file", "algorithm", "trial"]
    duplicated = df.duplicated(subset=key, keep="first")
    if duplicated.any():
        print(f"[WARNING] Removed {duplicated.sum()} duplicated runs")
        df = df[~duplicated]

    df = df.dropna(subset=[TIME_COLUMN])
    return df[df[TIME_COLUMN] > 0]


def bootstrap_uncertainty(df: pd.DataFrame) -> pd.DataFrame:
    """Relative uncertainty (standard error / value) of the mean, p95 and
    standard deviation of every combination.

    The 100 runs are resampled with replacement ``BOOTSTRAP_SAMPLES`` times and
    the spread of the statistic over the resamples is measured.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for key, g in df.groupby(GROUP_KEYS):
        x = g[TIME_COLUMN].to_numpy()
        sample = x[rng.integers(0, len(x), (BOOTSTRAP_SAMPLES, len(x)))]
        rows.append((*key,
                     sample.mean(axis=1).std() / x.mean(),
                     np.quantile(sample, 0.95, axis=1).std() / np.quantile(x, 0.95),
                     sample.std(axis=1, ddof=1).std() / x.std(ddof=1)))
    return pd.DataFrame(rows, columns=GROUP_KEYS + ["relse_mean", "relse_p95", "relse_std"])


def aggregate(df: pd.DataFrame, factor: float | None = INCONSISTENCY_FACTOR,
              write_rejected: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate the runs to one row per combination (algorithm, file, CPU, RAM).

    Parameters
    ----------
    df : raw runs from :func:`load_measurements`.
    factor : consistency-filter factor; ``None`` disables the filter
        (sensitivity analysis).
    write_rejected : save the rejected combinations to a CSV file.

    Returns
    -------
    (aggregated data, rejected combinations)
    """
    agg = (df.groupby(GROUP_KEYS)[TIME_COLUMN]
             .agg(mean="mean", median="median", std="std",
                  p95=lambda s: s.quantile(0.95), n="count")
             .reset_index())
    agg = agg.merge(bootstrap_uncertainty(df), on=GROUP_KEYS)
    agg["file_bytes"] = agg["file"].map(parse_file_size)
    agg = agg[agg["std"] > 0]

    # --- consistency filter (on the mean) ---
    siblings = agg.groupby(["algorithm", "file", "cpu"])["mean"].transform("median")
    ratio = agg["mean"] / siblings
    if factor is None:
        bad = pd.Series(False, index=agg.index)
    else:
        bad = (ratio > factor) | (ratio < 1 / factor)
    rejected = agg[bad].assign(ratio=ratio[bad], median_over_ram=siblings[bad])
    if bad.any() and write_rejected:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        rejected.to_csv(REJECTED_FILE, index=False)
        print(f"[WARNING] Rejected {bad.sum()} inconsistent combinations "
              f"(list: {REJECTED_FILE.relative_to(RESULTS_DIR.parent)})")
    agg = agg[~bad]

    agg["alg_order"] = agg["algorithm"].map(ALGORITHMS.index)
    agg = agg.sort_values(["alg_order", "file_bytes", "cpu", "ram"])
    return agg.drop(columns="alg_order").reset_index(drop=True), rejected


def actual_bytes(nominal):
    """Nominal size (1 kB = 1e3, 1 MB = 1e6) -> actual number of bytes for
    ``FILE_SIZE_BASE`` (1000 or 1024).

    Also works for sizes outside the measurements (e.g. 3 MB -> 3 * 1024**2
    with base 1024).
    """
    v = np.asarray(nominal, dtype=float)
    if FILE_SIZE_BASE == 1000:
        return v
    power = np.clip(np.floor(np.log10(v) / 3 + 1e-9), 0, 3)
    return v / 1000.0 ** power * float(FILE_SIZE_BASE) ** power


def make_features(file_bytes, cpu, ram) -> pd.DataFrame:
    """Model inputs on the log10 scale.

    ``file_bytes`` is the nominal size (the key used in the results); the
    feature is computed from the actual number of bytes.
    """
    return pd.DataFrame({
        "log_file_size": np.log10(actual_bytes(file_bytes)),
        "log_cpu": np.log10(np.asarray(cpu, dtype=float)),
        "log_ram": np.log10(np.asarray(ram, dtype=float)),
    })


def features_of(frame: pd.DataFrame) -> pd.DataFrame:
    """Model inputs for the rows of an aggregated frame."""
    return make_features(frame["file_bytes"], frame["cpu"], frame["ram"])


def target_of(frame: pd.DataFrame, stat: str) -> np.ndarray:
    """Model target: log10 of the chosen statistic ("mean" or "p95")."""
    return np.log10(frame[stat].to_numpy())


def load_dataset(factor: float | None = INCONSISTENCY_FACTOR, return_rejected: bool = False):
    """Load and aggregate the measurements.

    ``factor=None`` disables the consistency filter (sensitivity analysis).
    """
    df = load_measurements()
    agg, rejected = aggregate(df, factor, write_rejected=factor is not None)
    print(f"[OK] {len(df)} runs -> {len(agg)} combinations "
          f"(statistics: mean and p95 runtime, log10 scale"
          f"{'' if factor is not None else ', WITHOUT consistency filter'})")
    return (agg, rejected) if return_rejected else agg