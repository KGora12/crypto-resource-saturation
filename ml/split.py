"""Train / validation / test split.

Why three subsets?
  * training (train)   - the models learn on it,
  * validation (val)   - hyperparameters are tuned and the best model is
                         selected on it; the models do not see it in training,
  * test               - used ONCE, at the very end, for an unbiased
                         evaluation; it does not influence any decision.

How the data are split
  The unit is a MEASUREMENT POINT = (algorithm, file, CPU). All RAM levels of
  a point go to the same subset - otherwise the training set would contain an
  almost identical "twin" of a test point (same CPU, different RAM) and the
  score would be inflated.

  The split is random but STRATIFIED: done separately for every
  (algorithm, file) pair, so every algorithm and file size has points in
  validation and test.

  The extreme CPU levels (smallest and largest) always stay in training: the
  evaluation measures interpolation between measured CPU levels, not
  extrapolation beyond the measured range. Extreme = smallest and largest
  MEASURED level of the given (algorithm, file) pair, not of the whole data
  set - e.g. for RSA with a 1 MB file the smallest measured CPU is 0.2 cores,
  not 0.01.
  Pairs with fewer than 3 interior CPU levels (RSA 10 MB: only 2 and 3 cores)
  stay entirely in training - their optimum is a boundary estimate.

  The split is BALANCED (see :func:`make_split`): every interior CPU level
  goes to validation and to test about equally often, held-out CPU levels are
  never adjacent, and validation and test contain a similar number of "hard"
  points (close to the saturation threshold). This makes the validation and
  test results comparable.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from config import ALGORITHMS, RANDOM_STATE, TEST_FRACTION, VAL_FRACTION, display_name
from metrics import effective_thresholds, saturation_labels


def _hard_points(agg: pd.DataFrame) -> set:
    """Points whose true remaining gain G lies between 0.5x and 2x the
    saturation threshold (for the mean OR p95).

    For these points the "saturated" label depends on measurement noise. They
    are used ONLY to stratify the split (like stratifying by class in
    classification), so that validation and test are equally difficult. No
    model ever sees this information.
    """
    frame = agg.assign(split="train")
    hard = set()
    for stat in ("mean", "p95"):
        t = saturation_labels(frame, stat, effective_thresholds(frame, stat))
        ratio = t["gain"] / t["threshold"]
        near = t[(ratio > 0.5) & (ratio < 2)]
        hard |= set(zip(near["algorithm"], near["file"], near["cpu"]))
    return hard


def _candidates(levels, interior, n_test: int, n_val: int) -> list:
    """All (test, val) assignments of interior levels in which no two held-out
    CPU levels are adjacent, so every val/test point has both neighbouring
    CPU levels in training (pure interpolation)."""
    position = {c: i for i, c in enumerate(levels)}
    k = n_test + n_val
    out = []
    for chosen in combinations(interior, k):
        idx = sorted(position[c] for c in chosen)
        spaced = all(b - a >= 2 for a, b in zip(idx, idx[1:]))
        for test in combinations(chosen, n_test):
            val = tuple(c for c in chosen if c not in test)
            out.append((test, val, spaced))
    if any(c[2] for c in out):
        out = [c for c in out if c[2]]
    return [(t, v) for t, v, _ in out]


def make_split(agg: pd.DataFrame) -> pd.DataFrame:
    """Add a ``split`` column (train / val / test) using a BALANCED split.

      * unit: point (algorithm, file, CPU) - all RAM levels together,
      * extreme CPU levels (smallest and largest MEASURED for the given
        algorithm-file pair) always in training,
      * held-out CPU levels are never adjacent (both neighbours in training),
      * the (algorithm, file) pairs are processed one by one and each gets the
        assignment that best equalises:
          - the number of occurrences of EVERY CPU level in validation and test,
          - the number of hard points (close to the threshold) in validation
            and test.
        Ties are broken at random (RANDOM_STATE); the order of the pairs is
        random as well.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    agg = agg.copy()
    agg["split"] = "train"
    hard = _hard_points(agg)

    count = {"val": {}, "test": {}}
    hard_count = {"val": 0, "test": 0}
    pairs = list(agg.groupby(["algorithm", "file"], sort=True).groups)
    rng.shuffle(pairs)

    for algorithm, file in pairs:
        mask = (agg["algorithm"] == algorithm) & (agg["file"] == file)
        levels = sorted(agg.loc[mask, "cpu"].unique())
        # Extremes are taken for THIS (algorithm, file) pair, not globally.
        interior = levels[1:-1]
        if len(interior) < 3:          # too few levels (e.g. RSA 10 MB) -> training only
            continue
        n_test = max(1, int(round(TEST_FRACTION * len(levels))))
        n_val = max(1, int(round(VAL_FRACTION * len(levels))))

        best, best_cost = [], np.inf
        for test, val in _candidates(levels, interior, n_test, n_val):
            cost = 0.0
            for name, chosen in (("val", val), ("test", test)):
                cost += sum((count[name].get(c, 0) + 1) ** 2 for c in chosen)
            h_val = hard_count["val"] + sum((algorithm, file, c) in hard for c in val)
            h_test = hard_count["test"] + sum((algorithm, file, c) in hard for c in test)
            cost += 3.0 * (h_val - h_test) ** 2
            if cost < best_cost - 1e-9:
                best, best_cost = [(test, val)], cost
            elif abs(cost - best_cost) <= 1e-9:
                best.append((test, val))
        test, val = best[rng.integers(len(best))]

        for name, chosen in (("val", val), ("test", test)):
            for c in chosen:
                count[name][c] = count[name].get(c, 0) + 1
            hard_count[name] += sum((algorithm, file, c) in hard for c in chosen)
        agg.loc[mask & agg["cpu"].isin(test), "split"] = "test"
        agg.loc[mask & agg["cpu"].isin(val), "split"] = "val"

    _check_split(agg)
    print(f"[OK] Balanced split: points close to the threshold - val {hard_count['val']}, "
          f"test {hard_count['test']}")
    return agg


def _check_split(agg: pd.DataFrame) -> None:
    """Sanity checks: (1) the extreme CPU levels of every (algorithm, file) pair
    are in training, (2) all RAM levels of a point are in one subset, (3) every
    val/test point has both neighbouring CPU levels in training (when possible)."""
    for (algorithm, file), g in agg.groupby(["algorithm", "file"]):
        per_cpu = g.groupby("cpu")["split"].agg(["nunique", "first"]).sort_index()
        if (per_cpu["nunique"] > 1).any():
            raise AssertionError(f"{algorithm} {file}: RAM levels of one point in different subsets")
        labels = per_cpu["first"].to_numpy()
        if labels[0] != "train" or labels[-1] != "train":
            raise AssertionError(f"{algorithm} {file}: extreme CPU level outside training")
        for i in range(1, len(labels) - 1):
            if labels[i] != "train" and (labels[i - 1] != "train" or labels[i + 1] != "train"):
                print(f"[WARNING] {algorithm} {file}: adjacent CPU level outside training "
                      f"(CPU {per_cpu.index[i]:g})")


def split_summary(agg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Number of combinations in every subset, per algorithm, and their shares [%]."""
    table = (agg.groupby(["algorithm", "split"]).size().unstack(fill_value=0)
               .reindex(index=[a for a in ALGORITHMS if a in agg["algorithm"].unique()],
                        columns=["train", "val", "test"], fill_value=0))
    table.loc["Total"] = table.sum()
    shares = table.div(table.sum(axis=1), axis=0) * 100
    return table, shares


SPLIT_CAPTION = ("Number of measurement combinations (algorithm, file, CPU, RAM) for each "
                 "algorithm in the training, validation, and test sets.")


def write_split_table(table: pd.DataFrame, shares: pd.DataFrame, path) -> None:
    """LaTeX table of the split (MDPI style, tabularx with a bold header)."""
    lines = [
        "\\begin{table}[H] ",
        "%\\small % Change table font size",
        f"\\caption{{{SPLIT_CAPTION}\\label{{tab:split}}}}",
        "%\\isPreprints{\\centering}{} % Only used for preprints",
        "\\begin{tabularx}{\\textwidth}{CCCC}",
        "\\toprule",
        "\\textbf{Algorithm}\t& \\textbf{Training}\t& \\textbf{Validation} & \\textbf{Test}\\\\",
        "\\midrule",
    ]
    for algorithm, row in table.iterrows():
        if algorithm == "Total":
            lines.append("\\midrule")
            share = shares.loc["Total"]
            lines.append(f"Total & {row['train']} ({share['train']:.0f}\\%) & "
                         f"{row['val']} ({share['val']:.0f}\\%) & "
                         f"{row['test']} ({share['test']:.0f}\\%) \\\\")
        else:
            lines.append(f"{display_name(algorithm)} & {row['train']} & {row['val']} & "
                         f"{row['test']} \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}", "\\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved table: {path.parent.name}/{path.name}")
