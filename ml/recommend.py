"""Optimal container resources for any algorithm and file size.

Uses the models saved by run_all.py (run run_all.py first).

Examples:
  python recommend.py --algorithm RSA-2048 --file-size 1MB
  python recommend.py --algorithm AES-256 --file-size 3MB
  python recommend.py --algorithm HYBRID-RSA-2048 --file-size 10MB

CPU in cores = the value for ``docker run --cpus``.

From Python:
  import joblib
  optimizers = joblib.load("results/final_models.joblib")
  r = optimizers["RSA-2048"].optimum("1MB")
  print(r["cpu"], r["ram"])
"""

from __future__ import annotations

import argparse

import joblib

from config import ALGORITHMS, CPU_DECIMALS, FINAL_MODELS_FILE, display_name


def print_recommendation(r: dict) -> None:
    """Human-readable summary of one optimum."""
    decided = "mean (performance)" if r["decided_by"] == "mean" else "p95 (stability)"
    d = CPU_DECIMALS
    print("\n" + "=" * 64)
    print(f"  {display_name(r['algorithm'])}, file {r['file_size']}")
    print("=" * 64)
    print(f"  Optimal CPU         : {r['cpu']:.{d}f} cores (--cpus)   (decided by: {decided})")
    print(f"  Optimal RAM         : {r['ram']:g} MB")
    print(f"  Mean saturation     : CPU ≈ {r['cpu_mean']:.{d}f}")
    print(f"  p95 saturation      : CPU ≈ {r['cpu_p95']:.{d}f}")
    print(f"  Mean runtime        : {r['mean_s'] * 1000:.4g} ms")
    print(f"  p95 runtime         : {r['p95_s'] * 1000:.4g} ms  "
          f"({r['tail_ratio']:.2f} × mean)")
    print(f"  Standard deviation  : {r['std_s'] * 1000:.4g} ms  "
          f"(CV = {r['cv_pct']:.1f}% of the mean)")
    print(f"  CPU saving          : {r['cpu_saving_pct']:.1f}% vs. the maximum")
    if not r["saturated"]:
        print("  [WARNING] Saturation not reached within the measured CPU range.")
    if r.get("warning"):
        print(f"  [WARNING] {r['warning']}")
    print("=" * 64 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimal container CPU and RAM.")
    parser.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    parser.add_argument("--file-size", required=True, help="e.g. 1MB, 500kB, 1.5MB")
    args = parser.parse_args()

    if not FINAL_MODELS_FILE.exists():
        raise SystemExit("[ERROR] Run first: python run_all.py")
    print_recommendation(joblib.load(FINAL_MODELS_FILE)[args.algorithm].optimum(args.file_size))


if __name__ == "__main__":
    main()
