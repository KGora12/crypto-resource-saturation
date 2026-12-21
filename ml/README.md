# ML-based CPU/RAM optimisation of cryptographic containers

Analysis code for finding the smallest container CPU and RAM limits at which the
runtime of a cryptographic operation (AES, ECC, RSA and hybrid RSA + AES) is
**saturated**, i.e. a larger allocation no longer improves either the mean
runtime (performance) or its 95th percentile (stability).

For every algorithm, seven regression models (lookup baseline, Ridge, Random
Forest, LightGBM, SVR, kNN, MLP) predict runtime from the file size, CPU limit
and RAM limit. The best model is selected on a validation set, confirmed on a
held-out test set and then used to compute the optimal resources.

The measurements come from the Docker-based benchmark platform:
<https://github.com/KGora12/crypto-resource-saturation>.

## Repository layout

| File | Purpose |
|---|---|
| `config.py` | All settings: paths, algorithms, thresholds, split fractions, colours |
| `data.py` | Loading, cleaning and aggregation of the raw runs; model features |
| `split.py` | Balanced train / validation / test split by measurement point |
| `models.py` | The seven regression models and hyperparameter tuning |
| `metrics.py` | Regression metrics, saturation labels and decision metrics |
| `optimum.py` | Saturation curves and the CPU/RAM optimum |
| `plots.py` | Figures (publication style, PDF) |
| `latex_tables.py` | LaTeX tables in the MDPI format |
| `supplementary_analyses.py` | Confidence intervals, ablation, threshold and filter sensitivity |
| `run_all.py` | **Main entry point** – the full pipeline (stages 1–6) |
| `operating_zones.py` | Operating-zone figures from the saved models |
| `cpu_saving_table.py` | CPU-saving table from the saved models |
| `recommend.py` | Optimal resources for any algorithm and file size |
| `validation_table.py` | Plan and tables for the experimental validation of the optima |
| `run_validation.py` | Runs the validation measurements in Docker |

## Requirements

Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Input data

`data.csv` in the repository root, one row per encryption run:

| Column | Meaning |
|---|---|
| `CPU` | CPU limit as nominal MHz (`--cpus` × 2500) |
| `RAM` | memory limit [MB] |
| `PLIK` | input file (`1kB.txt` … `10MB.txt`) |
| `Algorytm` | algorithm name (see `ALGORITHMS` in `config.py`) |
| `Próba` | run number (1–100) |
| `Opóźnienie(s)` | runtime [s] |

The column names are those written by the measurement platform; they are
mapped to internal names in `config.RAW_COLUMNS`.

## Usage

```bash
# full analysis (about 3-4 minutes); writes everything to results/
python run_all.py

# recommendation for a given algorithm and file size
python recommend.py --algorithm RSA-2048 --file-size 3MB

# CPU-saving table and operating-zone figures from the saved models
python cpu_saving_table.py
python operating_zones.py
```

From Python:

```python
import joblib
optimizers = joblib.load("results/final_models.joblib")
r = optimizers["AES-256"].optimum("1MB")
print(r["cpu"], r["ram"])     # CPU in cores (docker --cpus), RAM in MB
```

### Experimental validation of the optima

```bash
python validation_table.py --template                  # validation_plan.json + validation_measurements.csv
python run_validation.py --image <image> --files-dir <folder> --dry-run
python run_validation.py --image <image> --files-dir <folder>
python validation_table.py --table                     # LaTeX tables
```

## Outputs

```
results/
├── 1_data_split/              split table and map, data with the split column
├── 2_model_comparison/        per statistic (mean, p95): metrics, confusion matrices,
│                              predicted-vs-measured figures
├── 3_optimal_resources/       model ranking, per-algorithm curves, optimum tables
├── 4_final_figures/           resource map, savings, operating zones
├── 5_supplementary_analyses/  CIs, ablation, sensitivity, hyperparameters, validation
└── final_models.joblib        fitted optimizers used by recommend.py
```

## Method in brief

* Targets: log10 of the mean and of the 95th percentile of 100 runs, modelled
  separately for each algorithm.
* Split unit: a measurement point (algorithm, file, CPU) with all its RAM
  levels; the extreme CPU levels stay in training (interpolation only).
* Saturation: remaining gain `G(c) = 1 − min_{c' ≥ c} S(c') / S(c)`; a resource
  is saturated when `G < τ`, with `τ = max(5 %, 2 × measurement uncertainty)`.
* Optimal CPU: the smallest CPU at which both the mean and the p95 are
  saturated, rounded up to 0.02 cores.

## Reproducibility

All random steps use `RANDOM_STATE = 42`. Random Forest is trained with
`n_jobs=-1`, so its predictions can differ between runs in the last floating-point
digit (~1e-15); tables and figures are not affected.
