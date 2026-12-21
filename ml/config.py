"""Project-wide configuration.

Every experiment setting lives in this module; change values here rather than
in the code that uses them.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "data.csv"
RESULTS_DIR = PROJECT_DIR / "results"

DIR_SPLIT = RESULTS_DIR / "1_data_split"
DIR_MODELS = RESULTS_DIR / "2_model_comparison"
DIR_OPTIMUM = RESULTS_DIR / "3_optimal_resources"
DIR_FINAL = RESULTS_DIR / "4_final_figures"
DIR_SUPPLEMENTARY = RESULTS_DIR / "5_supplementary_analyses"

FINAL_MODELS_FILE = RESULTS_DIR / "final_models.joblib"

# ---------------------------------------------------------------------------
# Raw measurement file
# ---------------------------------------------------------------------------
# One row of data.csv = one encryption run. The raw column names are kept as
# written by the measurement platform and mapped to internal names on loading.
RAW_COLUMNS = {
    "Algorytm": "algorithm",
    "PLIK": "file",
    "CPU": "cpu",
    "RAM": "ram",
    "Próba": "trial",
    "Opóźnienie(s)": "runtime_s",
}
TIME_COLUMN = "runtime_s"

# ---------------------------------------------------------------------------
# CPU unit
# ---------------------------------------------------------------------------
# data.csv stores CPU as nominal MHz = --cpus x 2500 MHz (2500 MHz is the base
# clock of one host CPU thread). On loading the value is divided by
# CPU_BASE_MHZ, so everywhere in the project CPU is expressed in cores, i.e. the
# value of Docker's --cpus option (25 MHz -> 0.01, 7500 MHz -> 3).
# The models are unaffected: the feature is log10(CPU) and a constant factor
# only shifts it.
CPU_BASE_MHZ = 2500
CPU_LABEL = "CPU limit [cores]"
RAM_LABEL = "RAM limit [MB]"
CPU_DECIMALS = 2         # CPU is always printed with 2 decimal places

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
# Statistics of the 100 runs (each gets its own models and its own optimum):
#   mean - mean runtime (performance, typical behaviour)
#   p95  - 95th percentile: 95% of the runs finish within this time
#          (stability / tail of the distribution - the slowest 5% of runs)
# The standard deviation and CV = std / mean are reported descriptively only:
# with 100 runs the standard deviation has an uncertainty of 10-30% (it depends
# on a few of the longest runs), while p95 is known to about 5%.
STATISTICS = {"mean": "Mean runtime", "p95": "95th percentile runtime"}
STAT_FOLDERS = {"mean": "mean", "p95": "p95"}
STAT_SYMBOLS = {"mean": "μ", "p95": "p95"}
TAIL = "p95"

# Consistency filter: a combination whose mean differs by more than this
# factor from the same configuration at the other RAM levels is rejected
# (logging error).
INCONSISTENCY_FACTOR = 5

# ---------------------------------------------------------------------------
# Train / validation / test split
# ---------------------------------------------------------------------------
# The split unit is a measurement point (algorithm, file, CPU): all RAM levels
# of a point go to the SAME subset. The extreme CPU levels (smallest and
# largest) always stay in training, so validation and test measure
# interpolation, not extrapolation.
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Resource optimum
# ---------------------------------------------------------------------------
# A resource is "saturated" when any further increase improves the statistic
# by less than the threshold. Optimal CPU = the smallest CPU at which the mean
# AND the p95 are saturated at the same time.
THRESHOLDS = {"mean": 0.05, "p95": 0.05}

# The threshold may not be smaller than the measurement uncertainty, otherwise
# an "improvement" could be pure noise. Effective threshold per
# (algorithm, file):
#     tau = max(THRESHOLDS[stat], NOISE_K x relative uncertainty of the statistic)
# Uncertainty = the larger of (a) the bootstrap of the 100 runs and (b) the
# spread between measurement series (same CPU, different RAM); see metrics.py.
# Typical values: mean about 5%, p95 about 5-15%.
NOISE_K = 2
BOOTSTRAP_SAMPLES = 200

GRID_POINTS = 400        # density of the CPU grid used to search for the optimum
ROUND_CPU_TO = 0.02      # recommended CPU is rounded up to this step [cores]

# ---------------------------------------------------------------------------
# Algorithms, display names and colours
# ---------------------------------------------------------------------------
# Names = values of the algorithm column in data.csv (also used in file names).
# The hybrid scheme (RSA-OAEP-2048 + AES-256-GCM) is last, so on the 3x3 figure
# grids it lands in the 4th row, centred.
ALGORITHMS = [
    "AES-128", "AES-192", "AES-256",
    "ECC-secp256k1", "ECC-secp256r1", "ECC-secp384r1",
    "RSA-1024", "RSA-2048", "RSA-4096",
    "HYBRID-RSA-2048",
]

# Names shown on figures and in tables (no entry = name as in data.csv).
DISPLAY_NAMES = {"HYBRID-RSA-2048": "RSA-2048 (hybrid)"}


def display_name(algorithm: str) -> str:
    """Name of an algorithm as shown on figures and in tables."""
    return DISPLAY_NAMES.get(algorithm, algorithm)


COLORS = {
    "AES-128": "#9ecae1", "AES-192": "#4292c6", "AES-256": "#08519c",
    "ECC-secp256k1": "#a1d99b", "ECC-secp256r1": "#41ab5d", "ECC-secp384r1": "#006d2c",
    "RSA-1024": "#fc9272", "RSA-2048": "#ef3b2c", "RSA-4096": "#99000d",
    "HYBRID-RSA-2048": "#e3c16f",
}

# Family = part of the name before the first "-" (AES, ECC, RSA, HYBRID)
FAMILY_CMAPS = {"AES": "Blues", "ECC": "Greens", "RSA": "Reds", "HYBRID": "YlOrBr"}

MODEL_ORDER = ["Lookup", "Ridge", "Random Forest", "LightGBM", "SVR", "kNN", "MLP"]

MODEL_COLORS = {
    "Lookup": "#7f7f7f", "Ridge": "#9467bd", "Random Forest": "#2ca02c",
    "LightGBM": "#d62728", "SVR": "#1f77b4", "kNN": "#ff7f0e", "MLP": "#8c564b",
}

SPLIT_COLORS = {"train": "#d9d9d9", "val": "#fdae6b", "test": "#4292c6"}

# ---------------------------------------------------------------------------
# File sizes
# ---------------------------------------------------------------------------
# File names (1kB.txt ...) and result keys are NOMINAL: 1 kB = 1e3, 1 MB = 1e6
# (table and figure labels do not change). The model feature is log10 of the
# ACTUAL number of bytes:
#   FILE_SIZE_BASE = 1000 -> 1 kB = 1000 B, 1 MB = 1 000 000 B
#   FILE_SIZE_BASE = 1024 -> 1 kB = 1024 B, 1 MB = 1 048 576 B (KiB / MiB)
# Check the test files (ls -l / stat -c %s) and set this accordingly.
FILE_SIZE_BASE = 1000

# Measured file sizes (nominal bytes)
FILE_SIZES = [1e3, 1e4, 1e5, 1e6, 1e7]

# ---------------------------------------------------------------------------
# Supplementary analyses (stage 6 of run_all.py)
# ---------------------------------------------------------------------------
RUN_SUPPLEMENTARY_ANALYSES = True   # False = skip stage 6 entirely
RUN_FILTER_SENSITIVITY = True       # False = skip the longest part (rerun without the filter)
CI_BOOTSTRAP_SAMPLES = 1000         # confidence intervals of the test metrics
CI_LEVEL = 0.95
SENSITIVITY_TAUS = [0.03, 0.05, 0.10]   # minimum saturation threshold
SENSITIVITY_KS = [1, 2, 3]              # uncertainty multiplier

# Experimental validation of the recommendations (validation_table.py)
VALIDATION_SIZES = [1e6]          # file sizes to validate (1e6 = 1 MB)
VALIDATION_RUNS = 100             # runs per configuration (as in the main experiment)
VALIDATION_FILE = PROJECT_DIR / "validation_measurements.csv"  # template for manual entry
VALIDATION_RAW_FILE = PROJECT_DIR / "validation_runs.csv"      # OR raw runs in data.csv format
VALIDATION_PLAN_FILE = PROJECT_DIR / "validation_plan.json"    # settings for run_validation.py

# ---------------------------------------------------------------------------
# LaTeX tables - \cite keys next to the metrics in the model-selection table
# ---------------------------------------------------------------------------
METRIC_CITES = {"R2": "24c", "MAE": "24b", "MdAPE": "24b",
                "FAC2": "24c", "BA": "24d", "F1": "24d"}
