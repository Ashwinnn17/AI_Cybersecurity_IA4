"""
config.py
---------
Central configuration for the NIDS pipeline.
Edit paths, column lists, and hyperparameters here.
"""

# ── File paths ────────────────────────────────────────────────────────────────
TRAIN_FILE = "UNSW_NB15_train_40k.csv"
TEST_FILE  = "UNSW_NB15_test_10k.csv"
OUTPUT_DIR = "nids_outputs"          # all plots and CSVs are saved here

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_STATE = 42

# ── Column definitions ───────────────────────────────────────────────────────
CAT_COLS = ["proto", "state", "service"]

NUM_COLS = [
    "dur", "sbytes", "dbytes", "spkts", "dpkts",
    "sload", "dload", "sttl", "dttl", "smean", "dmean", "sinpkt",
]

TARGET = "label"

# ── Preprocessing hyperparameters ─────────────────────────────────────────────
OUTLIER_LOWER_QUANTILE = 0.01   # IQR clipping lower bound
OUTLIER_UPPER_QUANTILE = 0.99   # IQR clipping upper bound
CORR_THRESHOLD         = 0.03   # minimum |corr| with target to keep feature

# ── Model-specific settings ───────────────────────────────────────────────────
KNN_K          = 7
SVM_SUBSET     = 10_000   # SVM trained on a random subset (O(n^2) memory)
GB_SUBSET      = 20_000   # Gradient Boosting subset
RF_N_TREES     = 100
GB_N_TREES     = 100
DNN_EPOCHS     = 30
DNN_BATCH_SIZE = 512
DNN_PATIENCE   = 5        # EarlyStopping patience
