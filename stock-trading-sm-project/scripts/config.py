import logging
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

TARGET_COL = "target"
CONTINUOUS_TARGET_COL = "continuous_target"
FUTURE_RETURNS_COL = "future_returns"

# Columns that must never be used as model features. BENCHMARK_* columns are
# handled separately by prefix so the SPY comparison series cannot leak
# into the feature matrix by accident.
FORBIDDEN_FEATURE_COLS = {
    "symbol",
    "date",
    TARGET_COL,
    CONTINUOUS_TARGET_COL,
    FUTURE_RETURNS_COL,
}
FORBIDDEN_FEATURE_PREFIXES = ("BENCHMARK_",)

# Categorical inputs are label-encoded to these derived numeric columns.
CATEGORICAL_FEATURE_COLS = ["symbol_encoded"]


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
