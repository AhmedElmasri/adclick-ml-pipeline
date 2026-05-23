from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURES_DIR = OUTPUT_DIR / "figures"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"

RAW_DATA_PATH = RAW_DATA_DIR / "advertising.csv"

TARGET_COLUMN = "Clicked on Ad"

# Columns used in the original notebook logic:
# - Ad Topic Line and Timestamp are dropped.
# - City and Country are one-hot encoded.
# - Numerical features are kept.
NUMERIC_FEATURES = [
    "Daily Time Spent on Site",
    "Age",
    "Area Income",
    "Daily Internet Usage",
    "Male",
]

CATEGORICAL_FEATURES = [
    "City",
    "Country",
]

DROPPED_COLUMNS = [
    "Ad Topic Line",
    "Timestamp",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 3

BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
