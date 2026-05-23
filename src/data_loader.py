import pandas as pd

from src.config import RAW_DATA_PATH, TARGET_COLUMN


def load_data(data_path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw advertising dataset."""
    return pd.read_csv(data_path)


def validate_data(df: pd.DataFrame) -> None:
    """Validate that the required target column exists and contains no missing values."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column contains missing values: {TARGET_COLUMN}")

    if df.empty:
        raise ValueError("The dataset is empty.")
