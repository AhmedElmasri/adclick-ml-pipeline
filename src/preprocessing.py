from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split the raw dataframe into features and target.

    The original notebook drops 'Ad Topic Line' and 'Timestamp'.
    In this production pipeline, the ColumnTransformer only selects the
    numeric and categorical columns needed by the model, so unused text/date
    columns are ignored automatically.
    """
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """
    Build the preprocessing transformer.

    - Numeric columns are standardized.
    - City and Country are one-hot encoded with drop='first', matching the
      pd.get_dummies(..., drop_first=True) logic used in the notebook.
    - Unknown categories during inference are ignored instead of breaking the app.
    """
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", drop="first")

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return preprocessor
