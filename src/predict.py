import argparse
import sys
import warnings
from pathlib import Path
from typing import Dict, Optional

# Allows this file to run both as `python -m src.predict` and `python src/predict.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, PREDICTIONS_DIR

warnings.filterwarnings(
    "ignore",
    message="Found unknown categories in columns.*",
    category=UserWarning,
)


def load_trained_model(model_path: Path = BEST_MODEL_PATH):
    """Load a trained model pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python run_pipeline.py` first."
        )

    return joblib.load(model_path)


def predict_dataframe(
    input_df: pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Predict labels and probabilities for a dataframe of raw input records."""
    model = load_trained_model(model_path)

    predictions = model.predict(input_df)
    result_df = input_df.copy()
    result_df["predicted_clicked_on_ad"] = predictions

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)
        if proba.shape[1] == 2:
            result_df["predicted_probability_clicked"] = proba[:, 1]

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(output_path, index=False)

    return result_df


def predict_single(input_data: Dict, model_path: Path = BEST_MODEL_PATH) -> Dict:
    """Predict a single raw input record."""
    input_df = pd.DataFrame([input_data])
    prediction_df = predict_dataframe(input_df, model_path=model_path)
    return prediction_df.iloc[0].to_dict()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch prediction.")
    parser.add_argument("--input", type=Path, required=True, help="Input CSV path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PREDICTIONS_DIR / "batch_predictions.csv",
        help="Output predictions CSV path.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=BEST_MODEL_PATH,
        help="Trained model path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = pd.read_csv(args.input)
    predictions = predict_dataframe(df, model_path=args.model_path, output_path=args.output)
    print(f"Predictions saved to: {args.output}")
    print(predictions.head())
