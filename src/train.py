import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Allows this file to run both as `python -m src.train` and `python src/train.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_DIR,
    MODEL_METADATA_PATH,
    PREDICTIONS_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
)
from src.data_loader import load_data, validate_data
from src.eda import run_basic_eda
from src.evaluate import evaluate_model
from src.preprocessing import build_preprocessor, split_features_target

warnings.filterwarnings(
    "ignore",
    message="Found unknown categories in columns.*",
    category=UserWarning,
)


def build_pipeline(model_name: str) -> Pipeline:
    """Create a preprocessing + model pipeline."""
    model_name = model_name.lower()

    if model_name == "svc":
        estimator = SVC()
    elif model_name in {"random_forest", "rf"}:
        estimator = RandomForestClassifier(random_state=RANDOM_STATE)
    else:
        raise ValueError("model_name must be one of: 'svc', 'random_forest'")

    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )

    return pipeline


def get_param_grid(model_name: str) -> List[Dict[str, Any]]:
    """Return GridSearchCV parameter grid based on the original notebook."""
    model_name = model_name.lower()

    if model_name == "svc":
        return [
            {
                "model__C": [1, 10, 100],
                "model__kernel": ["linear", "sigmoid", "poly"],
            },
            {
                "model__C": [1, 10, 100],
                "model__kernel": ["rbf"],
                "model__gamma": [0.5, 0.6, 0.7, 0.1, 0.01, 0.01],
            },
        ]

    if model_name in {"random_forest", "rf"}:
        return [
            {
                "model__criterion": ["gini", "entropy"],
                "model__n_estimators": [20, 50, 100, 150, 200, 500],
            }
        ]

    raise ValueError("model_name must be one of: 'svc', 'random_forest'")


def train_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    cv: int = CV_FOLDS,
) -> GridSearchCV:
    """Train a model using GridSearchCV."""
    pipeline = build_pipeline(model_name)
    param_grid = get_param_grid(model_name)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
    )

    grid_search.fit(X_train, y_train)
    return grid_search


def save_predictions(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> None:
    """Save test predictions to CSV."""
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(X_test)
    output_df = X_test.copy()
    output_df["actual_clicked_on_ad"] = y_test.values
    output_df["predicted_clicked_on_ad"] = predictions

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        if proba.shape[1] == 2:
            output_df["predicted_probability_clicked"] = proba[:, 1]

    output_df.to_csv(PREDICTIONS_DIR / f"{model_name}_test_predictions.csv", index=False)


def run_training_pipeline(
    model_option: str = "both",
    data_path: Path = RAW_DATA_PATH,
    test_size: float = TEST_SIZE,
    cv: int = CV_FOLDS,
    run_eda: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Run the complete training pipeline.

    model_option:
        - 'svc'
        - 'random_forest'
        - 'both' trains both and saves the best one as best_model.joblib.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    validate_data(df)

    if run_eda:
        run_basic_eda(df)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    selected_models = ["svc", "random_forest"] if model_option == "both" else [model_option]
    all_results = []

    for model_name in selected_models:
        grid_search = train_grid_search(X_train, y_train, model_name=model_name, cv=cv)
        trained_model = grid_search.best_estimator_

        model_path = MODEL_DIR / f"{model_name}_grid_model.joblib"
        joblib.dump(trained_model, model_path)

        metrics = evaluate_model(
            trained_model,
            X_test,
            y_test,
            model_name=model_name,
            metrics_dir=METRICS_DIR,
            figures_dir=FIGURES_DIR,
            extra_metadata={
                "best_cv_score": grid_search.best_score_,
                "best_params": grid_search.best_params_,
                "saved_model_path": str(model_path.relative_to(PROJECT_ROOT)),
            },
        )

        save_predictions(trained_model, X_test, y_test, model_name)
        all_results.append(metrics)

    best_result = max(all_results, key=lambda item: item["accuracy"])
    best_model_name = best_result["model_name"]
    best_model_path = MODEL_DIR / f"{best_model_name}_grid_model.joblib"
    best_model = joblib.load(best_model_path)

    joblib.dump(best_model, BEST_MODEL_PATH)

    metadata = {
        "best_model_name": best_model_name,
        "best_model_path": str(BEST_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "best_test_accuracy": best_result["accuracy"],
        "all_results": all_results,
        "random_state": RANDOM_STATE,
        "test_size": test_size,
        "cv_folds": cv,
    }

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    return best_model, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Advertising ML pipeline.")
    parser.add_argument(
        "--model",
        choices=["svc", "random_forest", "both"],
        default="both",
        help="Model to train.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=RAW_DATA_PATH,
        help="Path to raw advertising CSV file.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help="Test split size.",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=CV_FOLDS,
        help="Number of cross-validation folds.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA artifact generation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    _, metadata = run_training_pipeline(
        model_option=args.model,
        data_path=args.data_path,
        test_size=args.test_size,
        cv=args.cv,
        run_eda=not args.skip_eda,
    )

    print("Training pipeline completed successfully.")
    print(json.dumps(metadata, indent=4))
