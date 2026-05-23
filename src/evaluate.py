import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    metrics_dir: Path,
    figures_dir: Path,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a trained model and save metrics/figures."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "model_name": model_name,
        "accuracy": accuracy,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }

    if extra_metadata:
        metrics.update(extra_metadata)

    with open(metrics_dir / f"{model_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    with open(metrics_dir / f"{model_name}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    pd.DataFrame(cm).to_csv(metrics_dir / f"{model_name}_confusion_matrix.csv", index=False)

    display = ConfusionMatrixDisplay(confusion_matrix=cm)
    display.plot()
    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(figures_dir / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close()

    return metrics
