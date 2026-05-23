import pandas as pd
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, METRICS_DIR, TARGET_COLUMN


def run_basic_eda(df: pd.DataFrame) -> None:
    """
    Save simple EDA outputs for reproducibility.

    The original notebook did not contain detailed EDA, so this function keeps
    EDA lightweight and focused on useful production artifacts.
    """
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df.describe(include="all").transpose().to_csv(METRICS_DIR / "data_summary.csv")
    df.isna().sum().rename("missing_values").to_csv(METRICS_DIR / "missing_values.csv")
    df[TARGET_COLUMN].value_counts().rename("count").to_csv(
        METRICS_DIR / "class_distribution.csv"
    )

    ax = df[TARGET_COLUMN].value_counts().sort_index().plot(kind="bar")
    ax.set_title("Class Distribution")
    ax.set_xlabel(TARGET_COLUMN)
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close()
