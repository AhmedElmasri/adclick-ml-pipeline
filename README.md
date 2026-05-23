# Advertising Click Prediction - Production ML Pipeline

## Project Overview

This project converts the original Jupyter Notebook workflow into a clean, modular, production-style machine learning pipeline.

The goal is to predict whether a user will click on an online advertisement using demographic, behavioral, and location-based features.

The original notebook used:

- `advertising.csv` as the dataset.
- One-hot encoding for `City` and `Country`.
- Feature removal for `Ad Topic Line`, `Timestamp`, and the target column.
- `GridSearchCV` with `SVC`.
- A second `GridSearchCV` example with `RandomForestClassifier`.

This project preserves the same main modeling logic while fixing the missing train/test split issue from the notebook and organizing the code into reusable Python modules.

---

## Dataset Description

The dataset is stored in:

```text
data/raw/advertising.csv
```

Main columns:

| Column | Description |
|---|---|
| Daily Time Spent on Site | Average time spent on the website |
| Age | User age |
| Area Income | Estimated income in the user's area |
| Daily Internet Usage | Average daily internet usage |
| Ad Topic Line | Advertisement text/topic line |
| City | User city |
| Male | Gender indicator, where 1 = male and 0 = female |
| Country | User country |
| Timestamp | Time of ad interaction |
| Clicked on Ad | Target variable, where 1 = clicked and 0 = did not click |

Target variable:

```text
Clicked on Ad
```

---

## Project Structure

```text
advertising_ml_pipeline_project/
│
├── data/
│   ├── raw/
│   │   └── advertising.csv
│   └── processed/
│       └── .gitkeep
│
├── notebooks/
│   └── 00-GridSearchCV.ipynb
│
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── models/
│   └── .gitkeep
│
├── outputs/
│   ├── figures/
│   │   └── .gitkeep
│   ├── metrics/
│   │   └── .gitkeep
│   └── predictions/
│       └── .gitkeep
│
├── .gitignore
├── README.md
├── requirements.txt
└── run_pipeline.py
```

---

## Installation Steps

### 1. Create a virtual environment

On Windows PowerShell:

```bash
py -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install requirements

```bash
pip install -r requirements.txt
```

---

## How to Run the Training Pipeline

From the project root, run:

```bash
python run_pipeline.py
```

This trains both models using 3-fold cross-validation by default for faster local execution:

- Support Vector Classifier using GridSearchCV
- Random Forest Classifier using GridSearchCV

The pipeline automatically selects the model with the best test accuracy and saves it as:

```text
models/best_model.joblib
```

### Train only the SVC model

```bash
python run_pipeline.py --model svc
```

### Train only the Random Forest model

```bash
python run_pipeline.py --model random_forest
```

### Match the original notebook cross-validation setting

The notebook used 10-fold cross-validation. To reproduce that setting, run:

```bash
python run_pipeline.py --cv 10
```

### Change cross-validation folds

```bash
python run_pipeline.py --cv 5
```

---

## How to Run Batch Prediction

After training the model, run:

```bash
python -m src.predict --input data/raw/advertising.csv --output outputs/predictions/batch_predictions.csv
```

The output file will contain the original input columns plus prediction columns.

---

## How to Run the Streamlit App

After training the model, run:

```bash
streamlit run src/app.py
```

The Streamlit app supports:

- Single manual prediction.
- Batch CSV upload prediction.
- Prediction probability display when supported by the trained model.

---

## Expected Outputs

After running the training pipeline, the following artifacts are created:

```text
models/
├── best_model.joblib
├── model_metadata.json
├── svc_grid_model.joblib
└── random_forest_grid_model.joblib
```

```text
outputs/metrics/
├── class_distribution.csv
├── data_summary.csv
├── missing_values.csv
├── svc_metrics.json
├── svc_classification_report.txt
├── svc_confusion_matrix.csv
├── random_forest_metrics.json
├── random_forest_classification_report.txt
└── random_forest_confusion_matrix.csv
```

```text
outputs/figures/
├── class_distribution.png
├── svc_confusion_matrix.png
└── random_forest_confusion_matrix.png
```

```text
outputs/predictions/
├── svc_test_predictions.csv
└── random_forest_test_predictions.csv
```

---

## Notes About the Notebook Conversion

The original notebook contained the following main logic:

1. Load `advertising.csv`.
2. Apply dummy encoding to `City` and `Country`.
3. Drop `Ad Topic Line`, `Timestamp`, and `Clicked on Ad` from the feature set.
4. Train `SVC` using `GridSearchCV`.
5. Train `RandomForestClassifier` using `GridSearchCV`.
6. The notebook used 10-fold cross-validation; this production version defaults to 3 folds for easier command-line execution, and supports `--cv 10` when you want the original setting.

During conversion, the following production improvements were added:

- A clear train/test split was added because the RandomForest section used `x_train`, `x_test`, `y_train`, and `y_test` without defining them.
- Preprocessing was moved into a reusable `ColumnTransformer`.
- Model training was moved into reusable functions.
- Evaluation outputs are saved automatically.
- Batch and single prediction utilities were added.
- A Streamlit application was added in `src/app.py`.
- Generated artifacts are organized under `models/` and `outputs/`.
