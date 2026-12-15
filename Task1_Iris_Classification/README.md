# Task 1: Iris Flower Classification

Classifies Iris flower species (`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`) from sepal and petal measurements (`data/Iris.csv`).

## Pipeline & Methodology
- **Data Cleaning:** Removed non-informative `Id` column and deduplicated 3 exact feature duplicates (`150 -> 147` unique records; 0 missing values) to prevent train/test leakage.
- **Strict Featurization Ordering:** Stratified 60 / 20 / 20 split (`87 train / 30 val / 30 test`) before fitting `StandardScaler` inside `sklearn.pipeline.Pipeline`.
- **Model Comparison (5-Fold Stratified CV & Validation):**
  - `Support Vector Machine (RBF)`: **0.9659** CV Acc, **1.0000** Val Acc
  - `Gradient Boosting`: **0.9576** CV Acc, **0.9333** Val Acc
  - `Logistic Regression`: **0.9572** CV Acc, **1.0000** Val Acc
  - `Random Forest`: **0.9572** CV Acc, **0.9667** Val Acc
  - `Decision Tree (max_depth=3)`: **0.9489** CV Acc, **1.0000** Val Acc
  - `K-Nearest Neighbors (k=5)`: **0.9482** CV Acc, **1.0000** Val Acc
  - `Baseline (Most Frequent)`: **0.3420** CV Acc, **0.3333** Val Acc

## Held-Out Test Results (`Support Vector Machine (RBF)`)
- **Test Accuracy:** `0.9667` (95% bootstrap CI: `[0.9000, 1.0000]`)
- **Macro F1:** `0.9666` | **Macro Precision:** `0.9697` | **Macro Recall:** `0.9667`
- **Most Predictive Features (Random Forest):** `PetalLengthCm` & `PetalWidthCm` dominate separation.

## Files
- [iris_classification.py](iris_classification.py) — End-to-end reproducible Python script
- [iris_classification.ipynb](iris_classification.ipynb) — Executed Jupyter notebook with narrative analysis
- [outputs/](outputs/) — Diagnostic plots and `metrics_summary.json`

## Run
```bash
python iris_classification.py
```
