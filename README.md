# CodeAlpha Data Science Internship — Complete Task Portfolio

This repository contains all four completed **Data Science** internship tasks for **CodeAlpha**, implemented in Python with reproducible scripts, executed Jupyter notebooks (`.ipynb`), cleaned official Kaggle datasets, diagnostic visualizations, and structured metrics summaries.

## Tasks Summary

| Task | Directory | Problem Type | Best / Key Result | Files |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1: Iris Flower Classification** | [`Task1_Iris_Classification/`](Task1_Iris_Classification/) | Multi-class Classification | **SVM (RBF)**: Test Acc `96.67%`, Macro F1 `0.9666` (5-Fold CV `0.9659`) | [Script](Task1_Iris_Classification/iris_classification.py) · [Notebook](Task1_Iris_Classification/iris_classification.ipynb) · [Video](videos/Task1_Iris_Classification.mp4) · [Text](Task1_Iris_Classification/VIDEO_EXPLANATION.md) |
| **Task 2: Unemployment Analysis** | [`Task2_Unemployment_Analysis/`](Task2_Unemployment_Analysis/) | EDA & Policy Insights | COVID lockdown peak **24.26%** vs **9.51%** pre-COVID ($p = 7.44 \times 10^{-21}$); Urban peak **28.40%** | [Script](Task2_Unemployment_Analysis/unemployment_analysis.py) · [Notebook](Task2_Unemployment_Analysis/unemployment_analysis.ipynb) · [Video](videos/Task2_Unemployment_Analysis.mp4) · [Text](Task2_Unemployment_Analysis/VIDEO_EXPLANATION.md) |
| **Task 3: Car Price Prediction** | [`Task3_Car_Price_Prediction/`](Task3_Car_Price_Prediction/) | Tabular Regression | **Extra Trees**: 5-Fold CV $R^2 = 0.8980$, Test $R^2 = 0.7943$, Test MAE `1.0654L` | [Script](Task3_Car_Price_Prediction/car_price_prediction.py) · [Notebook](Task3_Car_Price_Prediction/car_price_prediction.ipynb) · [Video](videos/Task3_Car_Price_Prediction.mp4) · [Text](Task3_Car_Price_Prediction/VIDEO_EXPLANATION.md) |
| **Task 4: Sales Prediction** | [`Task4_Sales_Prediction/`](Task4_Sales_Prediction/) | Marketing Regression & ROI | **Polynomial (deg=2) + Ridge**: Test $R^2 = 0.9872$, Test RMSE `0.6353k`, CV $R^2 = 0.9780$ | [Script](Task4_Sales_Prediction/sales_prediction.py) · [Notebook](Task4_Sales_Prediction/sales_prediction.ipynb) · [Video](videos/Task4_Sales_Prediction.mp4) · [Text](Task4_Sales_Prediction/VIDEO_EXPLANATION.md) |

## Repository Structure

```text
CodeAlpha_DataScience/
├── README.md
├── requirements.txt
├── .gitignore
├── Task1_Iris_Classification/
│   ├── data/Iris.csv
│   ├── outputs/
│   ├── iris_classification.py
│   ├── iris_classification.ipynb
│   └── README.md
├── Task2_Unemployment_Analysis/
│   ├── data/
│   │   ├── Unemployment in India.csv
│   │   └── Unemployment_Rate_upto_11_2020.csv
│   ├── outputs/
│   ├── unemployment_analysis.py
│   ├── unemployment_analysis.ipynb
│   └── README.md
├── Task3_Car_Price_Prediction/
│   ├── data/car data.csv
│   ├── outputs/
│   ├── car_price_prediction.py
│   ├── car_price_prediction.ipynb
│   └── README.md
└── Task4_Sales_Prediction/
    ├── data/Advertising.csv
    ├── outputs/
    ├── sales_prediction.py
    ├── sales_prediction.ipynb
    └── README.md
```

## Setup & Execution

```bash
pip install -r requirements.txt

python Task1_Iris_Classification/iris_classification.py
python Task2_Unemployment_Analysis/unemployment_analysis.py
python Task3_Car_Price_Prediction/car_price_prediction.py
python Task4_Sales_Prediction/sales_prediction.py
```

## Engineering & ML Best Practices Applied
- **Leakage Prevention:** Removed duplicates prior to splitting and wrapped all scalers/encoders (`StandardScaler`, `OneHotEncoder`, `PolynomialFeatures`) inside `sklearn.pipeline.Pipeline` fit strictly on training folds.
- **Rigorous Benchmarking:** Compared every task's models against a naive `DummyClassifier` / `DummyRegressor` baseline, linear baselines, and regularized tree/ensemble models using 5-fold cross-validation and held-out test sets with 95% bootstrap confidence intervals.
- **Reproducibility:** Fixed `RANDOM_STATE = 42` across splits, cross-validation, models, and bootstrap resampling.
