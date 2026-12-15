# Task 3: Car Price Prediction with Machine Learning

Predicts used vehicle `Selling_Price` (Lakhs INR) from `data/car data.csv` using domain-engineered depreciation features, strict train/val/test preprocessing isolation, and cross-validated regression models.

## Data Audit & Feature Engineering
- Removed **2 exact duplicate listings** (`301 -> 299` unique vehicles; 0 missing values).
- Identified mixed vehicle inventory: **198 Four-Wheelers** and **101 Two-Wheelers** spanning 2003–2018.
- Engineered `Vehicle_Age`, `Age_Squared`, `Log_Present_Price`, `Kms_Per_Year`, `Brand`, and `Vehicle_Type`, with `StandardScaler` and `OneHotEncoder(min_frequency=5)` fit strictly on training splits.

## Model Comparison (5-Fold CV & Validation)
- `Extra Trees`: **0.8980** CV $R^2$ | **0.9446** Val $R^2$ | **1.1853** Val RMSE
- `Random Forest`: **0.8929** CV $R^2$ | **0.9244** Val $R^2$ | **1.3853** Val RMSE
- `Ridge Regression (alpha=1.0)`: **0.8798** CV $R^2$ | **0.8730** Val $R^2$ | **1.7953** Val RMSE
- `Gradient Boosting (Regularized)`: **0.8731** CV $R^2$ | **0.9201** Val $R^2$ | **1.4242** Val RMSE
- `Linear Regression`: **0.8704** CV $R^2$ | **0.8695** Val $R^2$ | **1.8196** Val RMSE
- `Decision Tree (max_depth=6)`: **0.8626** CV $R^2$ | **0.9168** Val $R^2$ | **1.4532** Val RMSE
- `Baseline (Mean)`: **-0.0067** CV $R^2$ | **-0.0098** Val $R^2$ | **5.0623** Val RMSE

## Held-Out Test Results (`Extra Trees`)
- **Test $R^2$:** `0.7943` (95% bootstrap CI: `[0.4425, 0.9044]`)
- **Test RMSE:** `2.3024` Lakhs | **Test MAE:** `1.0654` Lakhs
- **Top Drivers:** `Log_Present_Price` (0.3556), `Present_Price` (0.2523), `Vehicle_Type_Four-Wheeler` (0.1376), `Vehicle_Age` (0.0438).

## Files
- [car_price_prediction.py](car_price_prediction.py) — End-to-end training, CV comparison, and diagnostics
- [car_price_prediction.ipynb](car_price_prediction.ipynb) — Executed Jupyter notebook with narrative analysis
- [outputs/](outputs/) — EDA, model comparison, actual vs predicted/residuals, feature importance PNGs + `metrics_summary.json`

## Run
```bash
python car_price_prediction.py
```
