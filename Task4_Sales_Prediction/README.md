# Task 4: Sales Prediction using Python

Predicts product `Sales` from multi-channel advertising spend (`TV`, `Radio`, `Newspaper` in `data/Advertising.csv`), analyzes channel synergy and saturation, and delivers actionable marketing budget recommendations.

## Data Audit & Correlation
- **200 complete records**, 0 missing values, 0 duplicates (after dropping `Unnamed: 0`).
- Univariate Pearson correlations with `Sales`: `TV` ($r = 0.7822$), `Radio` ($r = 0.5762$), `Newspaper` ($r = 0.2283$).

## Model Comparison (5-Fold CV & Validation)
- `Polynomial Regression (deg=2 + Ridge)`: **0.9780** CV $R^2$ | **0.9799** Val $R^2$ | **0.6088** Val RMSE
- `Gradient Boosting`: **0.9717** CV $R^2$ | **0.9790** Val $R^2$ | **0.6229** Val RMSE
- `Random Forest`: **0.9627** CV $R^2$ | **0.9778** Val $R^2$ | **0.6405** Val RMSE
- `Lasso Regression (CV)`: **0.8715** CV $R^2$ | **0.8140** Val $R^2$ | **1.8524** Val RMSE
- `Linear Regression`: **0.8703** CV $R^2$ | **0.8088** Val $R^2$ | **1.8779** Val RMSE
- `Baseline (Mean)`: **-0.0991** CV $R^2$ | **-0.0969** Val $R^2$ | **4.4982** Val RMSE

## Held-Out Test Results & Marketing Insights
- **Test $R^2$:** `0.9872` (95% CI: `[0.9767, 0.9929]`) | **Test RMSE:** `0.6353` | **Test MAE:** `0.5196`
- **Feature Selection (Standardized Lasso):** `TV` (`3.7076`), `Radio` (`2.7525`), `Newspaper` (`0.0130` — near-zero independent impact).
- **Simulated +\$20k Spend Lift from Median Baseline:**
  - `+$20k Radio only`: **+3.906k** units
  - `+$10k TV & +$10k Radio`: **+2.472k** units
  - `+$20k TV only`: **+0.819k** units
  - `+$20k Newspaper only`: **+0.085k** units

## Files
- [sales_prediction.py](sales_prediction.py) — Full modeling, channel ROI simulation, and plot generation
- [sales_prediction.ipynb](sales_prediction.ipynb) — Executed Jupyter notebook with business recommendations
- [outputs/](outputs/) — EDA, correlation, model comparison, residuals, and TV × Radio synergy charts + `metrics_summary.json`

## Run
```bash
python sales_prediction.py
```
