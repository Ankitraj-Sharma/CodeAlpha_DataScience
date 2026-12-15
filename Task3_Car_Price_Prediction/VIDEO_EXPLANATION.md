# Video & Text Explanation — Task 3: Car Price Prediction with Machine Learning

- **Video File:** [`videos/Task3_Car_Price_Prediction.mp4`](../videos/Task3_Car_Price_Prediction.mp4)
- **Source Code:** [`car_price_prediction.py`](car_price_prediction.py) | [`car_price_prediction.ipynb`](car_price_prediction.ipynb)
- **GitHub Repository:** https://github.com/Ankitraj-Sharma/CodeAlpha_DataScience

---

## Slide-by-Slide Text Explanation & Visual Guide

### Slide 1 — Overview & Objective
Predict used vehicle `Selling_Price` (Lakhs INR) from `car data.csv` using domain-engineered depreciation features, strict leak-free preprocessing, and 5-fold cross-validated regression ensembles.

### Slide 2 — Data Audit & Inventory Segmentation (`outputs/01_eda_price_distributions.png`)
- Removed **2 exact duplicate listings** (`301 -> 299` unique vehicles; 0 missing values).
- Parsed `Car_Name` to discover a mixed inventory of **198 Four-Wheelers** and **101 Two-Wheelers** (motorcycles/scooters), explaining the wide price span (`0.10L` to `35.00L`, median `3.51L`, mean `4.59L`).

### Slide 3 — Feature Engineering & Depreciation (`outputs/02_depreciation_and_retention.png`)
- Engineered `Vehicle_Age` ($2019 - \text{Year}$), `Age_Squared`, `Log_Present_Price`, `Kms_Per_Year`, grouped `Brand`, and `Vehicle_Type`.
- Value retention (`Selling_Price / Present_Price`) decays non-linearly with age, and Automatic transmissions retain higher average resale prices.

### Slide 4 — Model Benchmarking (`outputs/03_model_comparison.png`)
- Used a strict `60/20/20` split and `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(min_frequency=5)`) fit strictly inside training folds.
- Selected by 5-fold CV to avoid overfitting a small validation split:
  - **Extra Trees:** **0.8980** CV $R^2$ (`1.5167L` CV RMSE) | **0.9446** Val $R^2$ (`1.1853L` Val RMSE)
  - **Random Forest:** **0.8929** CV $R^2$ | **0.9244** Val $R^2$
  - **Ridge Regression:** **0.8798** CV $R^2$ | **0.8730** Val $R^2$
  - **Baseline (Mean):** `-0.0067` CV $R^2$ | `5.0623L` Val RMSE

### Slide 5 — Held-Out Test Diagnostics & Key Drivers (`outputs/04_actual_vs_predicted_residuals.png` & `outputs/05_feature_importance.png`)
- **Test Performance:** `R² = 0.7943`, `MAE = 1.0654 Lakhs`, `RMSE = 2.3024 Lakhs`.
- Residuals are tight across mass-market cars and two-wheelers, while sparse luxury SUVs (`>20L`, e.g., Toyota Fortuner / Land Cruiser) drive upper-tail error variance.
- Top drivers: `Log_Present_Price` (35.6%), `Present_Price` (25.2%), `Vehicle_Type_Four-Wheeler` (13.8%), `Vehicle_Age` (4.4%).

### Slide 6 — Key Takeaways
- Separating 2-wheelers from 4-wheelers and modeling log showroom price dramatically improved generalization across vehicle tiers.

---

## LinkedIn Post Template
> Presenting **Task 3 (Used Car Price Prediction with ML)** for my **@CodeAlpha** Data Science Internship!
> Engineered depreciation & segment features (`Vehicle_Age`, `Log_Present_Price`, `Brand`, `Vehicle_Type`) inside a leak-free `ColumnTransformer` pipeline—reaching **0.8980 5-fold CV R²** (**0.9446 val R²**) and **1.07L test MAE** with **Extra Trees**.
>
> Code, notebook & residual diagnostics: https://github.com/Ankitraj-Sharma/CodeAlpha_DataScience
> #CodeAlpha #MachineLearning #DataScience #Regression #Python
