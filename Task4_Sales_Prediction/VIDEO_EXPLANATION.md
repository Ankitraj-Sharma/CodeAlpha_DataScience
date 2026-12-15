# Video & Text Explanation — Task 4: Sales Prediction using Python

- **Video File:** [`videos/Task4_Sales_Prediction.mp4`](../videos/Task4_Sales_Prediction.mp4)
- **Source Code:** [`sales_prediction.py`](sales_prediction.py) | [`sales_prediction.ipynb`](sales_prediction.ipynb)
- **GitHub Repository:** https://github.com/Ankitraj-Sharma/CodeAlpha_DataScience

---

## Slide-by-Slide Text Explanation & Visual Guide

### Slide 1 — Overview & Objective
Forecast product `Sales` from multi-channel advertising spend (`TV`, `Radio`, `Newspaper` in `Advertising.csv`), uncover non-linear cross-channel synergies, and translate model insights into marketing budget strategy.

### Slide 2 — Exploratory Correlation Analysis (`outputs/02_channel_relationships_and_corr.png`)
- Audited 200 complete campaigns (0 nulls, 0 duplicates after dropping `Unnamed: 0`).
- Univariate Pearson correlations with `Sales`: **TV ($r = 0.7822$)**, **Radio ($r = 0.5762$)**, **Newspaper ($r = 0.2283$)**.

### Slide 3 — Synergy & Model Comparison (`outputs/03_model_comparison.png`)
- Additive Linear, Ridge, and Lasso plateau at **5-fold CV $R^2 \approx 0.870$–$0.872$** (`CV RMSE ≈ 1.67k`) because they ignore TV saturation and the **TV × Radio interaction**.
- **Degree-2 Polynomial + Ridge** captures both curvature and interaction, jumping **5-fold CV $R^2$ to 0.9780** (`CV RMSE = 0.6724k`) and beating Gradient Boosting (`0.9717`) and Random Forest (`0.9627`).
- Standardized Lasso coefficients retain `TV` (`3.7076`) and `Radio` (`2.7525`) while shrinking `Newspaper` near zero (`0.0130`).

### Slide 4 — Held-Out Test Validation (`outputs/04_actual_vs_predicted_residuals.png`)
- **Test Performance:** `R² = 0.9872` (95% bootstrap CI `[0.9767, 0.9929]`), **RMSE = 0.6353k**, **MAE = 0.5196k units**.
- Unbiased residuals centered cleanly around zero across low- to high-volume campaigns.

### Slide 5 — Synergy Surface & Budget ROI Simulation (`outputs/05_ad_synergy_and_budget_roi.png`)
- Simulating a **+\$20k spend increase** starting from the median campaign (`TV = $149.75k`, `Radio = $22.90k`, `Newspaper = $25.75k`):
  - **+\$20k Radio only:** **+3.906k units**
  - **+\$10k TV & +\$10k Radio:** **+2.472k units**
  - **+\$20k TV only:** **+0.819k units** (TV is closer to diminishing returns at median spend)
  - **+\$20k Newspaper only:** **+0.085k units**

### Slide 6 — Actionable Marketing Recommendations
1. **Eliminate/Reallocate Newspaper Waste:** Newspaper adds negligible independent lift; shift print dollars into Radio and TV.
2. **Prioritize Radio Expansion:** At median budgets, Radio delivers nearly **4.8x** the marginal sales lift of TV-only expansion.
3. **Co-Invest for Synergy:** Balanced TV + Radio campaigns unlock super-additive reach-and-frequency amplification.

---

## LinkedIn Post Template
> Wrapping up **Task 4 (Sales Prediction & Marketing ROI)** for my **@CodeAlpha** Data Science Internship!
> Using **Polynomial Regression (deg=2) + Ridge** on multi-channel ad spend, we captured **TV × Radio synergy** and improved CV $R^2$ from `0.870` to **0.978**—reaching **0.9872 test R²** (`MAE = 0.52k units`) and showing Radio expansion yields **+3.91k units** per +\$20k vs **+0.09k** for Newspaper.
>
> All 4 tasks, notebooks & videos: https://github.com/Ankitraj-Sharma/CodeAlpha_DataScience
> #CodeAlpha #DataScience #MarketingAnalytics #MachineLearning #Python
