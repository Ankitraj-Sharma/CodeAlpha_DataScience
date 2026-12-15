# Task 2: Unemployment Analysis with Python

Analyzes unemployment rates, employment counts, and labour participation rates across India before, during, and after the COVID-19 lockdown using both official Kaggle datasets (`data/Unemployment in India.csv` and `data/Unemployment_Rate_upto_11_2020.csv`).

## Data Cleaning
- Removed **28 completely blank rows** from `Unemployment in India.csv` (`768 -> 740` valid rows, May 2019 – June 2020 across 28 states/UTs, Rural & Urban).
- Stripped leading whitespace from column headers and date strings and parsed `Date` (`dayfirst=True`).
- Audited `Unemployment_Rate_upto_11_2020.csv` (`267` clean rows, 0 nulls, Jan 2020 – Oct 2020 across 27 states/UTs and 5 macro-regions).

## Key Findings
- **COVID-19 Shock:** Mean unemployment surged from **9.51%** (Pre-COVID: May 2019 – Feb 2020) to **24.26%** during the lockdown peak (Apr – May 2020; Mann-Whitney $p = 7.44 \times 10^{-21}$).
- **Urban vs Rural Disparity:** Urban unemployment averaged **13.17%** vs Rural **10.32%** ($p = 8.50 \times 10^{-7}$). Urban peaked at **28.40%** in May 2020 (up from 10.84%), while Rural peaked earlier in April 2020 at **21.75%** (up from 8.09%).
- **Labour Participation Drop:** Mean LPR fell from **43.89%** pre-COVID to **36.82%** during lockdown, indicating substantial workforce exit beyond headline unemployment.
- **Regional Asymmetry (2020):** South jumped from **4.56%** (Jan–Mar) to **22.72%** (Apr–Jun), and East jumped from **8.66%** to **26.56%**. Largest lockdown spikes occurred in **Puducherry (+44.91 pp)**, **Jharkhand (+32.19 pp)**, **Tamil Nadu (+28.38 pp)**, and **Bihar (+24.70 pp)**; highest overall 2020 averages were **Haryana (27.48%)** and **Tripura (25.06%)**.

## Files
- [unemployment_analysis.py](unemployment_analysis.py) — Full data cleaning, hypothesis tests, and visualization script
- [unemployment_analysis.ipynb](unemployment_analysis.ipynb) — Executed Jupyter notebook with policy insights
- [outputs/](outputs/) — Timeline, COVID distribution, regional, seasonal/YoY, and state heatmap PNGs + `metrics_summary.json`

## Run
```bash
python unemployment_analysis.py
```
