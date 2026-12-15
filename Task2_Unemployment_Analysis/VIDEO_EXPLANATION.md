# Video & Text Explanation — Task 2: Unemployment Analysis with Python

- **Video File:** [`videos/Task2_Unemployment_Analysis.mp4`](../videos/Task2_Unemployment_Analysis.mp4)
- **Source Code:** [`unemployment_analysis.py`](unemployment_analysis.py) | [`unemployment_analysis.ipynb`](unemployment_analysis.ipynb)
- **GitHub Repository:** https://github.com/Ankitraj-Sharma/CodeAlpha_DataScience

---

## Slide-by-Slide Text Explanation & Visual Guide

### Slide 1 — Overview & Objective
Analyze India's unemployment rates, employment counts, and labour participation rates (LPR) before, during, and after the COVID-19 lockdown using two official datasets (`Unemployment in India.csv` and `Unemployment_Rate_upto_11_2020.csv`).

### Slide 2 — Cleaning, Timeline & Labour Participation (`outputs/01_unemployment_and_lpr_timeline.png`)
- Removed **28 completely blank separator rows** from `Unemployment in India.csv` (`768 -> 740` clean records across 28 states/UTs, May 2019–June 2020), stripped leading whitespace from headers/dates, and audited `Unemployment_Rate_upto_11_2020.csv` (`267` clean rows, Jan–Oct 2020).
- During the Mar–May 2020 national lockdown, **Urban unemployment spiked from 10.84% to 28.40%** (May 2020) and **Rural peaked at 21.75%** (April 2020, up from 8.09%).
- **Labour Participation Rate (LPR)** dropped from **43.89%** pre-COVID to **36.82%** during lockdown—showing millions exited the active workforce entirely.

### Slide 3 — Statistical Hypothesis Testing (`outputs/02_covid_impact_distributions.png`)
- **COVID-19 Shock:** Mean unemployment jumped from **9.51%** (May 2019–Feb 2020) to **24.26%** at the Apr–May 2020 lockdown peak (Mann-Whitney $p = 7.44 \times 10^{-21}$).
- **Urban vs Rural Gap:** Overall Urban mean (**13.17%**) significantly exceeded Rural mean (**10.32%**, Mann-Whitney $p = 8.50 \times 10^{-7}$).

### Slide 4 — Regional Shock Asymmetry (`outputs/03_regional_and_state_impact.png`)
- **South India** moved from the lowest pre-lockdown baseline (**4.56%**) to **22.72%** during Apr–Jun 2020 (~5x jump); **East India** surged from **8.66%** to **26.56%**.
- Steepest acute state spikes (Jan–Mar vs Apr–Jun): **Puducherry (+44.91 pp)**, **Jharkhand (+32.19 pp)**, **Tamil Nadu (+28.38 pp)**, and **Bihar (+24.70 pp)**.
- Highest structural 2020 averages: **Haryana (27.48%)** and **Tripura (25.06%)**.

### Slide 5 — Seasonal & Year-over-Year Patterns (`outputs/04_seasonal_and_yoy_patterns.png`)
- Pre-COVID 2019 remained relatively steady (Rural 7%–9%, Urban 10%–12%).
- Year-over-year May 2020 nearly tripled May 2019 levels before Unlock 1.0 (June 2020) and Q4 recovery normalized the national mean to **8.03%** by October 2020.

### Slide 6 — Economic & Social Policy Recommendations
1. **Portable Urban Wage Safety Nets:** Extend employment guarantees to informal urban workers who lacked rural MGNREGA buffers.
2. **Differentiated State Intervention:** Pair emergency liquidity/cash transfers in acute lockdown-spike states with structural job creation in high-baseline northern states.
3. **Labour Re-entry Programs:** Re-skilling and active placement initiatives to recover the 7-percentage-point contraction in Labour Participation Rate.

---

## LinkedIn Post Template
> Here is **Task 2 (Unemployment Analysis with Python)** for my **@CodeAlpha** Data Science Internship!
> Cleaned and analyzed Indian labour data (2019–2020), showing how COVID-19 pushed unemployment from **9.51% to 24.26%** ($p = 7.44 \times 10^{-21}$), drove Urban unemployment to **28.40%**, and cut Labour Participation by **7.07 pp**.
>
> Code, charts & policy notebook: https://github.com/Ankitraj-Sharma/CodeAlpha_DataScience
> #CodeAlpha #DataScience #Python #EDA #DataVisualization
