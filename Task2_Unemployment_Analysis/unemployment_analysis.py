"""
CodeAlpha Data Science Internship - Task 2: Unemployment Analysis with Python
=============================================================================
Analyzes unemployment rate, employed count, and labour participation rate across
Indian states/regions using both official Kaggle CSV files:
  1. Unemployment in India.csv (May 2019 - June 2020, Rural vs Urban)
  2. Unemployment_Rate_upto_11_2020.csv (Jan 2020 - Oct 2020, Macro-Regions & Geo)

Investigates COVID-19 lockdown shock, seasonal/monthly trends, Urban-Rural gaps,
statistical significance, and economic/social policy implications.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

AREA_FILE = DATA_DIR / "Unemployment in India.csv"
MACRO_FILE = DATA_DIR / "Unemployment_Rate_upto_11_2020.csv"


def load_and_clean() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Clean column whitespace, drop blank separator rows, parse dates, and audit datasets."""
    raw_area = pd.read_csv(AREA_FILE)
    blank_rows = int(raw_area.isnull().all(axis=1).sum())
    df_area = raw_area.dropna(how="all").copy()
    df_area.columns = df_area.columns.str.strip()
    for col in ["Region", "Date", "Frequency", "Area"]:
        df_area[col] = df_area[col].astype(str).str.strip()
    df_area["Date"] = pd.to_datetime(df_area["Date"], dayfirst=True)
    df_area = df_area.rename(columns={
        "Estimated Unemployment Rate (%)": "Unemployment_Rate",
        "Estimated Employed": "Employed",
        "Estimated Labour Participation Rate (%)": "LPR",
    })
    df_area["YearMonth"] = df_area["Date"].dt.to_period("M")
    df_area["Month"] = df_area["Date"].dt.month
    df_area["MonthName"] = df_area["Date"].dt.strftime("%b")
    df_area["Covid_Phase"] = np.where(
        df_area["Date"] < pd.Timestamp("2020-03-01"),
        "Pre-COVID (May 2019-Feb 2020)",
        np.where(
            df_area["Date"] <= pd.Timestamp("2020-05-31"),
            "Lockdown Shock (Mar-May 2020)",
            "Unlock/Recovery (Jun 2020)",
        ),
    )

    raw_macro = pd.read_csv(MACRO_FILE)
    df_macro = raw_macro.copy()
    df_macro.columns = df_macro.columns.str.strip()
    for col in ["Region", "Date", "Frequency", "Region.1"]:
        df_macro[col] = df_macro[col].astype(str).str.strip()
    df_macro["Date"] = pd.to_datetime(df_macro["Date"], dayfirst=True)
    df_macro = df_macro.rename(columns={
        "Region": "State",
        "Region.1": "Macro_Region",
        "Estimated Unemployment Rate (%)": "Unemployment_Rate",
        "Estimated Employed": "Employed",
        "Estimated Labour Participation Rate (%)": "LPR",
    })
    df_macro["Covid_Phase"] = pd.cut(
        df_macro["Date"],
        bins=[pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-31"), pd.Timestamp("2020-06-30"), pd.Timestamp("2020-12-31")],
        labels=["Pre-Lockdown (Jan-Mar)", "Lockdown Shock (Apr-Jun)", "Recovery (Jul-Oct)"],
    )

    audit = {
        "area_dataset": {
            "raw_rows": int(len(raw_area)),
            "blank_rows_dropped": blank_rows,
            "clean_rows": int(len(df_area)),
            "nulls_after_clean": df_area.isnull().sum().to_dict(),
            "date_range": [str(df_area["Date"].min().date()), str(df_area["Date"].max().date())],
            "unique_states": int(df_area["Region"].nunique()),
            "area_counts": df_area["Area"].value_counts().to_dict(),
        },
        "macro_dataset": {
            "raw_rows": int(len(raw_macro)),
            "clean_rows": int(len(df_macro)),
            "nulls_after_clean": df_macro.isnull().sum().to_dict(),
            "date_range": [str(df_macro["Date"].min().date()), str(df_macro["Date"].max().date())],
            "unique_states": int(df_macro["State"].nunique()),
            "macro_region_counts": df_macro["Macro_Region"].value_counts().to_dict(),
        },
    }
    return df_area, df_macro, audit


def analyze_and_visualize(df_area: pd.DataFrame, df_macro: pd.DataFrame, out_dir: Path) -> dict:
    """Create visualizations and compute statistical comparisons and policy insights."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. National Monthly Trend: Rural vs Urban + Lockdown Shaded Window + LPR
    monthly_area = (
        df_area.groupby(["Date", "Area"])[["Unemployment_Rate", "LPR"]]
        .mean()
        .reset_index()
    )
    monthly_macro = (
        df_macro.groupby("Date")[["Unemployment_Rate", "LPR"]]
        .mean()
        .reset_index()
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), sharex=False)
    for area, color, marker in [("Urban", "#d62728", "o"), ("Rural", "#1f77b4", "s")]:
        sub = monthly_area[monthly_area["Area"] == area].sort_values("Date")
        ax1.plot(sub["Date"], sub["Unemployment_Rate"], marker=marker, linewidth=2.3, label=f"{area} (Area Dataset)", color=color)

    ax1.plot(monthly_macro["Date"], monthly_macro["Unemployment_Rate"], marker="^", linestyle="--",
             linewidth=2.0, color="#2ca02c", label="Overall State Mean (2020 Dataset)")
    ax1.axvspan(pd.Timestamp("2020-03-24"), pd.Timestamp("2020-05-31"), color="gray", alpha=0.18, label="National Lockdown Window")
    ax1.set_title("India Unemployment Rate Trend: Pre-COVID Baseline, Lockdown Spike & Recovery", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Unemployment Rate (%)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    for area, color, marker in [("Urban", "#d62728", "o"), ("Rural", "#1f77b4", "s")]:
        sub = monthly_area[monthly_area["Area"] == area].sort_values("Date")
        ax2.plot(sub["Date"], sub["LPR"], marker=marker, linewidth=2.1, label=f"{area} LPR (%)", color=color)
    ax2.axvspan(pd.Timestamp("2020-03-24"), pd.Timestamp("2020-05-31"), color="gray", alpha=0.18)
    ax2.set_title("Labour Participation Rate (LPR %) — Workforce Withdrawal During Lockdown", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Labour Participation Rate (%)")
    ax2.set_xlabel("Date")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    fig.tight_layout()
    fig.savefig(out_dir / "01_unemployment_and_lpr_timeline.png", dpi=150)
    plt.close(fig)

    # 2. Distribution & Outlier Inspection + Pre-COVID vs COVID Lockdown Statistical Comparison
    pre_vals = df_area[df_area["Date"] < pd.Timestamp("2020-03-01")]["Unemployment_Rate"]
    shock_vals = df_area[(df_area["Date"] >= pd.Timestamp("2020-04-01")) & (df_area["Date"] <= pd.Timestamp("2020-05-31"))]["Unemployment_Rate"]
    urban_vals = df_area[df_area["Area"] == "Urban"]["Unemployment_Rate"]
    rural_vals = df_area[df_area["Area"] == "Rural"]["Unemployment_Rate"]

    u_stat_covid, p_val_covid = stats.mannwhitneyu(pre_vals, shock_vals, alternative="two-sided")
    u_stat_area, p_val_area = stats.mannwhitneyu(urban_vals, rural_vals, alternative="two-sided")

    fig, (ax_box, ax_hist) = plt.subplots(1, 2, figsize=(14, 5.5))
    bp = ax_box.boxplot(
        [pre_vals.values, shock_vals.values, rural_vals.values, urban_vals.values],
        tick_labels=["Pre-COVID\n(May'19-Feb'20)", "Lockdown Peak\n(Apr-May'20)", "Rural\n(All Months)", "Urban\n(All Months)"],
        patch_artist=True,
    )
    box_colors = ["#4c72b0", "#c44e52", "#55a868", "#dd8452"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax_box.set_title("Unemployment Rate Distributions & Outliers by Regime/Area", fontsize=12, fontweight="bold")
    ax_box.set_ylabel("Unemployment Rate (%)")
    ax_box.grid(axis="y", alpha=0.25)

    ax_hist.hist(pre_vals, bins=20, alpha=0.6, label=f"Pre-COVID (Mean={pre_vals.mean():.2f}%)", color="#4c72b0", density=True)
    ax_hist.hist(shock_vals, bins=20, alpha=0.6, label=f"Lockdown Peak (Mean={shock_vals.mean():.2f}%)", color="#c44e52", density=True)
    ax_hist.set_title(f"Pre-COVID vs Lockdown Peak Density (Mann-Whitney p={p_val_covid:.2e})", fontsize=12, fontweight="bold")
    ax_hist.set_xlabel("Unemployment Rate (%)")
    ax_hist.set_ylabel("Density")
    ax_hist.legend()
    ax_hist.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "02_covid_impact_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Macro-Region Shock Asymmetry & State Heatmap (2020 Dataset)
    macro_phase = (
        df_macro.groupby(["Macro_Region", "Covid_Phase"], observed=False)["Unemployment_Rate"]
        .mean()
        .unstack()
    )
    fig, (ax_reg, ax_top) = plt.subplots(1, 2, figsize=(15, 6))
    macro_phase.plot(kind="bar", ax=ax_reg, color=["#4c72b0", "#c44e52", "#55a868"])
    ax_reg.set_title("Macro-Region Unemployment Across 2020 COVID Phases", fontsize=12, fontweight="bold")
    ax_reg.set_ylabel("Mean Unemployment Rate (%)")
    ax_reg.set_xlabel("Macro Region")
    ax_reg.tick_params(axis="x", rotation=20)
    ax_reg.grid(axis="y", alpha=0.25)
    ax_reg.legend(title="Phase")

    state_shock = (
        df_macro.groupby(["State", "Covid_Phase"], observed=False)["Unemployment_Rate"]
        .mean()
        .unstack()
    )
    state_shock["Shock_Delta"] = state_shock["Lockdown Shock (Apr-Jun)"] - state_shock["Pre-Lockdown (Jan-Mar)"]
    top_states = state_shock.sort_values("Lockdown Shock (Apr-Jun)", ascending=True).tail(12)
    y_pos = np.arange(len(top_states))
    ax_top.barh(y_pos - 0.18, top_states["Pre-Lockdown (Jan-Mar)"], height=0.36, label="Pre-Lockdown (Jan-Mar)", color="#4c72b0")
    ax_top.barh(y_pos + 0.18, top_states["Lockdown Shock (Apr-Jun)"], height=0.36, label="Lockdown Shock (Apr-Jun)", color="#c44e52")
    ax_top.set_yticks(y_pos)
    ax_top.set_yticklabels(top_states.index)
    ax_top.set_xlabel("Mean Unemployment Rate (%)")
    ax_top.set_title("Top 12 Hardest-Hit States During Lockdown (Apr-Jun 2020)", fontsize=12, fontweight="bold")
    ax_top.legend()
    ax_top.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "03_regional_and_state_impact.png", dpi=150)
    plt.close(fig)

    # 4. Seasonal / Pre-COVID Monthly Pattern (May 2019 - Feb 2020) vs YoY May-Jun Comparison
    pre_df = df_area[df_area["Date"] < pd.Timestamp("2020-03-01")].copy()
    pre_monthly = pre_df.groupby(["Date", "Area"])["Unemployment_Rate"].mean().unstack()

    may_jun = df_area[df_area["Month"].isin([5, 6])].copy()
    may_jun["Year"] = may_jun["Date"].dt.year
    yoy = may_jun.groupby(["MonthName", "Year"])["Unemployment_Rate"].mean().unstack()

    fig, (ax_pre, ax_yoy) = plt.subplots(1, 2, figsize=(14, 5.2))
    ax_pre.plot(pre_monthly.index, pre_monthly["Urban"], marker="o", label="Urban (Pre-COVID)", color="#d62728")
    ax_pre.plot(pre_monthly.index, pre_monthly["Rural"], marker="s", label="Rural (Pre-COVID)", color="#1f77b4")
    ax_pre.set_title("Pre-COVID Seasonal Baseline (May 2019 - Feb 2020)", fontsize=12, fontweight="bold")
    ax_pre.set_ylabel("Unemployment Rate (%)")
    ax_pre.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax_pre.tick_params(axis="x", rotation=25)
    ax_pre.grid(alpha=0.25)
    ax_pre.legend()

    yoy.loc[["May", "Jun"]].plot(kind="bar", ax=ax_yoy, color=["#4c72b0", "#c44e52"])
    ax_yoy.set_title("Year-over-Year Comparison: May & June (2019 vs 2020)", fontsize=12, fontweight="bold")
    ax_yoy.set_ylabel("Mean Unemployment Rate (%)")
    ax_yoy.set_xlabel("Month")
    ax_yoy.tick_params(axis="x", rotation=0)
    ax_yoy.grid(axis="y", alpha=0.25)
    ax_yoy.legend(title="Year")

    fig.tight_layout()
    fig.savefig(out_dir / "04_seasonal_and_yoy_patterns.png", dpi=150)
    plt.close(fig)

    # 5. State x Month Heatmap (2020 Dataset)
    pivot_hm = df_macro.pivot_table(index="State", columns="Date", values="Unemployment_Rate", aggfunc="mean")
    pivot_hm = pivot_hm.loc[pivot_hm.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(13, 9))
    im = ax.imshow(pivot_hm.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(pivot_hm.index)))
    ax.set_yticklabels(pivot_hm.index, fontsize=9)
    ax.set_xticks(range(len(pivot_hm.columns)))
    ax.set_xticklabels([d.strftime("%b %Y") for d in pivot_hm.columns], rotation=30, ha="right")
    ax.set_title("State-by-Month Unemployment Rate Heatmap (Jan 2020 - Oct 2020)", fontsize=13, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Unemployment Rate (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "05_state_month_heatmap_2020.png", dpi=150)
    plt.close(fig)

    # Compute key metrics for JSON summary
    urban_pre = df_area[(df_area["Area"] == "Urban") & (df_area["Date"] < pd.Timestamp("2020-03-01"))]["Unemployment_Rate"].mean()
    rural_pre = df_area[(df_area["Area"] == "Rural") & (df_area["Date"] < pd.Timestamp("2020-03-01"))]["Unemployment_Rate"].mean()
    urban_peak = df_area[(df_area["Area"] == "Urban") & (df_area["Date"] == pd.Timestamp("2020-05-31"))]["Unemployment_Rate"].mean()
    rural_peak = df_area[(df_area["Area"] == "Rural") & (df_area["Date"] == pd.Timestamp("2020-04-30"))]["Unemployment_Rate"].mean()

    lpr_pre = df_area[df_area["Date"] < pd.Timestamp("2020-03-01")]["LPR"].mean()
    lpr_shock = df_area[(df_area["Date"] >= pd.Timestamp("2020-04-01")) & (df_area["Date"] <= pd.Timestamp("2020-05-31"))]["LPR"].mean()

    top5_overall = (
        df_macro.groupby("State")["Unemployment_Rate"].mean().sort_values(ascending=False).head(5).round(2).to_dict()
    )
    top5_shock_spike = (
        state_shock["Shock_Delta"].sort_values(ascending=False).head(5).round(2).to_dict()
    )

    return {
        "pre_covid_mean_unemployment_pct": round(float(pre_vals.mean()), 2),
        "lockdown_peak_mean_unemployment_pct": round(float(shock_vals.mean()), 2),
        "mannwhitney_covid_p_value": float(p_val_covid),
        "urban_mean_pct": round(float(urban_vals.mean()), 2),
        "rural_mean_pct": round(float(rural_vals.mean()), 2),
        "mannwhitney_urban_rural_p_value": float(p_val_area),
        "urban_pre_covid_mean_pct": round(float(urban_pre), 2),
        "urban_may_2020_peak_pct": round(float(urban_peak), 2),
        "rural_pre_covid_mean_pct": round(float(rural_pre), 2),
        "rural_apr_2020_peak_pct": round(float(rural_peak), 2),
        "lpr_pre_covid_mean_pct": round(float(lpr_pre), 2),
        "lpr_lockdown_mean_pct": round(float(lpr_shock), 2),
        "macro_region_by_phase": macro_phase.round(2).to_dict(),
        "top5_highest_avg_unemployment_states_2020": top5_overall,
        "top5_largest_lockdown_spike_states_pp": top5_shock_spike,
        "monthly_national_mean_2020": {
            str(row["Date"].date()): round(float(row["Unemployment_Rate"]), 2)
            for _, row in monthly_macro.iterrows()
        },
    }


def main() -> None:
    df_area, df_macro, audit = load_and_clean()
    findings = analyze_and_visualize(df_area, df_macro, OUTPUT_DIR)

    summary = {"data_audit": audit, "findings": findings}
    with open(OUTPUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== TASK 2: UNEMPLOYMENT ANALYSIS WITH PYTHON ===")
    print("Data Audit:", json.dumps(audit, indent=2))
    print("\nKey Findings:", json.dumps(findings, indent=2))


if __name__ == "__main__":
    main()
