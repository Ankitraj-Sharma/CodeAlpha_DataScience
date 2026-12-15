"""
CodeAlpha Data Science Internship - Task 4: Sales Prediction using Python
=========================================================================
Predicts product Sales from multi-channel advertising spend (TV, Radio, Newspaper),
analyzes diminishing returns and cross-channel synergy (TV * Radio), performs feature
selection, compares linear/regularized/non-linear models, and delivers actionable
marketing budget insights.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Advertising.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RANDOM_STATE = 42

CHANNELS = ["TV", "Radio", "Newspaper"]
TARGET_COL = "Sales"


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load Advertising.csv, drop index column, audit nulls/duplicates/outliers."""
    raw_df = pd.read_csv(csv_path)
    df = raw_df.drop(columns=["Unnamed: 0"]).copy()
    null_counts = df.isnull().sum().to_dict()
    dup_count = int(df.duplicated().sum())

    # IQR outlier counts per column
    iqr_outliers = {}
    for col in CHANNELS + [TARGET_COL]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        iqr_outliers[col] = n_out

    audit = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(df)),
        "null_counts": null_counts,
        "duplicates": dup_count,
        "iqr_outliers": iqr_outliers,
        "summary_stats": df.describe().round(3).to_dict(),
    }
    return df, audit


def create_eda_visualizations(df: pd.DataFrame, out_dir: Path) -> dict:
    """Plot distributions, channel vs Sales relationships, and correlation heatmap."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Channel Distributions & Outliers (Histograms + Boxplots)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    cols = CHANNELS + [TARGET_COL]
    for idx, (col, c) in enumerate(zip(cols, colors)):
        axes[0, idx].hist(df[col], bins=18, color=c, alpha=0.8, edgecolor="white")
        axes[0, idx].set_title(f"{col} Distribution", fontsize=11, fontweight="bold")
        axes[0, idx].set_xlabel(col)
        axes[0, idx].set_ylabel("Count")
        axes[0, idx].grid(alpha=0.25)

        bp = axes[1, idx].boxplot(df[col].values, tick_labels=[col], patch_artist=True)
        bp["boxes"][0].set_facecolor(c)
        bp["boxes"][0].set_alpha(0.65)
        axes[1, idx].set_title(f"{col} Boxplot", fontsize=11, fontweight="bold")
        axes[1, idx].grid(axis="y", alpha=0.25)

    fig.suptitle("Advertising Dataset: Feature & Sales Distributions", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "01_eda_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Scatter vs Sales + Correlation Heatmap
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
    pearson_stats = {}
    for idx, (ch, c) in enumerate(zip(CHANNELS, colors[:3])):
        r, p = stats.pearsonr(df[ch], df[TARGET_COL])
        pearson_stats[ch] = {"pearson_r": round(float(r), 4), "p_value": float(p)}
        ax = axes[idx]
        ax.scatter(df[ch], df[TARGET_COL], color=c, alpha=0.75, edgecolors="black", linewidth=0.35)
        m, b = np.polyfit(df[ch], df[TARGET_COL], 1)
        x_line = np.linspace(df[ch].min(), df[ch].max(), 100)
        ax.plot(x_line, m * x_line + b, "r--", linewidth=1.6)
        ax.set_title(f"{ch} vs Sales (r={r:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"{ch} Spend ($k)")
        ax.set_ylabel("Sales (k units)")
        ax.grid(alpha=0.25)

    ax_hm = axes[3]
    corr = df.corr()
    im = ax_hm.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax_hm.set_xticks(range(len(cols)))
    ax_hm.set_yticks(range(len(cols)))
    ax_hm.set_xticklabels(cols, rotation=25, ha="right")
    ax_hm.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax_hm.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > 0.6 else "black", fontweight="bold")
    ax_hm.set_title("Correlation Matrix", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "02_channel_relationships_and_corr.png", dpi=150)
    plt.close(fig)

    return pearson_stats


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    rmses, r2s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rmses.append(np.sqrt(mean_squared_error(y_true[idx], y_pred[idx])))
        r2s.append(r2_score(y_true[idx], y_pred[idx]))
    return {
        "rmse_95ci": [round(float(np.percentile(rmses, 2.5)), 4), round(float(np.percentile(rmses, 97.5)), 4)],
        "r2_95ci": [round(float(np.percentile(r2s, 2.5)), 4), round(float(np.percentile(r2s, 97.5)), 4)],
    }


def build_models() -> dict[str, Pipeline]:
    """Candidate models comparing linear additive vs interaction/polynomial vs tree ensembles."""
    return {
        "Baseline (Mean)": Pipeline([("reg", DummyRegressor(strategy="mean"))]),
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        "Ridge Regression (CV)": Pipeline([("scaler", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(-3, 2, 30)))]),
        "Lasso Regression (CV)": Pipeline([("scaler", StandardScaler()), ("reg", LassoCV(cv=5, random_state=RANDOM_STATE))]),
        "Polynomial Regression (deg=2 + Ridge)": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", RidgeCV(alphas=np.logspace(-3, 2, 30))),
        ]),
        "Random Forest": Pipeline([
            ("reg", RandomForestRegressor(n_estimators=250, max_depth=8, min_samples_leaf=2, random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("reg", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, subsample=0.85, random_state=RANDOM_STATE)),
        ]),
    }


def train_and_evaluate(df: pd.DataFrame, out_dir: Path) -> dict:
    """Split strictly before scaling, compare models, evaluate test set & channel impact."""
    X = df[CHANNELS]
    y = df[TARGET_COL].values

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    rows = []

    for name, pipe in models.items():
        cv_r2 = cross_val_score(pipe, X_trainval, y_trainval, cv=cv, scoring="r2")
        cv_rmse = -cross_val_score(pipe, X_trainval, y_trainval, cv=cv, scoring="neg_root_mean_squared_error")

        pipe.fit(X_train, y_train)
        tr_m = eval_metrics(y_train, pipe.predict(X_train))
        va_m = eval_metrics(y_val, pipe.predict(X_val))
        rows.append({
            "model": name,
            "train_r2": tr_m["r2"],
            "val_r2": va_m["r2"],
            "val_rmse": va_m["rmse"],
            "val_mae": va_m["mae"],
            "cv_mean_r2": round(float(cv_r2.mean()), 4),
            "cv_mean_rmse": round(float(cv_rmse.mean()), 4),
        })

    results_df = pd.DataFrame(rows).sort_values(by=["cv_mean_r2", "val_r2"], ascending=False)
    best_name = results_df[results_df["model"] != "Baseline (Mean)"].iloc[0]["model"]

    # Refit selected model on Train+Val and evaluate on held-out Test set
    best_pipe = build_models()[best_name]
    best_pipe.fit(X_trainval, y_trainval)
    test_pred = best_pipe.predict(X_test)
    test_m = eval_metrics(y_test, test_pred)
    test_ci = bootstrap_ci(y_test, test_pred)

    # Also fit standardized Linear & Lasso on TrainVal to inspect feature selection / standardized coefficients
    lin_pipe = build_models()["Linear Regression"].fit(X_trainval, y_trainval)
    lasso_pipe = build_models()["Lasso Regression (CV)"].fit(X_trainval, y_trainval)
    std_coefs = {
        "linear_standardized_coef": {c: round(float(v), 4) for c, v in zip(CHANNELS, lin_pipe.named_steps["reg"].coef_)},
        "lasso_standardized_coef": {c: round(float(v), 4) for c, v in zip(CHANNELS, lasso_pipe.named_steps["reg"].coef_)},
    }

    # Plot 3: Model Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    p_r2 = results_df.sort_values("cv_mean_r2", ascending=True)
    ax1.barh(p_r2["model"], p_r2["cv_mean_r2"], color="#4c72b0", alpha=0.88)
    ax1.set_title("5-Fold CV R² Score by Model", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Mean CV R² (Higher is Better)")
    ax1.set_xlim(min(-0.05, p_r2["cv_mean_r2"].min() - 0.05), 1.05)
    ax1.grid(axis="x", alpha=0.25)

    p_rmse = results_df.sort_values("cv_mean_rmse", ascending=False)
    ax2.barh(p_rmse["model"], p_rmse["cv_mean_rmse"], color="#c44e52", alpha=0.88)
    ax2.set_title("5-Fold CV RMSE by Model (k units)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Mean CV RMSE (Lower is Better)")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "03_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 4: Actual vs Predicted & Residuals (Test Set)
    residuals = y_test - test_pred
    fig, (ax_avp, ax_res) = plt.subplots(1, 2, figsize=(14, 5.2))
    ax_avp.scatter(y_test, test_pred, color="#1f77b4", alpha=0.85, edgecolors="black", linewidth=0.4)
    lims = [0, max(y_test.max(), test_pred.max()) * 1.05]
    ax_avp.plot(lims, lims, "r--", linewidth=1.8, label="Perfect Prediction (y=x)")
    ax_avp.set_title(f"{best_name}: Test Actual vs Predicted (R²={test_m['r2']:.4f})", fontsize=11, fontweight="bold")
    ax_avp.set_xlabel("Actual Sales (k units)")
    ax_avp.set_ylabel("Predicted Sales (k units)")
    ax_avp.legend()
    ax_avp.grid(alpha=0.25)

    ax_res.scatter(test_pred, residuals, color="#ff7f0e", alpha=0.85, edgecolors="black", linewidth=0.4)
    ax_res.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax_res.set_title("Held-Out Test Residual Plot", fontsize=11, fontweight="bold")
    ax_res.set_xlabel("Predicted Sales (k units)")
    ax_res.set_ylabel("Residual (Actual - Predicted)")
    ax_res.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "04_actual_vs_predicted_residuals.png", dpi=150)
    plt.close(fig)

    # Plot 5: Advertising Channel Sensitivity & TV x Radio Synergy Contour + Marginal ROI Simulation
    fig, (ax_syn, ax_roi) = plt.subplots(1, 2, figsize=(14, 5.5))

    tv_grid = np.linspace(df["TV"].min(), df["TV"].max(), 60)
    rad_grid = np.linspace(df["Radio"].min(), df["Radio"].max(), 60)
    tt, rr = np.meshgrid(tv_grid, rad_grid)
    grid_df = pd.DataFrame({
        "TV": tt.ravel(),
        "Radio": rr.ravel(),
        "Newspaper": np.full(tt.size, df["Newspaper"].median()),
    })
    zz = best_pipe.predict(grid_df).reshape(tt.shape)
    cf = ax_syn.contourf(tt, rr, zz, levels=15, cmap="viridis")
    ax_syn.set_title("TV × Radio Spend Synergy Surface (Newspaper at Median)", fontsize=11, fontweight="bold")
    ax_syn.set_xlabel("TV Spend ($k)")
    ax_syn.set_ylabel("Radio Spend ($k)")
    cbar = fig.colorbar(cf, ax=ax_syn)
    cbar.set_label("Predicted Sales (k units)")

    # Marginal impact of +$20k spend from median baseline in each channel vs split TV+Radio
    baseline_pt = pd.DataFrame([df[CHANNELS].median().to_dict()])
    base_sales = float(best_pipe.predict(baseline_pt)[0])
    scenarios = {
        "+$20k TV only": {"TV": 20, "Radio": 0, "Newspaper": 0},
        "+$20k Radio only": {"TV": 0, "Radio": 20, "Newspaper": 0},
        "+$20k Newspaper only": {"TV": 0, "Radio": 0, "Newspaper": 20},
        "+$10k TV & +$10k Radio": {"TV": 10, "Radio": 10, "Newspaper": 0},
    }
    lifts = {}
    for label, delta in scenarios.items():
        pt = baseline_pt.copy()
        for k, v in delta.items():
            pt[k] += v
        pred_s = float(best_pipe.predict(pt)[0])
        lifts[label] = round(pred_s - base_sales, 3)

    ax_roi.bar(lifts.keys(), lifts.values(), color=["#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c"], alpha=0.88)
    ax_roi.axhline(0, color="black", linewidth=0.8)
    ax_roi.set_title("Simulated Sales Lift from +$20k Budget Allocation\n(Starting from Median Spend)", fontsize=11, fontweight="bold")
    ax_roi.set_ylabel("Predicted Sales Gain (k units)")
    ax_roi.tick_params(axis="x", rotation=18)
    for idx_b, (k, val) in enumerate(lifts.items()):
        ax_roi.text(idx_b, val + (0.08 if val >= 0 else -0.18), f"{val:+.2f}k", ha="center", fontweight="bold")
    ax_roi.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "05_ad_synergy_and_budget_roi.png", dpi=150)
    plt.close(fig)

    return {
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "model_comparison": results_df.to_dict(orient="records"),
        "selected_model": best_name,
        "test_metrics": {**test_m, **test_ci},
        "standardized_coefficients": std_coefs,
        "baseline_median_sales_k": round(base_sales, 3),
        "simulated_20k_lift_k_units": lifts,
    }


def main() -> None:
    df, audit = load_and_clean_data(DATA_PATH)
    pearson_stats = create_eda_visualizations(df, OUTPUT_DIR)
    eval_summary = train_and_evaluate(df, OUTPUT_DIR)

    summary = {
        "data_audit": audit,
        "pearson_correlations_with_sales": pearson_stats,
        "evaluation": eval_summary,
    }
    with open(OUTPUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== TASK 4: SALES PREDICTION USING PYTHON ===")
    print("Data Audit:", json.dumps(audit, indent=2))
    print("\nPearson Correlations with Sales:", pearson_stats)
    print("\nModel Comparison:")
    print(pd.DataFrame(eval_summary["model_comparison"]).to_string(index=False))
    print(f"\nSelected Model: {eval_summary['selected_model']}")
    print("Test Metrics:", eval_summary["test_metrics"])
    print("Standardized Coefficients:", eval_summary["standardized_coefficients"])
    print("Simulated +$20k Lift:", eval_summary["simulated_20k_lift_k_units"])


if __name__ == "__main__":
    main()
