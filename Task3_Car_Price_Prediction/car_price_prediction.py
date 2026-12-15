"""
CodeAlpha Data Science Internship - Task 3: Car Price Prediction with Machine Learning
====================================================================================
Predicts used vehicle selling price (in Lakhs INR) from car attributes such as
present showroom price, age, driven kilometers, fuel type, transmission, seller type,
ownership history, and engineered brand/segment features.

Follows strict train/val/test splitting BEFORE fitting encoders/scalers.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "car data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RANDOM_STATE = 42

TWO_WHEELER_KEYWORDS = (
    "royal enfield", "bajaj", "hero", "honda", "ktm", "yamaha", "tvs",
    "suzuki", "activa", "um renegade", "hyosung", "mahindra mojo",
)


def infer_brand(name: str) -> str:
    """Map model names to manufacturer/brand groups to avoid high-cardinality noise."""
    n = str(name).strip().lower()
    brand_map = {
        "Maruti Suzuki": ("ritz", "sx4", "ciaz", "wagon r", "swift", "vitara", "s cross", "alto", "ertiga", "dzire", "ignis", "baleno", "omni", "800"),
        "Hyundai": ("i20", "grand i10", "i10", "eon", "xcent", "elantra", "creta", "verna"),
        "Honda": ("city", "brio", "amaze", "jazz", "honda", "activa"),
        "Toyota": ("innova", "fortuner", "corolla", "etios", "camry", "land cruiser"),
        "Royal Enfield": ("royal enfield",),
        "Bajaj": ("bajaj",),
        "Hero": ("hero",),
        "KTM": ("ktm",),
        "Yamaha": ("yamaha",),
        "TVS": ("tvs",),
    }
    for brand, tokens in brand_map.items():
        if any(tok in n for tok in tokens):
            return brand
    return "Other"


def infer_vehicle_type(name: str) -> str:
    """Distinguish Two-Wheelers from Four-Wheelers (car data.csv contains both)."""
    n = str(name).strip().lower()
    # Note: Honda City/Jazz/Brio/Amaze are cars; Honda Activa/CB/CBR/Dream/Karizma are 2-wheelers
    if any(k in n for k in ("city", "brio", "amaze", "jazz")):
        return "Four-Wheeler"
    if any(k in n for k in TWO_WHEELER_KEYWORDS):
        return "Two-Wheeler"
    return "Four-Wheeler"


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Audit schema, remove exact duplicate listings, and engineer domain features."""
    raw_df = pd.read_csv(csv_path)
    null_counts = raw_df.isnull().sum().to_dict()
    dup_count = int(raw_df.duplicated().sum())

    df = raw_df.drop_duplicates().reset_index(drop=True)
    # Reference year = max(Year) + 1 = 2019 so every vehicle has Age >= 1
    ref_year = int(df["Year"].max()) + 1
    df["Vehicle_Age"] = ref_year - df["Year"]
    df["Age_Squared"] = df["Vehicle_Age"] ** 2
    df["Log_Present_Price"] = np.log1p(df["Present_Price"])
    df["Kms_Per_Year"] = df["Driven_kms"] / df["Vehicle_Age"]
    df["Brand"] = df["Car_Name"].apply(infer_brand)
    df["Vehicle_Type"] = df["Car_Name"].apply(infer_vehicle_type)

    audit = {
        "raw_rows": int(len(raw_df)),
        "duplicates_removed": dup_count,
        "clean_rows": int(len(df)),
        "null_counts": null_counts,
        "year_range": [int(df["Year"].min()), int(df["Year"].max())],
        "vehicle_type_counts": df["Vehicle_Type"].value_counts().to_dict(),
        "brand_counts": df["Brand"].value_counts().to_dict(),
        "target_summary": df["Selling_Price"].describe().round(3).to_dict(),
    }
    return df, audit


def create_eda_visualizations(df: pd.DataFrame, out_dir: Path) -> None:
    """Visualize target distribution, outliers, price vs showroom value, and depreciation."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Target distribution & Outliers + Selling Price by Fuel/Transmission
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].hist(df["Selling_Price"], bins=25, color="#1f77b4", edgecolor="white", alpha=0.85)
    axes[0].axvline(df["Selling_Price"].median(), color="red", linestyle="--", label=f"Median: {df['Selling_Price'].median():.2f}L")
    axes[0].set_title("Selling_Price Distribution (Right-Skewed)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Selling Price (Lakhs INR)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].boxplot(
        [df[df["Vehicle_Type"] == "Four-Wheeler"]["Selling_Price"],
         df[df["Vehicle_Type"] == "Two-Wheeler"]["Selling_Price"]],
        tick_labels=["Four-Wheeler", "Two-Wheeler"],
        patch_artist=True,
    )
    axes[1].set_title("Price Outliers by Vehicle Segment", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Selling Price (Lakhs INR)")
    axes[1].grid(axis="y", alpha=0.25)

    for fuel, col in [("Petrol", "#1f77b4"), ("Diesel", "#ff7f0e"), ("CNG", "#2ca02c")]:
        sub = df[df["Fuel_Type"] == fuel]
        axes[2].scatter(sub["Present_Price"], sub["Selling_Price"], label=fuel, alpha=0.75, s=45, color=col)
    axes[2].set_title("Selling Price vs Present Price by Fuel Type", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Present Showroom Price (Lakhs INR)")
    axes[2].set_ylabel("Selling Price (Lakhs INR)")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "01_eda_price_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Age Depreciation & Driven_kms Relationship
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    age_avg = df.groupby(["Vehicle_Age", "Transmission"])["Selling_Price"].mean().unstack()
    age_avg.plot(marker="o", ax=ax1)
    ax1.set_title("Average Selling Price vs Vehicle Age by Transmission", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Vehicle Age (Years)")
    ax1.set_ylabel("Mean Selling Price (Lakhs INR)")
    ax1.grid(alpha=0.25)

    retention = df["Selling_Price"] / df["Present_Price"]
    for vt, c in [("Four-Wheeler", "#1f77b4"), ("Two-Wheeler", "#2ca02c")]:
        mask = df["Vehicle_Type"] == vt
        ax2.scatter(df.loc[mask, "Vehicle_Age"], retention.loc[mask], alpha=0.7, label=vt, color=c)
    ax2.set_title("Value Retention Ratio (Selling / Present) vs Age", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Vehicle Age (Years)")
    ax2.set_ylabel("Retention Ratio")
    ax2.legend()
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "02_depreciation_and_retention.png", dpi=150)
    plt.close(fig)


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Create column transformer (fit strictly on training splits inside Pipeline)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False), cat_cols),
        ]
    )


def build_models(num_cols: list[str], cat_cols: list[str]) -> dict[str, Pipeline]:
    """Return candidate regression pipelines."""
    def make_pipe(est):
        return Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("reg", est)])

    return {
        "Baseline (Mean)": make_pipe(DummyRegressor(strategy="mean")),
        "Linear Regression": make_pipe(LinearRegression()),
        "Ridge Regression (alpha=1.0)": make_pipe(Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        "Decision Tree (max_depth=6)": make_pipe(DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, random_state=RANDOM_STATE)),
        "Random Forest": make_pipe(RandomForestRegressor(n_estimators=250, max_depth=8, min_samples_leaf=2, random_state=RANDOM_STATE)),
        "Extra Trees": make_pipe(ExtraTreesRegressor(n_estimators=250, max_depth=10, min_samples_leaf=2, random_state=RANDOM_STATE)),
        "Gradient Boosting (Regularized)": make_pipe(GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8, min_samples_leaf=4, random_state=RANDOM_STATE)),
    }


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def bootstrap_r2_rmse_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000) -> dict:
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


def train_and_evaluate(df: pd.DataFrame, out_dir: Path) -> dict:
    """Strict 60/20/20 split, CV model comparison, held-out test evaluation, and diagnostics."""
    num_cols = ["Present_Price", "Log_Present_Price", "Driven_kms", "Vehicle_Age", "Age_Squared", "Kms_Per_Year", "Owner"]
    cat_cols = ["Fuel_Type", "Selling_type", "Transmission", "Brand", "Vehicle_Type"]
    feature_cols = num_cols + cat_cols

    X = df[feature_cols]
    y = df["Selling_Price"].values

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models(num_cols, cat_cols)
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
    best_pipe = build_models(num_cols, cat_cols)[best_name]
    best_pipe.fit(X_trainval, y_trainval)
    test_pred = best_pipe.predict(X_test)
    test_m = eval_metrics(y_test, test_pred)
    test_ci = bootstrap_r2_rmse_ci(y_test, test_pred)

    # Plot 3: Model Comparison (Validation R2 & RMSE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    plot_df = results_df.sort_values("val_r2", ascending=True)
    ax1.barh(plot_df["model"], plot_df["val_r2"], color="#4c72b0", alpha=0.88)
    ax1.set_title("Validation R² Score by Model", fontsize=12, fontweight="bold")
    ax1.set_xlabel("R² Score (Higher is Better)")
    ax1.set_xlim(min(-0.1, plot_df["val_r2"].min() - 0.05), 1.05)
    ax1.grid(axis="x", alpha=0.25)

    plot_rmse = results_df.sort_values("val_rmse", ascending=False)
    ax2.barh(plot_rmse["model"], plot_rmse["val_rmse"], color="#c44e52", alpha=0.88)
    ax2.set_title("Validation RMSE by Model (Lakhs INR)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("RMSE (Lower is Better)")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "03_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 4: Actual vs Predicted + Residuals (Held-out Test Set)
    residuals = y_test - test_pred
    fig, (ax_avp, ax_res) = plt.subplots(1, 2, figsize=(14, 5.5))
    ax_avp.scatter(y_test, test_pred, alpha=0.8, color="#1f77b4", edgecolors="black", linewidth=0.4)
    lims = [0, max(y_test.max(), test_pred.max()) * 1.05]
    ax_avp.plot(lims, lims, "r--", linewidth=1.8, label="Perfect Prediction (y=x)")
    ax_avp.set_title(f"{best_name}: Actual vs Predicted (Test R²={test_m['r2']:.3f})", fontsize=12, fontweight="bold")
    ax_avp.set_xlabel("Actual Selling Price (Lakhs INR)")
    ax_avp.set_ylabel("Predicted Selling Price (Lakhs INR)")
    ax_avp.legend()
    ax_avp.grid(alpha=0.25)

    ax_res.scatter(test_pred, residuals, alpha=0.8, color="#ff7f0e", edgecolors="black", linewidth=0.4)
    ax_res.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax_res.set_title("Test Set Residual Plot (Actual - Predicted)", fontsize=12, fontweight="bold")
    ax_res.set_xlabel("Predicted Selling Price (Lakhs INR)")
    ax_res.set_ylabel("Residual (Lakhs INR)")
    ax_res.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "04_actual_vs_predicted_residuals.png", dpi=150)
    plt.close(fig)

    # Plot 5: Top Feature Importances from Best Tree Model (or Random Forest fallback)
    prep = best_pipe.named_steps["prep"]
    reg = best_pipe.named_steps["reg"]
    if hasattr(reg, "feature_importances_"):
        importances = reg.feature_importances_
        feat_names = prep.get_feature_names_out()
    else:
        rf_pipe = build_models(num_cols, cat_cols)["Random Forest"]
        rf_pipe.fit(X_trainval, y_trainval)
        importances = rf_pipe.named_steps["reg"].feature_importances_
        feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()

    clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in feat_names]
    imp_series = pd.Series(importances, index=clean_names).sort_values(ascending=True).tail(12)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(imp_series.index, imp_series.values, color="#2ca02c", alpha=0.85)
    ax.set_title(f"Top Feature Importances ({best_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Relative Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "05_feature_importance.png", dpi=150)
    plt.close(fig)

    return {
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "model_comparison": results_df.to_dict(orient="records"),
        "selected_model": best_name,
        "test_metrics": {**test_m, **test_ci},
        "top_feature_importances": imp_series.sort_values(ascending=False).round(4).to_dict(),
    }


def main() -> None:
    df, audit = load_and_clean_data(DATA_PATH)
    create_eda_visualizations(df, OUTPUT_DIR)
    eval_summary = train_and_evaluate(df, OUTPUT_DIR)

    summary = {"data_audit": audit, "evaluation": eval_summary}
    with open(OUTPUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== TASK 3: CAR PRICE PREDICTION ===")
    print("Data Audit:", json.dumps(audit, indent=2))
    print("\nModel Comparison:")
    print(pd.DataFrame(eval_summary["model_comparison"]).to_string(index=False))
    print(f"\nSelected Model: {eval_summary['selected_model']}")
    print("Test Metrics:", eval_summary["test_metrics"])
    print("Top Feature Importances:", eval_summary["top_feature_importances"])


if __name__ == "__main__":
    main()
