"""
CodeAlpha Data Science Internship - Task 1: Iris Flower Classification
=====================================================================
Classifies Iris flower species (Iris-setosa, Iris-versicolor, Iris-virginica)
using sepal and petal measurements from the official Iris.csv dataset.
Follows strict train/val/test splitting before preprocessing to prevent leakage.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Iris.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
RANDOM_STATE = 42

FEATURE_COLS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
TARGET_COL = "Species"


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load Iris dataset, audit schema/missingness/duplicates, and return clean dataframe."""
    raw_df = pd.read_csv(csv_path)
    null_counts = raw_df.isnull().sum().to_dict()
    duplicate_features = int(raw_df.drop(columns=["Id"]).duplicated().sum())

    # Drop non-informative Id column and remove exact feature duplicates to avoid train/test leakage
    clean_df = raw_df.drop(columns=["Id"]).drop_duplicates().reset_index(drop=True)

    # Validate physiological bounds (measurements must be strictly positive)
    invalid_rows = int((clean_df[FEATURE_COLS] <= 0).any(axis=1).sum())
    if invalid_rows > 0:
        clean_df = clean_df[~(clean_df[FEATURE_COLS] <= 0).any(axis=1)].reset_index(drop=True)

    audit = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "null_counts": null_counts,
        "duplicates_removed": duplicate_features,
        "invalid_rows_removed": invalid_rows,
        "class_distribution": clean_df[TARGET_COL].value_counts().to_dict(),
    }
    return clean_df, audit


def create_eda_visualizations(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate EDA plots: feature distributions by species and pairwise scatter/correlation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    species_list = sorted(df[TARGET_COL].unique())
    palette = {"Iris-setosa": "#1f77b4", "Iris-versicolor": "#ff7f0e", "Iris-virginica": "#2ca02c"}

    # 1. Feature distributions (histograms + boxplots)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for col_idx, col in enumerate(FEATURE_COLS):
        ax_hist = axes[0, col_idx]
        for sp in species_list:
            subset = df[df[TARGET_COL] == sp][col]
            ax_hist.hist(subset, bins=12, alpha=0.55, label=sp.replace("Iris-", ""), color=palette[sp])
        ax_hist.set_title(f"{col} Distribution", fontsize=11, fontweight="bold")
        ax_hist.set_xlabel(col)
        ax_hist.set_ylabel("Count")
        if col_idx == 0:
            ax_hist.legend(title="Species", fontsize=8)

        ax_box = axes[1, col_idx]
        data_by_sp = [df[df[TARGET_COL] == sp][col].values for sp in species_list]
        bp = ax_box.boxplot(data_by_sp, tick_labels=[s.replace("Iris-", "") for s in species_list], patch_artist=True)
        for patch, sp in zip(bp["boxes"], species_list):
            patch.set_facecolor(palette[sp])
            patch.set_alpha(0.6)
        ax_box.set_title(f"{col} by Species", fontsize=11, fontweight="bold")
        ax_box.set_ylabel("cm")

    fig.suptitle("Iris Dataset: Feature Distributions & Outlier Inspection by Species", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "01_eda_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Pairwise scatter relationships & correlation matrix
    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])

    ax1 = fig.add_subplot(gs[0])
    for sp in species_list:
        sub = df[df[TARGET_COL] == sp]
        ax1.scatter(
            sub["PetalLengthCm"],
            sub["PetalWidthCm"],
            label=sp.replace("Iris-", ""),
            color=palette[sp],
            s=55,
            alpha=0.85,
            edgecolors="black",
            linewidth=0.4,
        )
    ax1.set_title("Petal Length vs Petal Width by Species", fontsize=12, fontweight="bold")
    ax1.set_xlabel("PetalLengthCm")
    ax1.set_ylabel("PetalWidthCm")
    ax1.grid(alpha=0.25)
    ax1.legend(title="Species")

    ax2 = fig.add_subplot(gs[1])
    corr = df[FEATURE_COLS].corr()
    im = ax2.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(FEATURE_COLS)))
    ax2.set_yticks(range(len(FEATURE_COLS)))
    short_names = ["SepalLen", "SepalWid", "PetalLen", "PetalWid"]
    ax2.set_xticklabels(short_names, rotation=25, ha="right")
    ax2.set_yticklabels(short_names)
    for i in range(len(FEATURE_COLS)):
        for j in range(len(FEATURE_COLS)):
            val = corr.values[i, j]
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if abs(val) > 0.6 else "black", fontweight="bold")
    ax2.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "02_correlation_and_petal_separation.png", dpi=150)
    plt.close(fig)


def build_models() -> dict[str, Pipeline]:
    """Create candidate classification pipelines (scaling isolated inside pipelines)."""
    return {
        "Baseline (Most Frequent)": Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)),
        ]),
        "K-Nearest Neighbors (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Support Vector Machine (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE)),
        ]),
        "Decision Tree (max_depth=3)": Pipeline([
            ("clf", DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=4, random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE)),
        ]),
    }


def bootstrap_accuracy_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval for accuracy."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(accuracy_score(y_true[idx], y_pred[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def train_and_evaluate(df: pd.DataFrame, out_dir: Path) -> dict:
    """Split data strictly before fitting pipelines, compare models, and plot diagnostics."""
    X = df[FEATURE_COLS]
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL])
    class_names = [c.replace("Iris-", "") for c in le.classes_]

    # Strict 60 / 20 / 20 stratified split BEFORE any scaling/fitting
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=RANDOM_STATE
    )

    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    trained_val_models = {}

    for name, pipe in models.items():
        cv_scores = cross_val_score(pipe, X_trainval, y_trainval, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        train_acc = accuracy_score(y_train, pipe.predict(X_train))
        val_acc = accuracy_score(y_val, val_pred)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        trained_val_models[name] = pipe

        results.append({
            "model": name,
            "train_accuracy": round(float(train_acc), 4),
            "val_accuracy": round(float(val_acc), 4),
            "val_macro_f1": round(float(val_f1), 4),
            "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
            "cv_std_accuracy": round(float(cv_scores.std()), 4),
        })

    results_df = pd.DataFrame(results).sort_values(
        by=["val_accuracy", "cv_mean_accuracy"], ascending=False
    )

    # Select top non-dummy model by CV mean accuracy & validation F1 (tie-break: simpler/interpretable)
    candidates = results_df[results_df["model"] != "Baseline (Most Frequent)"]
    best_model_name = candidates.sort_values(
        by=["cv_mean_accuracy", "val_macro_f1"], ascending=False
    ).iloc[0]["model"]

    # Refit selected model on Train+Val and evaluate once on held-out Test set
    best_pipe = build_models()[best_model_name]
    best_pipe.fit(X_trainval, y_trainval)
    test_pred = best_pipe.predict(X_test)
    test_acc = float(accuracy_score(y_test, test_pred))
    test_f1 = float(f1_score(y_test, test_pred, average="macro"))
    test_prec = float(precision_score(y_test, test_pred, average="macro"))
    test_rec = float(recall_score(y_test, test_pred, average="macro"))
    ci_low, ci_high = bootstrap_accuracy_ci(y_test, test_pred)

    # Plot 3: Model Comparison (Train vs Val vs 5-Fold CV)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_df = results_df.sort_values("cv_mean_accuracy", ascending=True)
    y_pos = np.arange(len(plot_df))
    h = 0.26
    ax.barh(y_pos - h, plot_df["train_accuracy"], height=h, label="Train Accuracy", color="#4c72b0")
    ax.barh(y_pos, plot_df["val_accuracy"], height=h, label="Validation Accuracy", color="#55a868")
    ax.barh(y_pos + h, plot_df["cv_mean_accuracy"], height=h, label="5-Fold CV Accuracy", color="#c44e52", xerr=plot_df["cv_std_accuracy"], capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Accuracy")
    ax.set_title("Iris Classification: Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "03_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 4: Confusion Matrices on Test Set for Top 3 Models
    top3_names = candidates.sort_values(by=["cv_mean_accuracy", "val_macro_f1"], ascending=False)["model"].head(3).tolist()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, mname in zip(axes, top3_names):
        m = build_models()[mname]
        m.fit(X_trainval, y_trainval)
        preds = m.predict(X_test)
        cm = confusion_matrix(y_test, preds)
        im = ax.imshow(cm, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=20)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{mname}\nTest Acc: {accuracy_score(y_test, preds):.3f}", fontsize=10, fontweight="bold")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontweight="bold")
    fig.suptitle("Held-Out Test Set Confusion Matrices (Top 3 Models)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "04_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Plot 5: 2D Decision Boundary (PetalLengthCm vs PetalWidthCm) + Random Forest Feature Importance
    fig, (ax_db, ax_imp) = plt.subplots(1, 2, figsize=(14, 5.5))

    # 2D boundary model using Petal features on Train+Val
    petal_cols = ["PetalLengthCm", "PetalWidthCm"]
    db_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE)),
    ])
    db_pipe.fit(X_trainval[petal_cols], y_trainval)
    x_min, x_max = X[petal_cols[0]].min() - 0.5, X[petal_cols[0]].max() + 0.5
    y_min, y_max = X[petal_cols[1]].min() - 0.3, X[petal_cols[1]].max() + 0.3
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid_df = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=petal_cols)
    zz = db_pipe.predict(grid_df).reshape(xx.shape)
    ax_db.contourf(xx, yy, zz, alpha=0.25, cmap="viridis")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx, sp in enumerate(class_names):
        mask = (y_test == idx)
        ax_db.scatter(X_test.iloc[mask][petal_cols[0]], X_test.iloc[mask][petal_cols[1]],
                      color=colors[idx], label=f"{sp} (Test)", s=70, edgecolors="black")
    ax_db.set_title("SVM Decision Regions on Petal Features (Test Points Overlaid)", fontsize=11, fontweight="bold")
    ax_db.set_xlabel("PetalLengthCm")
    ax_db.set_ylabel("PetalWidthCm")
    ax_db.legend()

    rf_pipe = build_models()["Random Forest"]
    rf_pipe.fit(X_trainval, y_trainval)
    importances = rf_pipe.named_steps["clf"].feature_importances_
    order = np.argsort(importances)
    ax_imp.barh(np.array(FEATURE_COLS)[order], importances[order], color="#2ca02c", alpha=0.85)
    ax_imp.set_title("Random Forest Feature Importances", fontsize=11, fontweight="bold")
    ax_imp.set_xlabel("Gini Importance")
    for idx_b, val in enumerate(importances[order]):
        ax_imp.text(val + 0.01, idx_b, f"{val:.3f}", va="center")
    ax_imp.set_xlim(0, max(importances) + 0.12)

    fig.tight_layout()
    fig.savefig(out_dir / "05_decision_boundary_and_importance.png", dpi=150)
    plt.close(fig)

    report_text = classification_report(y_test, test_pred, target_names=class_names)

    return {
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "model_comparison": results_df.to_dict(orient="records"),
        "selected_model": best_model_name,
        "test_metrics": {
            "accuracy": round(test_acc, 4),
            "accuracy_95ci": [round(ci_low, 4), round(ci_high, 4)],
            "macro_f1": round(test_f1, 4),
            "macro_precision": round(test_prec, 4),
            "macro_recall": round(test_rec, 4),
        },
        "feature_importances_rf": {
            col: round(float(imp), 4) for col, imp in zip(FEATURE_COLS, importances)
        },
        "classification_report": report_text,
    }


def main() -> None:
    df, audit = load_and_clean_data(DATA_PATH)
    create_eda_visualizations(df, OUTPUT_DIR)
    eval_summary = train_and_evaluate(df, OUTPUT_DIR)

    summary = {"data_audit": audit, "evaluation": eval_summary}
    with open(OUTPUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== TASK 1: IRIS FLOWER CLASSIFICATION ===")
    print("Data Audit:", json.dumps(audit, indent=2))
    print("\nModel Comparison:")
    print(pd.DataFrame(eval_summary["model_comparison"]).to_string(index=False))
    print(f"\nSelected Model: {eval_summary['selected_model']}")
    print("Test Metrics:", eval_summary["test_metrics"])
    print("\nClassification Report (Held-out Test Set):")
    print(eval_summary["classification_report"])


if __name__ == "__main__":
    main()
