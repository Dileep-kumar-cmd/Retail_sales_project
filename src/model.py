"""
model.py
--------
Trains, evaluates, and persists two Random Forest models:
  1. Sales Predictor
  2. Profit Predictor

Also generates feature-importance charts.
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path(__file__).parent.parent / "outputs" / "models"
CHART_DIR = Path(__file__).parent.parent / "outputs" / "charts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {"primary": "#534AB7", "secondary": "#1D9E75", "accent": "#D85A30"}

plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
})


def _metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-9))) * 100
    print(f"  [{label}] MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}  MAPE={mape:.1f}%")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


def compare_models(X_train, X_test, y_train, y_test, target_name):
    """Quick comparison of three algorithms."""
    models = {
        "Ridge Regression": Ridge(alpha=10),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=3, random_state=42, n_jobs=-1),
    }
    results = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        pred = m.predict(X_test)
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        results[name] = {"model": m, "R2": r2, "MAE": mae}
        print(f"  {name:25s}  R²={r2:.4f}  MAE={mae:.2f}")
    best_name = max(results, key=lambda k: results[k]["R2"])
    print(f"  → Best model for {target_name}: {best_name}")
    return results[best_name]["model"], best_name, results


def train_and_evaluate(X, y_sales, y_profit, feature_names):
    print("\n[model] Splitting data (80/20) …")
    X_tr, X_te, ys_tr, ys_te = train_test_split(X, y_sales,  test_size=0.2, random_state=42)
    _,    _,  yp_tr, yp_te  = train_test_split(X, y_profit, test_size=0.2, random_state=42)

    # ── Sales model ─────────────────────────────────────────────────────────────
    print("\n[model] --- SALES PREDICTION ---")
    print("[model] Comparing algorithms …")
    sales_model, sales_best, sales_results = compare_models(X_tr, X_te, ys_tr, ys_te, "Sales")

    print("[model] Final sales model metrics:")
    sales_pred = sales_model.predict(X_te)
    sales_metrics = _metrics(ys_te, sales_pred, "Sales")

    # 5-fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(sales_model, X, y_sales, cv=kf, scoring="r2")
    print(f"  [Sales CV] R² per fold: {np.round(cv_scores,3)}  mean={cv_scores.mean():.4f}")

    # ── Profit model ─────────────────────────────────────────────────────────────
    print("\n[model] --- PROFIT PREDICTION ---")
    print("[model] Comparing algorithms …")
    profit_model, profit_best, profit_results = compare_models(X_tr, X_te, yp_tr, yp_te, "Profit")

    print("[model] Final profit model metrics:")
    profit_pred = profit_model.predict(X_te)
    profit_metrics = _metrics(yp_te, profit_pred, "Profit")

    # ── Feature importance charts ─────────────────────────────────────────────
    _plot_feature_importance(sales_model,  feature_names, "Sales Predictor",  "09_sales_feature_importance.png")
    _plot_feature_importance(profit_model, feature_names, "Profit Predictor", "10_profit_feature_importance.png")

    # ── Actual vs Predicted ───────────────────────────────────────────────────
    _plot_actual_vs_pred(ys_te, sales_pred,  "Sales",  "11_sales_actual_vs_pred.png")
    _plot_actual_vs_pred(yp_te, profit_pred, "Profit", "12_profit_actual_vs_pred.png")

    # ── Model comparison bar chart ────────────────────────────────────────────
    _plot_model_comparison(sales_results, profit_results)

    # ── Persist models ────────────────────────────────────────────────────────
    with open(MODEL_DIR / "sales_model.pkl",  "wb") as f: pickle.dump(sales_model, f)
    with open(MODEL_DIR / "profit_model.pkl", "wb") as f: pickle.dump(profit_model, f)
    print(f"\n[model] Models saved to {MODEL_DIR}")

    return sales_model, profit_model, sales_metrics, profit_metrics


def _plot_feature_importance(model, feature_names, title, filename):
    if not hasattr(model, "feature_importances_"):
        return
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", ax=ax, color=PALETTE["primary"])
    ax.set_title(f"Feature Importance — {title}")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    path = CHART_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [chart] saved → {filename}")


def _plot_actual_vs_pred(y_true, y_pred, label, filename):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.25, s=8, color=PALETTE["primary"])
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect fit")
    ax.set_xlabel(f"Actual {label} ($)")
    ax.set_ylabel(f"Predicted {label} ($)")
    ax.set_title(f"Actual vs Predicted — {label}")
    ax.legend()
    r2 = r2_score(y_true, y_pred)
    ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes,
            fontsize=11, color=PALETTE["primary"])
    plt.tight_layout()
    path = CHART_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [chart] saved → {filename}")


def _plot_model_comparison(sales_results, profit_results):
    labels = list(sales_results.keys())
    s_r2 = [sales_results[k]["R2"] for k in labels]
    p_r2 = [profit_results[k]["R2"] for k in labels]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width/2, s_r2, width, label="Sales R²",  color=PALETTE["primary"])
    ax.bar(x + width/2, p_r2, width, label="Profit R²", color=PALETTE["secondary"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison — R² Score")
    ax.set_ylabel("R²")
    ax.legend()
    ax.axhline(0.7, color="red", linestyle="--", linewidth=1, alpha=0.5, label="0.70 threshold")
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    path = CHART_DIR / "13_model_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  [chart] saved → 13_model_comparison.png")
