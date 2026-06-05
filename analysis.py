"""
Retail Sales Data Project — End-to-End Analysis & Prediction
Author: Data Science Project
Dataset: Superstore Sales (9994 records, 2020-2023)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import os
import json
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

PURPLE = "#534AB7"
TEAL   = "#1D9E75"
CORAL  = "#D85A30"
BLUE   = "#378ADD"
AMBER  = "#BA7517"
LIGHT  = "#F1EFE8"

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': '#FAFAFA',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.size': 11
})

print("=" * 60)
print("  RETAIL SALES DATA PROJECT — FULL PIPELINE")
print("=" * 60)

# ─────────────────────────────────────────────
# PHASE 1: DATA LOADING & CLEANING
# ─────────────────────────────────────────────
print("\n[1/4] Loading & Cleaning Data...")

df = pd.read_csv("data/superstore_sales.csv")
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Ship Date']  = pd.to_datetime(df['Ship Date'])

df['Order Year']      = df['Order Date'].dt.year
df['Order Month']     = df['Order Date'].dt.month
df['Order Quarter']   = df['Order Date'].dt.quarter
df['Days to Ship']    = (df['Ship Date'] - df['Order Date']).dt.days
df['Profit Margin']   = (df['Profit'] / df['Sales']).round(4)
df['Revenue per Unit']= (df['Sales'] / df['Quantity']).round(2)

nulls = df.isnull().sum().sum()
dupes = df.duplicated().sum()
print(f"  Shape         : {df.shape}")
print(f"  Null values   : {nulls}")
print(f"  Duplicates    : {dupes}")
print(f"  Date range    : {df['Order Date'].min().date()} → {df['Order Date'].max().date()}")
print(f"  Total Sales   : ${df['Sales'].sum():,.0f}")
print(f"  Total Profit  : ${df['Profit'].sum():,.0f}")
print(f"  Overall Margin: {(df['Profit'].sum()/df['Sales'].sum()*100):.1f}%")

# ─────────────────────────────────────────────
# PHASE 2: EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
print("\n[2/4] Running Exploratory Data Analysis...")

## 2a. Category summary
cat_summary = df.groupby('Category').agg(
    Total_Sales  =('Sales',  'sum'),
    Total_Profit =('Profit', 'sum'),
    Avg_Discount =('Discount','mean'),
    Num_Orders   =('Order ID','nunique')
).round(2)
cat_summary['Profit_Margin_pct'] = (cat_summary['Total_Profit'] / cat_summary['Total_Sales'] * 100).round(1)

## 2b. Monthly trend
monthly = df.groupby(['Order Year','Order Month']).agg(
    Sales=('Sales','sum'), Profit=('Profit','sum')).reset_index()
monthly['Period'] = pd.to_datetime(
    monthly['Order Year'].astype(str) + '-' + monthly['Order Month'].astype(str).str.zfill(2))

## 2c. Sub-category profitability
subcat = df.groupby('Sub-Category').agg(
    Sales=('Sales','sum'), Profit=('Profit','sum')).reset_index()
subcat['Margin'] = (subcat['Profit'] / subcat['Sales'] * 100).round(1)
subcat = subcat.sort_values('Profit', ascending=False)

## 2d. Region performance
region_perf = df.groupby('Region').agg(
    Sales=('Sales','sum'), Profit=('Profit','sum'),
    Orders=('Order ID','nunique')).round(2)

## 2e. Discount impact
discount_bins = pd.cut(df['Discount'], bins=[-0.01,0,0.1,0.2,0.3,0.5,1.0],
    labels=['0%','1-10%','11-20%','21-30%','31-50%','51%+'])
disc_impact = df.groupby(discount_bins, observed=True)['Profit Margin'].mean().reset_index()
disc_impact.columns = ['Discount Range','Avg Margin']

## 2f. Year over year
yoy = df.groupby('Order Year')[['Sales','Profit']].sum().reset_index()

print(f"  Category breakdown:\n{cat_summary[['Total_Sales','Total_Profit','Profit_Margin_pct']].to_string()}")
print(f"\n  Year-over-Year:\n{yoy.to_string(index=False)}")

# ─────────────────────────────────────────────
# PHASE 3: VISUALIZATIONS  (7 charts)
# ─────────────────────────────────────────────
print("\n[3/4] Generating Visualizations...")

## ── Chart 1: Executive Dashboard (2x2)
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Retail Sales — Executive Dashboard", fontsize=16, fontweight='bold', y=0.98)

# Monthly Sales & Profit trend
ax = axes[0, 0]
ax.plot(monthly['Period'], monthly['Sales'], color=PURPLE, linewidth=2, label='Sales')
ax.fill_between(monthly['Period'], monthly['Sales'], alpha=0.1, color=PURPLE)
ax2 = ax.twinx()
ax2.plot(monthly['Period'], monthly['Profit'], color=TEAL, linewidth=2, linestyle='--', label='Profit')
ax.set_title("Monthly Sales & Profit Trend", fontweight='bold')
ax.set_ylabel("Sales ($)", color=PURPLE)
ax2.set_ylabel("Profit ($)", color=TEAL)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1000:.0f}k'))
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1000:.0f}k'))
lines1, _ = ax.get_legend_handles_labels()
lines2, _ = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, ['Sales','Profit'], loc='upper left', fontsize=9)
ax.tick_params(axis='x', rotation=30)

# Category profit margin
ax = axes[0, 1]
colors = [PURPLE, TEAL, CORAL]
bars = ax.bar(cat_summary.index, cat_summary['Total_Profit'], color=colors, width=0.5, edgecolor='white')
ax.set_title("Total Profit by Category", fontweight='bold')
ax.set_ylabel("Profit ($)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1000:.0f}k'))
for bar, (_, row) in zip(bars, cat_summary.iterrows()):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+200,
            f"{row['Profit_Margin_pct']}%", ha='center', va='bottom', fontsize=9, color='#444')

# Region sales donut
ax = axes[1, 0]
region_sales = region_perf['Sales'].sort_values(ascending=False)
wedge_colors = [PURPLE, BLUE, TEAL, CORAL]
wedges, texts, autotexts = ax.pie(
    region_sales, labels=region_sales.index, autopct='%1.1f%%',
    colors=wedge_colors, startangle=90,
    wedgeprops=dict(width=0.6, edgecolor='white'))
for t in autotexts: t.set_fontsize(9)
ax.set_title("Sales Share by Region", fontweight='bold')

# Discount vs Profit scatter
ax = axes[1, 1]
scatter_colors = {'Furniture': CORAL, 'Office Supplies': TEAL, 'Technology': PURPLE}
for cat, grp in df.groupby('Category'):
    ax.scatter(grp['Discount'], grp['Profit'], alpha=0.25, s=8,
               color=scatter_colors[cat], label=cat)
ax.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.6)
ax.set_title("Discount vs Profit", fontweight='bold')
ax.set_xlabel("Discount Rate"); ax.set_ylabel("Profit ($)")
ax.legend(fontsize=8, markerscale=2)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x:,.0f}'))

plt.tight_layout()
plt.savefig("outputs/01_executive_dashboard.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Chart 1: Executive Dashboard")

## ── Chart 2: Sub-Category Deep Dive
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Sub-Category Performance Analysis", fontsize=14, fontweight='bold')

# Profit by sub-category
ax = axes[0]
colors_sc = [TEAL if p > 0 else CORAL for p in subcat['Profit']]
bars = ax.barh(subcat['Sub-Category'], subcat['Profit'], color=colors_sc, edgecolor='white')
ax.axvline(0, color='black', linewidth=0.8)
ax.set_title("Total Profit by Sub-Category", fontweight='bold')
ax.set_xlabel("Profit ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1000:.0f}k'))

# Margin bubble chart
ax = axes[1]
sc = ax.scatter(subcat['Sales'], subcat['Margin'],
                s=subcat['Sales']/200, alpha=0.7,
                c=subcat['Profit'], cmap='RdYlGn', edgecolors='grey', linewidths=0.5)
plt.colorbar(sc, ax=ax, label='Profit ($)')
ax.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.5)
for _, row in subcat.iterrows():
    if abs(row['Margin']) > 10 or row['Sales'] > 150000:
        ax.annotate(row['Sub-Category'], (row['Sales'], row['Margin']),
                    fontsize=7, ha='center', va='bottom',
                    xytext=(0, 5), textcoords='offset points')
ax.set_title("Sales vs Profit Margin (bubble = sales volume)", fontweight='bold')
ax.set_xlabel("Total Sales ($)"); ax.set_ylabel("Profit Margin (%)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1000:.0f}k'))

plt.tight_layout()
plt.savefig("outputs/02_subcategory_analysis.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Chart 2: Sub-Category Analysis")

## ── Chart 3: Discount Impact Analysis
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Discount Strategy Analysis", fontsize=14, fontweight='bold')

ax = axes[0]
disc_colors = [TEAL if m > 0 else CORAL for m in disc_impact['Avg Margin']]
ax.bar(disc_impact['Discount Range'], disc_impact['Avg Margin'] * 100,
       color=disc_colors, edgecolor='white', width=0.6)
ax.axhline(0, color='black', linewidth=0.8)
ax.set_title("Avg Profit Margin by Discount Band", fontweight='bold')
ax.set_xlabel("Discount Range"); ax.set_ylabel("Avg Profit Margin (%)")

ax = axes[1]
corr_data = df[['Sales','Quantity','Discount','Profit','Days to Ship','Revenue per Unit']].corr()
mask = np.triu(np.ones_like(corr_data, dtype=bool))
sns.heatmap(corr_data, ax=ax, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, linewidths=0.5,
            annot_kws={'size': 9})
ax.set_title("Correlation Heatmap", fontweight='bold')

plt.tight_layout()
plt.savefig("outputs/03_discount_correlation.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Chart 3: Discount & Correlation Analysis")

## ── Chart 4: Year-over-Year + Segment
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Growth & Segment Analysis", fontsize=14, fontweight='bold')

ax = axes[0]
x = np.arange(len(yoy))
w = 0.35
ax.bar(x - w/2, yoy['Sales'], w, label='Sales', color=PURPLE, alpha=0.85)
ax.bar(x + w/2, yoy['Profit'], w, label='Profit', color=TEAL, alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(yoy['Order Year'])
ax.set_title("Year-over-Year Sales & Profit", fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1000:.0f}k'))
ax.legend()

ax = axes[1]
seg_data = df.groupby(['Segment','Category'])['Sales'].sum().unstack()
seg_data.plot(kind='bar', ax=ax, color=[PURPLE, TEAL, CORAL], edgecolor='white', width=0.6)
ax.set_title("Sales by Segment & Category", fontweight='bold')
ax.set_xlabel(""); ax.tick_params(axis='x', rotation=0)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1000:.0f}k'))
ax.legend(title='Category', fontsize=9)

plt.tight_layout()
plt.savefig("outputs/04_growth_segment.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Chart 4: Growth & Segment Analysis")

# ─────────────────────────────────────────────
# PHASE 4: PREDICTION MODELS
# ─────────────────────────────────────────────
print("\n[4/4] Training Prediction Models...")

features = ['Category', 'Sub-Category', 'Region', 'Segment', 'Ship Mode',
            'Quantity', 'Discount', 'Order Month', 'Order Quarter',
            'Order Year', 'Days to Ship']
target_sales  = 'Sales'
target_profit = 'Profit'

model_df = df[features + [target_sales, target_profit]].dropna().copy()

# Encode categoricals
le_dict = {}
cat_cols = ['Category','Sub-Category','Region','Segment','Ship Mode']
for col in cat_cols:
    le = LabelEncoder()
    model_df[col] = le.fit_transform(model_df[col])
    le_dict[col] = le

X  = model_df[features]
ys = model_df[target_sales]
yp = model_df[target_profit]

X_train, X_test, ys_train, ys_test = train_test_split(X, ys, test_size=0.2, random_state=42)
_, _, yp_train, yp_test = train_test_split(X, yp, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression":  Ridge(alpha=10),
    "Random Forest":     RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, ys_train)
    pred = model.predict(X_test)
    results[name] = {
        "MAE":  round(mean_absolute_error(ys_test, pred), 2),
        "RMSE": round(np.sqrt(mean_squared_error(ys_test, pred)), 2),
        "R2":   round(r2_score(ys_test, pred), 4)
    }
    print(f"  {name:25s}  MAE={results[name]['MAE']:8.2f}  RMSE={results[name]['RMSE']:8.2f}  R²={results[name]['R2']:.4f}")

# Best model = Gradient Boosting (or RF based on R2)
best_name = max(results, key=lambda k: results[k]['R2'])
best_model = models[best_name]
print(f"\n  Best model: {best_name} (R²={results[best_name]['R2']})")

# Train best on profit too
best_profit_model = GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42)
best_profit_model.fit(X_train, yp_train)
profit_pred = best_profit_model.predict(X_test)
profit_r2 = round(r2_score(yp_test, profit_pred), 4)
profit_mae = round(mean_absolute_error(yp_test, profit_pred), 2)
print(f"  Profit model R²={profit_r2}, MAE=${profit_mae}")

# Save models
joblib.dump(best_model, "models/sales_model.pkl")
joblib.dump(best_profit_model, "models/profit_model.pkl")
joblib.dump(le_dict, "models/label_encoders.pkl")

## ── Chart 5: Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Model Performance Comparison", fontsize=14, fontweight='bold')

ax = axes[0]
model_names = list(results.keys())
r2_vals  = [results[m]['R2'] for m in model_names]
mae_vals = [results[m]['MAE'] for m in model_names]
short_names = ["Linear", "Ridge", "Random\nForest", "Gradient\nBoosting"]
bar_colors = [PURPLE if n != best_name else TEAL for n in model_names]
bars = ax.bar(short_names, r2_vals, color=bar_colors, edgecolor='white', width=0.5)
ax.set_title("R² Score by Model", fontweight='bold')
ax.set_ylabel("R² Score"); ax.set_ylim(0, 1)
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f"{val:.3f}", ha='center', va='bottom', fontsize=10, fontweight='bold')

ax = axes[1]
best_pred = best_model.predict(X_test)
ax.scatter(ys_test, best_pred, alpha=0.25, s=10, color=PURPLE)
lim = [min(ys_test.min(), best_pred.min()), max(ys_test.max(), best_pred.max())]
ax.plot(lim, lim, 'r--', linewidth=1.5, label='Perfect prediction')
ax.set_title(f"Actual vs Predicted Sales\n({best_name})", fontweight='bold')
ax.set_xlabel("Actual Sales ($)"); ax.set_ylabel("Predicted Sales ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x:,.0f}'))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x:,.0f}'))
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/05_model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Chart 5: Model Comparison")

## ── Chart 6: Feature Importance
fig, ax = plt.subplots(figsize=(9, 5))
if hasattr(best_model, 'feature_importances_'):
    imp = pd.Series(best_model.feature_importances_, index=features).sort_values()
    colors_fi = [TEAL if v > imp.mean() else PURPLE for v in imp]
    imp.plot(kind='barh', ax=ax, color=colors_fi, edgecolor='white')
    ax.axvline(imp.mean(), color=CORAL, linestyle='--', linewidth=1.2, label=f'Mean ({imp.mean():.3f})')
    ax.set_title("Feature Importance — Sales Prediction Model", fontsize=13, fontweight='bold')
    ax.set_xlabel("Importance Score")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/06_feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Chart 6: Feature Importance")

## ── Chart 7: Segment/State heatmap + Residuals
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Advanced Insights", fontsize=14, fontweight='bold')

ax = axes[0]
top_states = df.groupby('State')['Sales'].sum().nlargest(12).index
heat_df = df[df['State'].isin(top_states)].groupby(['State','Category'])['Sales'].sum().unstack()
sns.heatmap(heat_df, ax=ax, cmap='YlOrRd', fmt='.0f',
            annot=True, annot_kws={'size': 7},
            linewidths=0.5)
ax.set_title("Sales by Top 12 States & Category", fontweight='bold')
ax.set_xlabel(""); ax.set_ylabel("")
ax.tick_params(axis='y', rotation=0)

ax = axes[1]
residuals = ys_test.values - best_pred
ax.hist(residuals, bins=50, color=PURPLE, edgecolor='white', alpha=0.8)
ax.axvline(0, color=CORAL, linewidth=1.5, linestyle='--')
ax.axvline(residuals.mean(), color=TEAL, linewidth=1.5, linestyle='-', label=f'Mean={residuals.mean():.1f}')
ax.set_title("Residual Distribution", fontweight='bold')
ax.set_xlabel("Residual (Actual − Predicted)"); ax.set_ylabel("Count")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/07_advanced_insights.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Chart 7: Advanced Insights")

# ─────────────────────────────────────────────
# SAVE SUMMARY JSON for report
# ─────────────────────────────────────────────
summary = {
    "dataset": {"rows": int(df.shape[0]), "columns": int(df.shape[1]),
                "date_range": f"{df['Order Date'].min().date()} to {df['Order Date'].max().date()}"},
    "financials": {
        "total_sales": round(float(df['Sales'].sum()), 2),
        "total_profit": round(float(df['Profit'].sum()), 2),
        "overall_margin_pct": round(float(df['Profit'].sum()/df['Sales'].sum()*100), 2)
    },
    "category_summary": cat_summary[['Total_Sales','Total_Profit','Profit_Margin_pct']].to_dict(),
    "models": results,
    "best_model": best_name,
    "profit_model": {"R2": profit_r2, "MAE": profit_mae}
}

with open("reports/summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 60)
print("  ALL DONE! Outputs saved to outputs/ and models/")
print("=" * 60)
