"""
eda.py
------
Exploratory Data Analysis – prints key business insights and
saves all charts to outputs/charts/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

CHART_DIR = Path(__file__).parent.parent / "outputs" / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "primary":   "#534AB7",
    "secondary": "#1D9E75",
    "accent":    "#D85A30",
    "neutral":   "#888780",
    "warn":      "#BA7517",
}
CAT_COLORS = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]]

plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.labelsize":    11,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
})


# ── helpers ────────────────────────────────────────────────────────────────────

def _save(name: str) -> None:
    path = CHART_DIR / name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [chart] saved → {path.name}")


# ── 1. Sales & Profit by Category ─────────────────────────────────────────────

def chart_category_performance(df: pd.DataFrame) -> None:
    grp = df.groupby("Category").agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Margin=("Profit Margin", "mean"),
        Orders=("Order ID", "count"),
    ).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Category Performance Overview", fontsize=15, fontweight="bold", y=1.02)

    # Sales bar
    axes[0].bar(grp["Category"], grp["Sales"] / 1e6, color=CAT_COLORS)
    axes[0].set_title("Total Sales (M$)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))

    # Profit bar
    axes[1].bar(grp["Category"], grp["Profit"] / 1e3, color=CAT_COLORS)
    axes[1].set_title("Total Profit ($K)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))

    # Margin bar
    axes[2].bar(grp["Category"], grp["Margin"] * 100, color=CAT_COLORS)
    axes[2].set_title("Avg Profit Margin (%)")
    axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))

    plt.tight_layout()
    _save("01_category_performance.png")


# ── 2. Monthly Sales Trend ─────────────────────────────────────────────────────

def chart_monthly_trend(df: pd.DataFrame) -> None:
    monthly = (
        df.groupby(["Order Year", "Order Month"])[["Sales", "Profit"]]
        .sum()
        .reset_index()
    )
    monthly["Period"] = pd.to_datetime(
        monthly[["Order Year", "Order Month"]].rename(columns={"Order Year": "year", "Order Month": "month"}).assign(day=1)
    )
    monthly = monthly.sort_values("Period")

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()

    ax1.plot(monthly["Period"], monthly["Sales"] / 1e3, color=PALETTE["primary"],
             linewidth=2.5, label="Sales")
    ax1.fill_between(monthly["Period"], monthly["Sales"] / 1e3, alpha=0.12, color=PALETTE["primary"])
    ax2.plot(monthly["Period"], monthly["Profit"] / 1e3, color=PALETTE["secondary"],
             linewidth=2, linestyle="--", label="Profit")

    ax1.set_ylabel("Sales ($K)", color=PALETTE["primary"])
    ax2.set_ylabel("Profit ($K)", color=PALETTE["secondary"])
    ax1.set_title("Monthly Sales & Profit Trend (2020–2023)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    plt.tight_layout()
    _save("02_monthly_trend.png")


# ── 3. Discount vs Profit scatter ─────────────────────────────────────────────

def chart_discount_profit(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter
    for cat, col in zip(df["Category"].unique(), CAT_COLORS):
        sub = df[df["Category"] == cat]
        axes[0].scatter(sub["Discount"], sub["Profit"], alpha=0.25, s=8,
                        color=col, label=cat)
    axes[0].axhline(0, color="red", linewidth=1.2, linestyle="--", alpha=0.6)
    axes[0].set_xlabel("Discount Rate")
    axes[0].set_ylabel("Profit ($)")
    axes[0].set_title("Discount vs Profit (by Category)")
    axes[0].legend(markerscale=2)

    # Avg profit by discount bucket
    df2 = df.copy()
    df2["Discount Band"] = pd.cut(
        df2["Discount"],
        bins=[-0.01, 0, 0.1, 0.2, 0.3, 0.5, 1.0],
        labels=["0%", "1-10%", "11-20%", "21-30%", "31-50%", ">50%"],
    )
    avg = df2.groupby("Discount Band", observed=True)["Profit Margin"].mean() * 100
    colors = ["#534AB7" if v >= 0 else "#D85A30" for v in avg.values]
    axes[1].bar(avg.index.astype(str), avg.values, color=colors)
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_xlabel("Discount Band")
    axes[1].set_ylabel("Avg Profit Margin (%)")
    axes[1].set_title("Profit Margin by Discount Level")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))

    plt.tight_layout()
    _save("03_discount_vs_profit.png")


# ── 4. Regional Performance ────────────────────────────────────────────────────

def chart_regional(df: pd.DataFrame) -> None:
    reg = df.groupby("Region").agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Orders=("Order ID", "count"),
    ).reset_index().sort_values("Sales", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    reg_colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"], PALETTE["warn"]]
    axes[0].barh(reg["Region"], reg["Sales"] / 1e6, color=reg_colors)
    axes[0].set_title("Sales by Region ($M)")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))

    axes[1].bar(reg["Region"], reg["Profit"] / 1e3, color=reg_colors)
    axes[1].set_title("Profit by Region ($K)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))

    plt.tight_layout()
    _save("04_regional_performance.png")


# ── 5. Top & Bottom Sub-Categories ────────────────────────────────────────────

def chart_subcategory(df: pd.DataFrame) -> None:
    sub = (
        df.groupby("Sub-Category")[["Sales", "Profit"]]
        .sum()
        .reset_index()
        .sort_values("Profit", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Top 8 by profit
    top = sub.head(8)
    axes[0].barh(top["Sub-Category"], top["Profit"] / 1e3, color=PALETTE["secondary"])
    axes[0].set_title("Top 8 Sub-Categories by Profit")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
    axes[0].invert_yaxis()

    # Bottom 5
    bot = sub.tail(5)
    axes[1].barh(bot["Sub-Category"], bot["Profit"] / 1e3, color=PALETTE["accent"])
    axes[1].set_title("Bottom 5 Sub-Categories (Losses)")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
    axes[1].invert_yaxis()

    plt.tight_layout()
    _save("05_subcategory_profit.png")


# ── 6. Customer Segment Analysis ──────────────────────────────────────────────

def chart_segment(df: pd.DataFrame) -> None:
    seg = df.groupby("Segment").agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Customers=("Customer ID", "nunique"),
        AvgOrderValue=("Sales", "mean"),
    ).reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    seg_colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]]

    axes[0, 0].pie(seg["Sales"], labels=seg["Segment"], colors=seg_colors,
                   autopct="%1.1f%%", startangle=140)
    axes[0, 0].set_title("Sales Share by Segment")

    axes[0, 1].bar(seg["Segment"], seg["Profit"] / 1e3, color=seg_colors)
    axes[0, 1].set_title("Total Profit by Segment ($K)")
    axes[0, 1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))

    axes[1, 0].bar(seg["Segment"], seg["Customers"], color=seg_colors)
    axes[1, 0].set_title("Unique Customers per Segment")

    axes[1, 1].bar(seg["Segment"], seg["AvgOrderValue"], color=seg_colors)
    axes[1, 1].set_title("Avg Order Value by Segment ($)")
    axes[1, 1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}"))

    plt.suptitle("Customer Segment Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save("06_segment_analysis.png")


# ── 7. Correlation Heatmap ─────────────────────────────────────────────────────

def chart_correlation(df: pd.DataFrame) -> None:
    cols = ["Sales", "Quantity", "Discount", "Profit", "Profit Margin",
            "Days to Ship", "Revenue Per Unit"]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", ax=ax,
                cmap="RdYlGn", center=0, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("07_correlation_heatmap.png")


# ── 8. Yearly Growth ──────────────────────────────────────────────────────────

def chart_yearly_growth(df: pd.DataFrame) -> None:
    yr = df.groupby("Order Year").agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Orders=("Order ID", "count"),
    ).reset_index()
    yr["Sales Growth %"] = yr["Sales"].pct_change() * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = yr["Order Year"].astype(str)

    axes[0].bar(x, yr["Sales"] / 1e6, color=PALETTE["primary"])
    axes[0].plot(x, yr["Sales"] / 1e6, color=PALETTE["accent"], marker="o", linewidth=2)
    axes[0].set_title("Annual Sales ($M)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:.1f}M"))

    bar_colors = [PALETTE["secondary"] if v >= 0 else PALETTE["accent"]
                  for v in yr["Sales Growth %"].fillna(0)]
    axes[1].bar(x, yr["Sales Growth %"].fillna(0), color=bar_colors)
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_title("YoY Sales Growth (%)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    plt.tight_layout()
    _save("08_yearly_growth.png")


# ── Run all ───────────────────────────────────────────────────────────────────

def run_all_eda(df: pd.DataFrame) -> None:
    print("\n[EDA] Generating charts …")
    chart_category_performance(df)
    chart_monthly_trend(df)
    chart_discount_profit(df)
    chart_regional(df)
    chart_subcategory(df)
    chart_segment(df)
    chart_correlation(df)
    chart_yearly_growth(df)
    print("[EDA] All charts saved.")
