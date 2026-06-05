"""
data_loader.py
--------------
Loads, validates, and cleans the Superstore sales CSV.
Returns a clean DataFrame ready for EDA and modelling.
"""

import pandas as pd
import numpy as np


def load_and_clean(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, encoding="latin-1")

    # ── Parse dates ────────────────────────────────────────────────────────────
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Ship Date"]  = pd.to_datetime(df["Ship Date"])

    # ── Derived temporal features ───────────────────────────────────────────────
    df["Order Year"]    = df["Order Date"].dt.year
    df["Order Month"]   = df["Order Date"].dt.month
    df["Order Quarter"] = df["Order Date"].dt.quarter
    df["Days to Ship"]  = (df["Ship Date"] - df["Order Date"]).dt.days

    # ── Derived business metrics ────────────────────────────────────────────────
    df["Profit Margin"] = np.where(df["Sales"] != 0, df["Profit"] / df["Sales"], 0)
    df["Revenue Per Unit"] = df["Sales"] / df["Quantity"]

    # ── Drop exact duplicates (keep first) ──────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates()
    print(f"[loader] Rows before dedup: {before} → after: {len(df)}")

    # ── Report missings ─────────────────────────────────────────────────────────
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing):
        print(f"[loader] Missing values:\n{missing}")
    else:
        print("[loader] No missing values found.")

    print(f"[loader] Final shape: {df.shape}")
    return df


def summarise(df: pd.DataFrame) -> None:
    print("\n===== DATASET SUMMARY =====")
    print(f"Rows            : {len(df):,}")
    print(f"Date range      : {df['Order Date'].min().date()} → {df['Order Date'].max().date()}")
    print(f"Total Sales     : ${df['Sales'].sum():,.0f}")
    print(f"Total Profit    : ${df['Profit'].sum():,.0f}")
    print(f"Avg Profit Margin: {df['Profit Margin'].mean()*100:.1f}%")
    print(f"Unique Customers: {df['Customer ID'].nunique():,}")
    print(f"Unique Products : {df['Product ID'].nunique():,}")
    print(f"Categories      : {df['Category'].unique().tolist()}")
    print(f"Regions         : {df['Region'].unique().tolist()}")
