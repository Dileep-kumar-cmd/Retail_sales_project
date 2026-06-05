"""
features.py
-----------
Builds the feature matrix (X) and target vectors (y_sales, y_profit)
for the prediction models.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


CATEGORICAL_COLS = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode"]
NUMERIC_FEATURES = ["Quantity", "Discount", "Order Month", "Order Quarter",
                    "Order Year", "Days to Ship"]
TARGET_SALES  = "Sales"
TARGET_PROFIT = "Profit"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a modelling-ready DataFrame with encoded categoricals."""
    feat_df = df.copy()

    # Label-encode categoricals
    le = LabelEncoder()
    for col in CATEGORICAL_COLS:
        feat_df[col + "_enc"] = le.fit_transform(feat_df[col].astype(str))

    encoded_cols = [c + "_enc" for c in CATEGORICAL_COLS]
    feature_cols = encoded_cols + NUMERIC_FEATURES

    X = feat_df[feature_cols].copy()
    y_sales  = feat_df[TARGET_SALES].values
    y_profit = feat_df[TARGET_PROFIT].values

    X.columns = CATEGORICAL_COLS + NUMERIC_FEATURES   # cleaner names

    print(f"[features] X shape: {X.shape}")
    print(f"[features] Features: {X.columns.tolist()}")
    return X, y_sales, y_profit, feature_cols
