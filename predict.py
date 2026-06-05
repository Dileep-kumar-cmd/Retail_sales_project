"""
predict.py — Use trained models to predict Sales and Profit for new orders.
"""
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

sales_model  = joblib.load("models/sales_model.pkl")
profit_model = joblib.load("models/profit_model.pkl")
le_dict      = joblib.load("models/label_encoders.pkl")

def predict_order(category, sub_category, region, segment, ship_mode,
                  quantity, discount, order_month, order_quarter,
                  order_year, days_to_ship):
    """
    Predict Sales and Profit for a single order.

    Example:
        predict_order("Technology", "Phones", "West", "Consumer",
                      "Standard Class", 2, 0.1, 6, 2, 2024, 5)
    """
    row = {
        'Category':      category,
        'Sub-Category':  sub_category,
        'Region':        region,
        'Segment':       segment,
        'Ship Mode':     ship_mode,
        'Quantity':      quantity,
        'Discount':      discount,
        'Order Month':   order_month,
        'Order Quarter': order_quarter,
        'Order Year':    order_year,
        'Days to Ship':  days_to_ship
    }
    df = pd.DataFrame([row])
    cat_cols = ['Category','Sub-Category','Region','Segment','Ship Mode']
    for col in cat_cols:
        le = le_dict[col]
        df[col] = le.transform(df[col])

    features = ['Category','Sub-Category','Region','Segment','Ship Mode',
                'Quantity','Discount','Order Month','Order Quarter',
                'Order Year','Days to Ship']

    pred_sales  = sales_model.predict(df[features])[0]
    pred_profit = profit_model.predict(df[features])[0]
    margin      = pred_profit / pred_sales * 100 if pred_sales > 0 else 0

    print(f"\n{'─'*40}")
    print(f"  Order: {quantity}x {sub_category} ({category})")
    print(f"  Discount: {discount*100:.0f}%  |  Region: {region}")
    print(f"{'─'*40}")
    print(f"  Predicted Sales  : ${pred_sales:>10,.2f}")
    print(f"  Predicted Profit : ${pred_profit:>10,.2f}")
    print(f"  Predicted Margin : {margin:>9.1f}%")
    print(f"{'─'*40}")
    return pred_sales, pred_profit


if __name__ == "__main__":
    print("=" * 50)
    print("  RETAIL SALES — PREDICTION DEMO")
    print("=" * 50)

    # Sample order 1 — low discount Technology
    predict_order("Technology", "Phones", "West", "Consumer",
                  "Standard Class", 2, 0.0, 6, 2, 2024, 5)

    # Sample order 2 — heavy discount Furniture
    predict_order("Furniture", "Tables", "Central", "Corporate",
                  "Second Class", 1, 0.5, 3, 1, 2024, 4)

    # Sample order 3 — Office Supplies, no discount
    predict_order("Office Supplies", "Binders", "East", "Home Office",
                  "First Class", 3, 0.0, 11, 4, 2024, 2)

    print("\nModels loaded from models/ directory.")
    print("Call predict_order() with your own values to score new orders.\n")
