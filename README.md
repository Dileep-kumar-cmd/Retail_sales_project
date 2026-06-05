# Retail Sales Data Project

End-to-end data science project on retail sales data (Finance, Health, Retail track).

## Project Structure

```
retail_sales_project/
├── data/
│   ├── generate_data.py          # Dataset generator script
│   └── superstore_sales.csv      # Raw dataset (9,994 orders)
├── outputs/
│   ├── 01_executive_dashboard.png
│   ├── 02_subcategory_analysis.png
│   ├── 03_discount_correlation.png
│   ├── 04_growth_segment.png
│   ├── 05_model_comparison.png
│   ├── 06_feature_importance.png
│   └── 07_advanced_insights.png
├── models/
│   ├── sales_model.pkl            # Gradient Boosting — Sales
│   ├── profit_model.pkl           # Gradient Boosting — Profit
│   └── label_encoders.pkl         # Fitted LabelEncoders
├── reports/
│   ├── final_report.html          # Full HTML report with charts
│   └── summary.json               # Key metrics in JSON
├── analysis.py                    # Main end-to-end script
├── predict.py                     # Inference script (new orders)
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python analysis.py        # Runs full pipeline
python predict.py         # Run sample predictions
```

## Results Summary

| Model              | R² (Sales) | MAE ($) |
|--------------------|-----------|---------|
| Linear Regression  | 0.279     | 936     |
| Ridge Regression   | 0.279     | 936     |
| Random Forest      | 0.558     | 603     |
| Gradient Boosting  | **0.560** | **611** |

**Profit model R² = 0.672** — strong predictor of order profitability.

## Key Findings

1. **Technology** drives 51.7% of revenue at 7.8% margin
2. **Office Supplies** is the most efficient category (10.6% margin)
3. **Furniture** is the weakest — only 3.3% margin due to heavy discounting
4. **Discounts above 30%** consistently produce negative profit
5. **Discount** and **Sub-Category** are the top two predictive features

## Tech Stack

- Python 3.10+
- pandas, numpy — data manipulation
- matplotlib, seaborn — visualisation
- scikit-learn — ML models
- joblib — model persistence
