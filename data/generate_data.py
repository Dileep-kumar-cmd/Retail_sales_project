import pandas as pd
import numpy as np

np.random.seed(42)
n = 9994

categories = {
    'Furniture': ['Bookcases','Chairs','Furnishings','Tables'],
    'Office Supplies': ['Appliances','Art','Binders','Envelopes','Fasteners','Labels','Paper','Storage','Supplies'],
    'Technology': ['Accessories','Copiers','Machines','Phones']
}
regions = ['East','West','Central','South']
segments = ['Consumer','Corporate','Home Office']
ship_modes = ['Second Class','Standard Class','First Class','Same Day']
states = {
    'East':  ['New York','Pennsylvania','Ohio','Virginia','Massachusetts'],
    'West':  ['California','Washington','Oregon','Colorado','Arizona'],
    'Central':['Texas','Illinois','Michigan','Indiana','Wisconsin'],
    'South': ['Florida','North Carolina','Georgia','Tennessee','Alabama']
}

rows = []
order_num = 1
for i in range(n):
    region   = np.random.choice(regions)
    state    = np.random.choice(states[region])
    cat      = np.random.choice(list(categories.keys()))
    subcat   = np.random.choice(categories[cat])
    segment  = np.random.choice(segments)
    ship_mode= np.random.choice(ship_modes)
    order_date = pd.Timestamp('2020-01-01') + pd.Timedelta(days=int(np.random.randint(0, 365*4)))
    ship_lag   = np.random.choice([1,2,3,4,5,7], p=[0.05,0.25,0.30,0.20,0.15,0.05])
    ship_date  = order_date + pd.Timedelta(days=int(ship_lag))

    base_price = {'Furniture': np.random.uniform(50,1500),
                  'Office Supplies': np.random.uniform(5,300),
                  'Technology': np.random.uniform(30,2000)}[cat]
    quantity = int(np.random.choice([1,2,3,4,5,6], p=[0.40,0.25,0.15,0.10,0.06,0.04]))
    discount = np.random.choice([0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8],
                                 p=[0.35,0.20,0.18,0.10,0.07,0.05,0.02,0.02,0.01])
    sales    = round(base_price * quantity * (1 - discount), 2)
    margin_base = {'Furniture':0.18,'Office Supplies':0.25,'Technology':0.22}[cat]
    profit_rate = margin_base - discount * 1.1 + np.random.normal(0, 0.03)
    profit   = round(sales * profit_rate, 2)

    rows.append({
        'Row ID':       i+1,
        'Order ID':     f'CA-{order_date.year}-{100000+order_num}',
        'Order Date':   order_date.strftime('%m/%d/%Y'),
        'Ship Date':    ship_date.strftime('%m/%d/%Y'),
        'Ship Mode':    ship_mode,
        'Customer ID':  f'CG-{np.random.randint(10000,99999)}',
        'Customer Name':f'Customer_{np.random.randint(1,794)}',
        'Segment':      segment,
        'Country':      'United States',
        'City':         state.replace(' ','_')+'_City',
        'State':        state,
        'Region':       region,
        'Product ID':   f'{cat[:3].upper()}-{np.random.randint(100,999)}-{np.random.randint(10000,99999)}',
        'Category':     cat,
        'Sub-Category': subcat,
        'Product Name': f'{subcat} Model {np.random.randint(100,999)}',
        'Sales':        sales,
        'Quantity':     quantity,
        'Discount':     discount,
        'Profit':       profit
    })
    if np.random.random() > 0.7:
        order_num += 1

df = pd.DataFrame(rows)
df.to_csv('/home/claude/retail_sales_project/data/superstore_sales.csv', index=False)
print(f"Dataset created: {df.shape}")
print(df.dtypes)
