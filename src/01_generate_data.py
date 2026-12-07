"""Stage 1 - Generate a realistic, deliberately messy retail dataset.

Produces raw CSVs: customers, products, orders (with order lines).
Messy on purpose (duplicates, nulls, inconsistent casing, outliers)
so the cleaning stage has real work to do.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

N_CUSTOMERS, N_ORDERS = 3000, 25000

# ---------- customers ----------
cities = {"Bengaluru": "South", "Mumbai": "West", "Delhi": "North", "Chennai": "South",
          "Kolkata": "East", "Hyderabad": "South", "Pune": "West", "Ahmedabad": "West"}
city_list = list(cities)
customers = pd.DataFrame({
    "customer_id": np.arange(1, N_CUSTOMERS + 1),
    "age": RNG.integers(18, 70, N_CUSTOMERS),
    "gender": RNG.choice(["Male", "Female", "male", "FEMALE", None], N_CUSTOMERS, p=[.4, .4, .08, .08, .04]),
    "city": RNG.choice(city_list, N_CUSTOMERS),
    "signup_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(RNG.integers(0, 900, N_CUSTOMERS), unit="D"),
})
customers.loc[RNG.choice(N_CUSTOMERS, 40, replace=False), "age"] = np.nan

# ---------- products ----------
cats = {"Electronics": (2000, 60000), "Clothing": (300, 4000), "Home": (400, 12000),
        "Beauty": (150, 3000), "Sports": (500, 9000), "Grocery": (50, 1200)}
rows = []
for i in range(1, 201):
    cat = RNG.choice(list(cats))
    lo, hi = cats[cat]
    price = round(float(np.exp(RNG.uniform(np.log(lo), np.log(hi)))), 2)
    rows.append((i, f"{cat[:3].upper()}-{i:04d}", cat, price, round(price * RNG.uniform(.55, .85), 2)))
products = pd.DataFrame(rows, columns=["product_id", "sku", "category", "unit_price", "unit_cost"])

# ---------- orders (seasonality + growth + weekend lift) ----------
days = pd.date_range("2024-01-01", "2026-11-30")
season = 1 + 0.35 * np.isin(days.month, [10, 11, 12]) + 0.1 * np.isin(days.month, [3, 4])
trend = np.linspace(1, 1.6, len(days))
weekend = 1 + 0.2 * (days.dayofweek >= 5)
w = season * trend * weekend
w = w / w.sum()
order_dates = RNG.choice(days, N_ORDERS, p=w)

# customers: heavy-tailed activity so RFM segments are meaningful
activity = RNG.pareto(2.0, N_CUSTOMERS) + 1
activity /= activity.sum()
cust_ids = RNG.choice(customers.customer_id, N_ORDERS, p=activity)

orders = pd.DataFrame({
    "order_id": np.arange(100000, 100000 + N_ORDERS),
    "customer_id": cust_ids,
    "order_date": order_dates,
    "channel": RNG.choice(["Web", "App", "Store", "Marketplace"], N_ORDERS, p=[.35, .3, .25, .1]),
    "discount_pct": RNG.choice([0, 5, 10, 15, 20, 30], N_ORDERS, p=[.45, .15, .15, .1, .1, .05]),
    "status": RNG.choice(["Delivered", "Returned", "Cancelled"], N_ORDERS, p=[.88, .07, .05]),
})

lines = []
for oid in orders.order_id:
    for pid in RNG.choice(products.product_id, RNG.choice([1, 2, 3, 4], p=[.55, .25, .13, .07]), replace=False):
        lines.append((oid, int(pid), int(RNG.choice([1, 2, 3, 4], p=[.7, .18, .08, .04]))))
order_items = pd.DataFrame(lines, columns=["order_id", "product_id", "quantity"])

# ---------- inject dirt ----------
dup = orders.sample(120, random_state=1)
orders = pd.concat([orders, dup], ignore_index=True)
orders.loc[RNG.choice(len(orders), 60, replace=False), "channel"] = None
orders.loc[RNG.choice(len(orders), 25, replace=False), "discount_pct"] = 90          # outlier
order_items.loc[RNG.choice(len(order_items), 15, replace=False), "quantity"] = -1    # invalid
orders["order_date"] = orders["order_date"].astype(str)
orders.loc[RNG.choice(len(orders), 80, replace=False), "channel"] = "web "           # whitespace/case

customers.to_csv(RAW / "customers.csv", index=False)
products.to_csv(RAW / "products.csv", index=False)
orders.to_csv(RAW / "orders.csv", index=False)
order_items.to_csv(RAW / "order_items.csv", index=False)
print(f"customers={len(customers):,} products={len(products):,} orders={len(orders):,} items={len(order_items):,}")
