"""Stage 2 - ETL: clean raw CSVs, validate, load into a SQLite warehouse (star schema)."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

customers = pd.read_csv(RAW / "customers.csv", parse_dates=["signup_date"])
products = pd.read_csv(RAW / "products.csv")
orders = pd.read_csv(RAW / "orders.csv")
items = pd.read_csv(RAW / "order_items.csv")

log = []

# --- customers ---
REGION_MAP = {
    "Bengaluru": "South", "Chennai": "South", "Hyderabad": "South",
    "Mumbai": "West", "Pune": "West", "Ahmedabad": "West",
    "Delhi": "North", "Kolkata": "East",
}
customers["gender"] = customers["gender"].str.strip().str.title().fillna("Unknown")
customers["city"] = customers["city"].str.strip().str.title()
customers["region"] = customers["city"].map(REGION_MAP).fillna("Other")
n_age_null = int(customers.age.isna().sum())
log.append(f"customers: age nulls filled with median ({n_age_null})")
customers["age"] = customers["age"].fillna(customers["age"].median()).astype(int)

# --- orders ---
n0 = len(orders)
orders = orders.drop_duplicates(subset="order_id")
log.append(f"orders: removed {n0 - len(orders)} duplicate order_ids")
orders["channel"] = orders["channel"].str.strip().str.title().fillna("Unknown")
bad_disc = (orders.discount_pct > 50).sum()
orders.loc[orders.discount_pct > 50, "discount_pct"] = orders["discount_pct"].median()
log.append(f"orders: capped {bad_disc} impossible discounts (>50%) to median")
orders["order_date"] = pd.to_datetime(orders["order_date"])

# --- items ---
bad_q = (items.quantity <= 0).sum()
items = items[items.quantity > 0]
log.append(f"order_items: dropped {bad_q} rows with non-positive quantity")

# --- referential integrity ---
assert orders.customer_id.isin(customers.customer_id).all()
items = items[items.order_id.isin(orders.order_id)]
assert items.product_id.isin(products.product_id).all()

# --- fact table ---
fact = (items.merge(products, on="product_id")
             .merge(orders, on="order_id")
             .merge(customers[["customer_id", "age", "gender", "city", "region"]], on="customer_id"))
fact["gross_revenue"] = fact.unit_price * fact.quantity
fact["net_revenue"] = fact.gross_revenue * (1 - fact.discount_pct / 100)
fact["cost"] = fact.unit_cost * fact.quantity
fact["profit"] = fact.net_revenue - fact.cost
fact["order_month"] = fact.order_date.dt.to_period("M").astype(str)

fact.to_csv(PROC / "fact_sales.csv", index=False)

# --- load SQLite warehouse ---
db = PROC / "retail.db"
if db.exists():
    db.unlink()
with sqlite3.connect(db) as con:
    customers.assign(signup_date=customers.signup_date.astype(str)).to_sql("dim_customer", con, index=False)
    products.to_sql("dim_product", con, index=False)
    orders.assign(order_date=orders.order_date.dt.strftime("%Y-%m-%d")).to_sql("fact_orders", con, index=False)
    items.to_sql("fact_order_items", con, index=False)
    con.execute("CREATE INDEX ix_o_cust ON fact_orders(customer_id)")
    con.execute("CREATE INDEX ix_i_order ON fact_order_items(order_id)")

(ROOT / "reports").mkdir(parents=True, exist_ok=True)
(ROOT / "reports" / "cleaning_log.txt").write_text("\n".join(log), encoding="utf-8")
print("\n".join(log))
print(f"fact rows: {len(fact):,}  | warehouse: {db.name}")
