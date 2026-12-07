"""Stage 1b/2 (Kaggle) - Load and clean Kaggle Sample Superstore into the unified star schema."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

from paths import ROOT, get_source_config

DATASET_SLUG = "vivek468/superstore-dataset-final"
LOCAL_CSV = ROOT / "data" / "kaggle" / "Sample - Superstore.csv"


def load_raw_superstore() -> pd.DataFrame:
    """Read local Kaggle Superstore CSV or fetch via kagglehub if absent."""
    if LOCAL_CSV.exists():
        return pd.read_csv(LOCAL_CSV, encoding="latin1")
    import kagglehub

    dl_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
    csv_path = next(dl_dir.glob("*.csv"))
    LOCAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path, encoding="latin1")
    df.to_csv(LOCAL_CSV, index=False)
    return df


def main() -> None:
    _, proc_dir, rep_dir, _ = get_source_config()
    raw = load_raw_superstore()
    log = [f"source: Kaggle ({DATASET_SLUG}), raw rows: {len(raw):,}"]

    n0 = len(raw)
    df = raw.drop_duplicates(subset=["Order ID", "Product ID", "Row ID"]).copy()
    if len(df) != n0:
        log.append(f"superstore: dropped {n0 - len(df)} exact duplicate rows")

    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0).astype(int)
    bad_q = int((df["Quantity"] <= 0).sum())
    df = df[df["Quantity"] > 0].copy()
    log.append(f"superstore: dropped {bad_q} rows with non-positive quantity")

    df["Discount"] = pd.to_numeric(df["Discount"], errors="coerce").fillna(0.0).clip(0.0, 0.99)
    df["discount_pct"] = (df["Discount"] * 100).round(2)
    df["net_revenue"] = pd.to_numeric(df["Sales"], errors="coerce").fillna(0.0)
    df["profit"] = pd.to_numeric(df["Profit"], errors="coerce").fillna(0.0)
    df["cost"] = df["net_revenue"] - df["profit"]
    df["gross_revenue"] = np.where(
        df["Discount"] < 1.0,
        df["net_revenue"] / (1.0 - df["Discount"]),
        df["net_revenue"],
    )
    df["unit_price"] = (df["gross_revenue"] / df["Quantity"]).round(2)
    df["unit_cost"] = (df["cost"] / df["Quantity"]).round(2)

    fact = pd.DataFrame({
        "order_id": df["Order ID"].astype(str),
        "product_id": df["Product ID"].astype(str),
        "quantity": df["Quantity"],
        "sku": df["Product Name"].astype(str).str.strip(),
        "category": df["Category"].astype(str).str.strip(),
        "sub_category": df["Sub-Category"].astype(str).str.strip(),
        "unit_price": df["unit_price"],
        "unit_cost": df["unit_cost"],
        "customer_id": df["Customer ID"].astype(str),
        "customer_name": df["Customer Name"].astype(str).str.strip(),
        "order_date": df["Order Date"],
        "channel": df["Ship Mode"].astype(str).str.strip(),
        "discount_pct": df["discount_pct"],
        "status": "Delivered",
        "age": np.nan,
        "gender": df["Segment"].astype(str).str.strip(),
        "city": df["City"].astype(str).str.strip(),
        "state": df["State"].astype(str).str.strip(),
        "region": df["Region"].astype(str).str.strip(),
        "gross_revenue": df["gross_revenue"].round(2),
        "net_revenue": df["net_revenue"].round(2),
        "cost": df["cost"].round(2),
        "profit": df["profit"].round(2),
        "order_month": df["Order Date"].dt.to_period("M").astype(str),
    })

    fact.to_csv(proc_dir / "fact_sales.csv", index=False)

    # Normalized star-schema tables for SQLite warehouse
    customers = (
        fact.sort_values("order_date")
        .groupby("customer_id", as_index=False)
        .agg(
            age=("age", "first"),
            gender=("gender", "first"),
            city=("city", "first"),
            region=("region", "first"),
            signup_date=("order_date", "min"),
        )
    )
    products = (
        fact.groupby("product_id", as_index=False)
        .agg(
            sku=("sku", "first"),
            category=("category", "first"),
            unit_price=("unit_price", "mean"),
            unit_cost=("unit_cost", "mean"),
        )
    )
    orders = (
        fact.groupby("order_id", as_index=False)
        .agg(
            customer_id=("customer_id", "first"),
            order_date=("order_date", "first"),
            channel=("channel", "first"),
            discount_pct=("discount_pct", "mean"),
            status=("status", "first"),
        )
    )
    items = fact[["order_id", "product_id", "quantity"]].copy()

    db = proc_dir / "retail.db"
    if db.exists():
        db.unlink()
    with sqlite3.connect(db) as con:
        customers.assign(signup_date=customers.signup_date.dt.strftime("%Y-%m-%d")).to_sql("dim_customer", con, index=False)
        products.to_sql("dim_product", con, index=False)
        orders.assign(order_date=orders.order_date.dt.strftime("%Y-%m-%d")).to_sql("fact_orders", con, index=False)
        items.to_sql("fact_order_items", con, index=False)
        con.execute("CREATE INDEX ix_o_cust ON fact_orders(customer_id)")
        con.execute("CREATE INDEX ix_i_order ON fact_order_items(order_id)")

    log.append(
        f"loaded: {len(customers):,} customers | {len(products):,} products | "
        f"{len(orders):,} orders | {len(fact):,} fact rows"
    )
    (rep_dir / "cleaning_log.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))
    print(f"fact rows: {len(fact):,}  | warehouse: {db.name}")


if __name__ == "__main__":
    main()
