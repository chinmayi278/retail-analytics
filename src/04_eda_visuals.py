"""Stage 4 - Exploratory data analysis and static visualisations (matplotlib + seaborn)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data" / "processed" / "fact_sales.csv", parse_dates=["order_date"])
ok = df[df.status == "Delivered"]

sns.set_theme(style="whitegrid", palette="deep")

def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.close()

# 1 monthly revenue trend
m = ok.groupby("order_month").net_revenue.sum() / 1e6
fig, ax = plt.subplots(figsize=(10, 4))
m.plot(ax=ax, marker="o"); ax.set(title="Monthly net revenue (Delivered orders)", ylabel="₹ millions", xlabel="")
ax.tick_params(axis="x", rotation=60); save("01_monthly_revenue.png")

# 2 revenue and margin by category
cat = ok.groupby("category").agg(rev=("net_revenue", "sum"), profit=("profit", "sum"))
cat["margin_pct"] = 100 * cat.profit / cat.rev
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
(cat.rev / 1e6).sort_values().plot.barh(ax=axes[0], title="Revenue by category (₹M)")
cat.margin_pct.sort_values().plot.barh(ax=axes[1], title="Profit margin % by category", color="seagreen")
save("02_category.png")

# 3 channel x weekday heatmap
ok = ok.assign(weekday=ok.order_date.dt.day_name())
pv = ok.pivot_table(index="channel", columns="weekday", values="net_revenue", aggfunc="sum") / 1e6
pv = pv[["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]]
fig, ax = plt.subplots(figsize=(9, 3.5))
sns.heatmap(pv, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax); ax.set_title("Revenue (₹M) by channel and weekday")
save("03_channel_weekday_heatmap.png")

# 4 order value distribution (log) and outliers
ov = ok.groupby("order_id").net_revenue.sum()
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(ov, bins=60, log_scale=True, ax=ax); ax.set(title="Order value distribution (log scale)", xlabel="₹ per order")
save("04_order_value_dist.png")

# 5 correlation matrix
num = ok[["quantity", "unit_price", "discount_pct", "age", "net_revenue", "profit"]]
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax); ax.set_title("Correlation matrix")
save("05_correlation.png")

# 6 revenue by city and gender
fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(data=ok.groupby(["city", "gender"]).net_revenue.sum().div(1e6).reset_index(),
            x="city", y="net_revenue", hue="gender", ax=ax)
ax.set(title="Revenue by city and gender (₹M)", ylabel="₹M"); ax.tick_params(axis="x", rotation=30)
save("06_city_gender.png")

print("Saved", len(list(FIG.glob("*.png"))), "figures")
print(f"Total net revenue ₹{ok.net_revenue.sum()/1e6:.1f}M | margin {100*ok.profit.sum()/ok.net_revenue.sum():.1f}% | orders {ok.order_id.nunique():,}")
