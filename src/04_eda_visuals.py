"""Stage 4 - Exploratory data analysis and static visualisations (matplotlib + seaborn)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from paths import get_source_config

_, proc_dir, rep_dir, cur = get_source_config()
FIG = rep_dir / "figures"
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(proc_dir / "fact_sales.csv", parse_dates=["order_date"])
ok = df[df.status == "Delivered"]

sns.set_theme(style="whitegrid", palette="deep")

def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.close()

# 1 monthly revenue trend
m = ok.groupby("order_month").net_revenue.sum() / 1e6
fig, ax = plt.subplots(figsize=(10, 4))
m.plot(ax=ax, marker="o"); ax.set(title="Monthly net revenue (Delivered orders)", ylabel=f"{cur} millions", xlabel="")
ax.tick_params(axis="x", rotation=60); save("01_monthly_revenue.png")

# 2 revenue and margin by category
cat = ok.groupby("category").agg(rev=("net_revenue", "sum"), profit=("profit", "sum"))
cat["margin_pct"] = 100 * cat.profit / cat.rev
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
(cat.rev / 1e6).sort_values().plot.barh(ax=axes[0], title=f"Revenue by category ({cur}M)")
cat.margin_pct.sort_values().plot.barh(ax=axes[1], title="Profit margin % by category", color="seagreen")
save("02_category.png")

# 3 channel x weekday heatmap
ok = ok.assign(weekday=ok.order_date.dt.day_name())
pv = ok.pivot_table(index="channel", columns="weekday", values="net_revenue", aggfunc="sum") / 1e6
pv = pv.reindex(columns=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
fig, ax = plt.subplots(figsize=(9, 3.5))
sns.heatmap(pv, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax); ax.set_title(f"Revenue ({cur}M) by channel and weekday")
save("03_channel_weekday_heatmap.png")

# 4 order value distribution (log) and outliers
ov = ok.groupby("order_id").net_revenue.sum()
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(ov, bins=60, log_scale=True, ax=ax); ax.set(title="Order value distribution (log scale)", xlabel=f"{cur} per order")
save("04_order_value_dist.png")

# 5 correlation matrix
num_cols = [c for c in ["quantity", "unit_price", "discount_pct", "age", "net_revenue", "profit"] if ok[c].notna().any() and ok[c].nunique() > 1]
num = ok[num_cols]
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax); ax.set_title("Correlation matrix")
save("05_correlation.png")

# 6 revenue by city and segment/gender (top 10 cities)
top_cities = ok.groupby("city").net_revenue.sum().nlargest(10).index
sub_c = ok[ok.city.isin(top_cities)]
fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(data=sub_c.groupby(["city", "gender"]).net_revenue.sum().div(1e6).reset_index(),
            x="city", y="net_revenue", hue="gender", ax=ax)
ax.set(title=f"Revenue by top cities and segment ({cur}M)", ylabel=f"{cur}M"); ax.tick_params(axis="x", rotation=30)
save("06_city_gender.png")

print("Saved", len(list(FIG.glob("*.png"))), "figures")
print(f"Total net revenue {cur}{ok.net_revenue.sum()/1e6:.2f}M | margin {100*ok.profit.sum()/ok.net_revenue.sum():.1f}% | orders {ok.order_id.nunique():,}")
