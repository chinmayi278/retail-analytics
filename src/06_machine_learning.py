"""Stage 6 - Machine learning:
   (a) RFM customer segmentation with K-Means
   (b) Churn prediction (Random Forest + Logistic Regression baseline)
   (c) Revenue forecasting (Holt-Winters exponential smoothing, validated on a hold-out)
"""
from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, silhouette_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FIG, PROC = ROOT / "reports" / "figures", ROOT / "data" / "processed"
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(PROC / "fact_sales.csv", parse_dates=["order_date"])
ok = df[df.status == "Delivered"]
report = []

# ---------------- (a) RFM + KMeans ----------------
snap = ok.order_date.max() + pd.Timedelta(days=1)
rfm = ok.groupby("customer_id").agg(recency=("order_date", lambda s: (snap - s.max()).days),
                                    frequency=("order_id", "nunique"),
                                    monetary=("net_revenue", "sum"))
X = StandardScaler().fit_transform(np.log1p(rfm))
scores = {k: silhouette_score(X, KMeans(k, n_init=10, random_state=0).fit_predict(X)) for k in range(3, 7)}  # k>=3: k=2 is too coarse for marketing use
best_k = max(scores, key=scores.get)
rfm["cluster"] = KMeans(best_k, n_init=10, random_state=0).fit_predict(X)
profile = rfm.groupby("cluster").agg(customers=("monetary", "size"), recency=("recency", "mean"),
                                     frequency=("frequency", "mean"), monetary=("monetary", "mean")).round(1)
# human-readable labels by monetary rank
def label(r):
    """Rule-based naming from cluster means so labels match behaviour."""
    if r.recency <= 60 and r.frequency >= profile.frequency.median() * 1.5: return "Champions"
    if r.recency <= 60: return "Promising"
    if r.recency <= 220: return "At risk"
    return "Hibernating"
names = {c: label(r) for c, r in profile.iterrows()}
if len(set(names.values())) < len(names):  # keep names unique if two clusters collide
    names = {c: f"{n} ({c})" if list(names.values()).count(n) > 1 else n for c, n in names.items()}
rfm["segment"] = rfm.cluster.map(names)
profile["segment"] = profile.index.map(names)
cust_meta = ok.groupby("customer_id").agg(
    city=("city", "first"),
    region=("region", "first") if "region" in ok.columns else ("city", "first"),
    gender=("gender", "first"),
    age=("age", "first"),
    avg_discount=("discount_pct", "mean"),
    n_categories=("category", "nunique"),
    tenure_days=("order_date", lambda s: int((snap - s.min()).days)),
)
rfm = rfm.join(cust_meta)
report.append(f"RFM/KMeans: best k={best_k} (silhouette {scores[best_k]:.3f})\n{profile.to_string()}")

fig, ax = plt.subplots(figsize=(7, 5))
for seg, g in rfm.groupby("segment"):
    ax.scatter(g.frequency, g.monetary, s=10, alpha=.6, label=seg)
ax.set(xscale="log", yscale="log", xlabel="Frequency (orders)", ylabel="Monetary (₹)", title="Customer segments (RFM + K-Means)")
ax.legend(); plt.tight_layout(); plt.savefig(FIG / "07_rfm_segments.png", dpi=130); plt.close()

# ---------------- (b) Churn model ----------------
# Features from history before cutoff; label = no purchase in the following 90 days
cutoff = ok.order_date.max() - pd.Timedelta(days=90)
hist, future = ok[ok.order_date <= cutoff], ok[ok.order_date > cutoff]
feat = hist.groupby("customer_id").agg(
    recency=("order_date", lambda s: (cutoff - s.max()).days),
    frequency=("order_id", "nunique"), monetary=("net_revenue", "sum"),
    avg_discount=("discount_pct", "mean"), n_categories=("category", "nunique"),
    age=("age", "first"))
feat["tenure_days"] = (cutoff - hist.groupby("customer_id").order_date.min()).dt.days
feat["churned"] = (~feat.index.isin(future.customer_id)).astype(int)
Xtr, Xte, ytr, yte = train_test_split(feat.drop(columns="churned"), feat.churned, test_size=.25,
                                      stratify=feat.churned, random_state=0)
scaler = StandardScaler().fit(Xtr)
lr = LogisticRegression(max_iter=2000).fit(scaler.transform(Xtr), ytr)
auc_lr = roc_auc_score(yte, lr.predict_proba(scaler.transform(Xte))[:, 1])
rf = RandomForestClassifier(300, max_depth=6, class_weight="balanced", random_state=0).fit(Xtr, ytr)
auc_rf = roc_auc_score(yte, rf.predict_proba(Xte)[:, 1])
imp = pd.Series(rf.feature_importances_, Xtr.columns).sort_values()

# Score current active customer base for dashboard retention insights
cur_X = rfm[Xtr.columns]
if auc_lr >= auc_rf:
    rfm["churn_prob"] = lr.predict_proba(scaler.transform(cur_X))[:, 1].round(3)
else:
    rfm["churn_prob"] = rf.predict_proba(cur_X)[:, 1].round(3)
rfm.to_csv(PROC / "customer_segments.csv")
imp.rename("importance").to_csv(PROC / "churn_importance.csv", header=True)

report.append(f"\nCHURN: base rate {feat.churned.mean():.1%} | AUC logistic={auc_lr:.3f}  random-forest={auc_rf:.3f}\n"
              + classification_report(yte, rf.predict(Xte)) + "\nFeature importance:\n" + imp.round(3).to_string())
fig, ax = plt.subplots(figsize=(6, 4)); imp.plot.barh(ax=ax, title="Churn model - feature importance")
plt.tight_layout(); plt.savefig(FIG / "08_churn_importance.png", dpi=130); plt.close()

# ---------------- (c) Forecast ----------------
ts = ok.set_index("order_date").net_revenue.resample("MS").sum()
ts = ts[:-1] if ts.index[-1].day == 1 and len(ts) > 1 and ok.order_date.max().day < 28 else ts
train, test = ts[:-6], ts[-6:]
hw = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit()
mape = mean_absolute_percentage_error(test, hw.forecast(6))
final = ExponentialSmoothing(ts, trend="add", seasonal="add", seasonal_periods=12).fit()
fc = final.forecast(6)
resid_std = float(np.std(final.resid, ddof=1))
horizons = np.sqrt(np.arange(1, len(fc) + 1))
margin_95 = 1.96 * resid_std * horizons
pd.DataFrame({
    "month": fc.index.strftime("%Y-%m"),
    "forecast_revenue": fc.round(0).values,
    "lower_95": np.maximum(0, (fc.values - margin_95)).round(0),
    "upper_95": (fc.values + margin_95).round(0),
    "holdout_mape": round(float(mape) * 100, 2),
}).to_csv(PROC / "forecast.csv", index=False)
report.append(f"\nFORECAST: Holt-Winters hold-out MAPE (last 6 months) = {mape:.1%}\n{fc.round(0).to_string()}")
fig, ax = plt.subplots(figsize=(10, 4))
(ts / 1e6).plot(ax=ax, label="Actual"); (fc / 1e6).plot(ax=ax, label="Forecast", linestyle="--", marker="o")
ax.set(title="Monthly revenue forecast (₹M)", xlabel=""); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "09_forecast.png", dpi=130); plt.close()

(ROOT / "reports").mkdir(parents=True, exist_ok=True)
(ROOT / "reports" / "ml_report.txt").write_text("\n".join(report), encoding="utf-8")
print("\n".join(report))
