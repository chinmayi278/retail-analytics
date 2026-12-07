"""Stage 5 - Statistical inference: hypothesis tests, A/B style comparison, regression."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "fact_sales.csv", parse_dates=["order_date"])
ok = df[df.status == "Delivered"]
orders = ok.groupby("order_id").agg(rev=("net_revenue", "sum"), disc=("discount_pct", "first"),
                                    channel=("channel", "first"), age=("age", "first"),
                                    n_items=("quantity", "sum"), month=("order_date", lambda s: s.dt.month.iloc[0]))
lines = []

# 1. Welch t-test: do discounted orders have different order value?
a, b = orders[orders.disc > 0].rev, orders[orders.disc == 0].rev
t, p = stats.ttest_ind(a, b, equal_var=False)
lines.append(f"T-TEST discounted vs full-price order value: mean {a.mean():,.0f} vs {b.mean():,.0f}, t={t:.2f}, p={p:.4f}")

# 2. Mann-Whitney (robust, revenue is heavy-tailed)
u, p = stats.mannwhitneyu(a, b)
lines.append(f"MANN-WHITNEY same comparison: U={u:,.0f}, p={p:.4f}")

# 3. ANOVA across channels (log revenue)
groups = [np.log1p(g.rev.values) for _, g in orders.groupby("channel")]
f, p = stats.f_oneway(*groups)
lines.append(f"ANOVA log order value across channels: F={f:.2f}, p={p:.4f}")

# 4. Chi-square: status vs channel
raw = df.drop_duplicates("order_id")
ct = pd.crosstab(raw.channel, raw.status)
chi, p, dof, _ = stats.chi2_contingency(ct)
lines.append(f"CHI-SQUARE order status vs channel: chi2={chi:.2f}, dof={dof}, p={p:.4f}")

# 5. Confidence interval for mean order value (bootstrap)
rng = np.random.default_rng(0)
boot = [rng.choice(orders.rev.values, len(orders)).mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
lines.append(f"BOOTSTRAP 95% CI mean order value: ₹{lo:,.0f} - ₹{hi:,.0f}")

# 6. OLS regression
orders["log_rev"] = np.log1p(orders.rev)
m = smf.ols("log_rev ~ disc + age + n_items + C(channel)", data=orders).fit()
lines.append("\nOLS: log(order value) ~ discount + age + items + channel")
lines.append(m.summary().tables[1].as_text())
lines.append(f"R-squared = {m.rsquared:.3f}")

out = "\n".join(lines)
(ROOT / "reports").mkdir(parents=True, exist_ok=True)
(ROOT / "reports" / "statistics_report.txt").write_text(out, encoding="utf-8")
print(out)
