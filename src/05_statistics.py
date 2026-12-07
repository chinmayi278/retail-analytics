"""Stage 5 - Statistical inference: hypothesis tests, A/B style comparison, regression."""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

from paths import get_source_config

_, proc_dir, rep_dir, cur = get_source_config()
df = pd.read_csv(proc_dir / "fact_sales.csv", parse_dates=["order_date"])
ok = df[df.status == "Delivered"]
has_age = ok["age"].notna().all() and ok["age"].nunique() > 1

agg_spec = dict(
    rev=("net_revenue", "sum"),
    disc=("discount_pct", "first"),
    channel=("channel", "first"),
    n_items=("quantity", "sum"),
    month=("order_date", lambda s: s.dt.month.iloc[0]),
)
if has_age:
    agg_spec["age"] = ("age", "first")

orders = ok.groupby("order_id").agg(**agg_spec)
lines = []

# 1. Welch t-test: do discounted orders have different order value?
a, b = orders[orders.disc > 0].rev, orders[orders.disc == 0].rev
t, p = stats.ttest_ind(a, b, equal_var=False)
lines.append(f"T-TEST discounted vs full-price order value: mean {cur}{a.mean():,.0f} vs {cur}{b.mean():,.0f}, t={t:.2f}, p={p:.4f}")

# 2. Mann-Whitney (robust, revenue is heavy-tailed)
u, p = stats.mannwhitneyu(a, b)
lines.append(f"MANN-WHITNEY same comparison: U={u:,.0f}, p={p:.4f}")

# 3. ANOVA across channels (log revenue)
groups = [np.log1p(np.maximum(0, g.rev.values)) for _, g in orders.groupby("channel")]
f, p = stats.f_oneway(*groups)
lines.append(f"ANOVA log order value across channels: F={f:.2f}, p={p:.4f}")

# 4. Chi-square: status vs channel
raw = df.drop_duplicates("order_id")
ct = pd.crosstab(raw.channel, raw.status)
if ct.shape[1] >= 2:
    chi, p, dof, _ = stats.chi2_contingency(ct)
    lines.append(f"CHI-SQUARE order status vs channel: chi2={chi:.2f}, dof={dof}, p={p:.4f}")
else:
    lines.append(f"CHI-SQUARE order status vs channel: skipped (single status: {ct.columns[0]})")

# 5. Confidence interval for mean order value (bootstrap)
rng = np.random.default_rng(0)
boot = [rng.choice(orders.rev.values, len(orders)).mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
lines.append(f"BOOTSTRAP 95% CI mean order value: {cur}{lo:,.0f} - {cur}{hi:,.0f}")

# 6. OLS regression
orders["log_rev"] = np.log1p(np.maximum(0, orders.rev))
terms = ["disc", "n_items", "C(channel)"] + (["age"] if has_age else [])
formula = "log_rev ~ " + " + ".join(terms)
m = smf.ols(formula, data=orders).fit()
lines.append(f"\nOLS: {formula}")
lines.append(m.summary().tables[1].as_text())
lines.append(f"R-squared = {m.rsquared:.3f}")

out = "\n".join(lines)
rep_dir.mkdir(parents=True, exist_ok=True)
(rep_dir / "statistics_report.txt").write_text(out, encoding="utf-8")
print(out)
