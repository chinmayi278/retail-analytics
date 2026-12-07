"""Interactive Retail Analytics Dashboard (Streamlit + Plotly)."""
from datetime import date, timedelta
from pathlib import Path
import subprocess
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "Kaggle: Superstore (US Retail)": {
        "id": "kaggle",
        "currency": "$",
        "channel_label": "Ship Mode",
        "subtitle": "Kaggle Sample Superstore (US Retail, 2014–2017, 9,994 line items)",
    },
    "Synthetic: Indian Omnichannel": {
        "id": "synthetic",
        "currency": "₹",
        "channel_label": "Channel",
        "subtitle": "Simulated Indian Omnichannel Retail (2024–2026, 43,041 line items)",
    },
}

PALETTE = ["#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#8B5CF6", "#EF4444"]
SEGMENT_COLORS = {
    "Champions": "#10B981",
    "Promising": "#2563EB",
    "At risk": "#F59E0B",
    "Hibernating": "#EF4444",
}
STATUS_COLORS = {
    "Delivered": "#10B981",
    "Returned": "#F59E0B",
    "Cancelled": "#EF4444",
}

st.set_page_config(
    page_title="Retail Analytics Hub",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    """Apply cohesive design tokens and accessible card/tab styling."""
    st.markdown(
        """
        <style>
        :root {
            --brand-primary: #2563EB;
            --brand-accent: #0EA5E9;
            --surface-card: #FFFFFF;
            --surface-muted: #F1F5F9;
            --text-primary: #0F172A;
            --text-secondary: #475569;
            --border-subtle: #CBD5E1;
            --radius-lg: 12px;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 65%, #F0FDF4 100%);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
        }
        .hero-title {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            margin: 0.3rem 0 0 0;
            font-size: 0.92rem;
            color: var(--text-secondary);
        }
        div[data-testid="stMetric"] {
            background-color: var(--surface-card);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetric"] label {
            color: var(--text-secondary);
            font-weight: 600;
            font-size: 0.82rem;
        }
        .insight-card {
            background-color: var(--surface-card);
            border: 1px solid var(--border-subtle);
            border-left: 4px solid var(--brand-primary);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }
        .insight-card h4 {
            margin: 0 0 0.25rem 0;
            font-size: 0.95rem;
            color: var(--text-primary);
        }
        .insight-card p {
            margin: 0;
            font-size: 0.86rem;
            color: var(--text-secondary);
            line-height: 1.45;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 1px solid var(--border-subtle);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 0.95rem;
            font-weight: 600;
        }
        @media (forced-colors: active) {
            .hero-banner, div[data-testid="stMetric"], .insight-card {
                border: 1px solid CanvasText;
                background: Canvas;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def fmt_money(value: float, cur: str, decimals: int = 1) -> str:
    """Format monetary values cleanly in M, K, or units."""
    abs_v = abs(value)
    sign = "-" if value < 0 else ""
    if abs_v >= 1e6:
        return f"{sign}{cur}{abs_v / 1e6:,.{decimals}f}M"
    if abs_v >= 1e3:
        return f"{sign}{cur}{abs_v / 1e3:,.{decimals}f}K"
    return f"{sign}{cur}{abs_v:,.0f}"


def style_fig(fig: go.Figure, height: int = 380, legend_top: bool = False) -> go.Figure:
    """Apply consistent Plotly styling across all dashboard charts."""
    legend_cfg = (
        dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        if legend_top
        else dict(orientation="v")
    )
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0F172A", size=12),
        title_font=dict(size=15, color="#0F172A"),
        margin=dict(l=12, r=12, t=48, b=16),
        legend=legend_cfg,
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    return fig


def ensure_pipeline_data(source_id: str) -> None:
    """Run the analytics pipeline on first boot if processed files for source_id are missing."""
    proc = ROOT / "data" / "processed" / source_id
    required = [proc / "fact_sales.csv", proc / "customer_segments.csv", proc / "forecast.csv"]
    if all(p.exists() for p in required):
        return
    with st.spinner(f"Initializing '{source_id}' dataset & ML models (~15–45s)..."):
        res = subprocess.run(
            [sys.executable, str(ROOT / "run_pipeline.py"), "--source", source_id],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            st.error(f"Failed to initialize '{source_id}' pipeline data.")
            st.code(res.stderr or res.stdout)
            st.stop()


@st.cache_data
def load_data(source_id: str):
    """Load processed fact, ML, SQL, and text report datasets for the chosen source."""
    proc = ROOT / "data" / "processed" / source_id
    rep = ROOT / "reports" / source_id

    df = pd.read_csv(proc / "fact_sales.csv", parse_dates=["order_date"])
    if "region" not in df.columns:
        df["region"] = "All"
    df["order_quarter"] = df["order_date"].dt.to_period("Q").astype(str)
    df["weekday"] = df["order_date"].dt.day_name()
    df["is_weekend"] = df["order_date"].dt.dayofweek >= 5
    df["is_discounted"] = df["discount_pct"] > 0

    seg = pd.read_csv(proc / "customer_segments.csv")
    fc = pd.read_csv(proc / "forecast.csv")
    imp_path = proc / "churn_importance.csv"
    imp = pd.read_csv(imp_path) if imp_path.exists() else pd.DataFrame()

    sql_dir = rep / "sql_results"
    q4 = pd.read_csv(sql_dir / "q4.csv") if (sql_dir / "q4.csv").exists() else pd.DataFrame()
    q5 = pd.read_csv(sql_dir / "q5.csv") if (sql_dir / "q5.csv").exists() else pd.DataFrame()
    q6 = pd.read_csv(sql_dir / "q6.csv") if (sql_dir / "q6.csv").exists() else pd.DataFrame()

    texts = {}
    for key, fname in [("stats", "statistics_report.txt"), ("ml", "ml_report.txt"), ("clean", "cleaning_log.txt")]:
        p = rep / fname
        texts[key] = p.read_text(encoding="utf-8") if p.exists() else ""

    return df, seg, fc, imp, q4, q5, q6, texts


def render_sidebar(df: pd.DataFrame, channel_label: str):
    """Render sidebar filters and return active filter selections."""
    st.sidebar.subheader("Filters")
    min_d, max_d = df["order_date"].min().date(), df["order_date"].max().date()
    ytd_label = f"{max_d.year} YTD"

    preset = st.sidebar.radio(
        "Time window",
        ["All time", "Last 12 months", "Last 6 months", ytd_label, "Custom"],
        horizontal=False,
    )
    if preset == "All time":
        default_range = (min_d, max_d)
    elif preset == "Last 12 months":
        default_range = (max(min_d, max_d - timedelta(days=365)), max_d)
    elif preset == "Last 6 months":
        default_range = (max(min_d, max_d - timedelta(days=180)), max_d)
    elif preset == ytd_label:
        default_range = (max(min_d, date(max_d.year, 1, 1)), max_d)
    else:
        default_range = (min_d, max_d)

    if preset == "Custom":
        picked = st.sidebar.date_input("Custom date range", value=default_range, min_value=min_d, max_value=max_d)
        if isinstance(picked, (list, tuple)) and len(picked) == 2:
            d0, d1 = picked
        elif isinstance(picked, (list, tuple)) and len(picked) == 1:
            d0 = d1 = picked[0]
        else:
            d0 = d1 = picked
    else:
        d0, d1 = default_range
        st.sidebar.caption(f"Range: **{d0}** to **{d1}**")

    all_regions = sorted(df["region"].unique())
    regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)

    avail_cities = sorted(df[df["region"].isin(regions)]["city"].unique()) if regions else sorted(df["city"].unique())
    if len(avail_cities) > 25:
        cities = st.sidebar.multiselect("City (optional, defaults to all)", avail_cities, default=[])
        active_cities = cities if cities else avail_cities
    else:
        cities = st.sidebar.multiselect("City", avail_cities, default=avail_cities)
        active_cities = cities

    all_cats = sorted(df["category"].unique())
    cats = st.sidebar.multiselect("Category", all_cats, default=all_cats)

    all_chans = sorted(df["channel"].unique())
    chans = st.sidebar.multiselect(channel_label, all_chans, default=all_chans)

    if df["status"].nunique() > 1:
        statuses = st.sidebar.multiselect(
            "Order status (for revenue KPIs)",
            sorted(df["status"].unique()),
            default=["Delivered"],
            help="Revenue & profit metrics typically count Delivered orders only; include others to inspect gross demand.",
        )
    else:
        statuses = sorted(df["status"].unique())

    return d0, d1, regions, active_cities, cats, chans, statuses


def split_period_delta(frame: pd.DataFrame, d0, d1):
    """Compare the second half of the selected date window against the first half."""
    span = (d1 - d0).days
    if span < 14 or frame.empty:
        return None
    mid = d0 + timedelta(days=span // 2)
    dates = frame["order_date"].dt.date
    p1 = frame[dates <= mid]
    p2 = frame[dates > mid]
    if p1.empty or p2.empty:
        return None

    def agg(sub):
        rev = sub["net_revenue"].sum()
        prof = sub["profit"].sum()
        ords = sub["order_id"].nunique()
        custs = sub["customer_id"].nunique()
        return {
            "rev": rev,
            "margin": (100 * prof / rev) if rev else 0.0,
            "orders": ords,
            "aov": (rev / ords) if ords else 0.0,
            "customers": custs,
        }

    a1, a2 = agg(p1), agg(p2)
    return {
        "rev_pct": 100 * (a2["rev"] - a1["rev"]) / a1["rev"] if a1["rev"] else None,
        "margin_pp": a2["margin"] - a1["margin"],
        "orders_pct": 100 * (a2["orders"] - a1["orders"]) / a1["orders"] if a1["orders"] else None,
        "aov_pct": 100 * (a2["aov"] - a1["aov"]) / a1["aov"] if a1["aov"] else None,
    }


def render_kpis(all_filtered: pd.DataFrame, active_df: pd.DataFrame, d0, d1, cur: str) -> None:
    """Render top executive KPI cards with half-period deltas."""
    rev = active_df["net_revenue"].sum()
    prof = active_df["profit"].sum()
    margin = 100 * prof / rev if rev else 0.0
    orders = active_df["order_id"].nunique()
    aov = rev / orders if orders else 0.0
    custs = active_df["customer_id"].nunique()

    total_orders = all_filtered["order_id"].nunique()
    deliv_orders = all_filtered[all_filtered["status"] == "Delivered"]["order_id"].nunique()
    fulfillment = 100 * deliv_orders / total_orders if total_orders else 0.0

    deltas = split_period_delta(active_df, d0, d1)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Net Revenue",
        fmt_money(rev, cur),
        delta=f"{deltas['rev_pct']:+.1f}% vs 1st half" if deltas and deltas["rev_pct"] is not None else None,
    )
    c2.metric(
        "Profit & Margin",
        f"{fmt_money(prof, cur)} ({margin:.1f}%)",
        delta=f"{deltas['margin_pp']:+.1f} pp margin" if deltas else None,
    )
    c3.metric(
        "Orders",
        f"{orders:,}",
        delta=f"{deltas['orders_pct']:+.1f}% vs 1st half" if deltas and deltas["orders_pct"] is not None else None,
    )
    c4.metric(
        "Avg Order Value",
        f"{cur}{aov:,.0f}",
        delta=f"{deltas['aov_pct']:+.1f}% vs 1st half" if deltas and deltas["aov_pct"] is not None else None,
    )
    c5.metric(
        "Active Customers",
        f"{custs:,}",
        delta=f"{fulfillment:.1f}% delivered rate" if all_filtered["status"].nunique() > 1 else f"{active_df['quantity'].sum():,} units sold",
        delta_color="off",
    )


def render_trends_tab(all_filtered: pd.DataFrame, active_df: pd.DataFrame, cur: str, channel_label: str) -> None:
    """Render Revenue & Trends tab."""
    col_ctrl, col_metric = st.columns([1, 2])
    granularity = col_ctrl.radio("Granularity", ["Monthly", "Quarterly"], horizontal=True)
    metric_choice = col_metric.radio(
        "Primary trend metric",
        ["Net Revenue & Profit", "Margin %", "Order Volume"],
        horizontal=True,
    )
    time_col = "order_month" if granularity == "Monthly" else "order_quarter"

    trend = (
        active_df.groupby(time_col)
        .agg(net_revenue=("net_revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"))
        .reset_index()
        .sort_values(time_col)
    )
    trend["margin_pct"] = 100 * trend["profit"] / trend["net_revenue"]

    left, right = st.columns([2, 1])
    with left:
        if metric_choice == "Net Revenue & Profit":
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=trend[time_col], y=trend["net_revenue"],
                    name="Net Revenue", mode="lines+markers",
                    line=dict(color="#2563EB", width=3),
                    fill="tozeroy", fillcolor="rgba(37, 99, 235, 0.09)",
                )
            )
            fig.add_trace(
                go.Bar(
                    x=trend[time_col], y=trend["profit"],
                    name="Profit", marker_color="#10B981", opacity=0.75,
                )
            )
            fig.update_layout(title=f"{granularity} Net Revenue & Profit ({cur})", yaxis_title=cur, barmode="overlay")
            st.plotly_chart(style_fig(fig, height=380, legend_top=True), width="stretch")
        elif metric_choice == "Margin %":
            fig = px.line(
                trend, x=time_col, y="margin_pct", markers=True,
                title=f"{granularity} Gross Profit Margin (%)",
                labels={"margin_pct": "Margin %", time_col: ""},
            )
            fig.update_traces(line_color="#10B981", line_width=3)
            st.plotly_chart(style_fig(fig, height=380), width="stretch")
        else:
            fig = px.bar(
                trend, x=time_col, y="orders",
                title=f"{granularity} Order Volume",
                labels={"orders": "Orders", time_col: ""},
                color_discrete_sequence=["#0EA5E9"],
            )
            st.plotly_chart(style_fig(fig, height=380), width="stretch")

    with right:
        ch = active_df.groupby("channel")["net_revenue"].sum().reset_index().sort_values("net_revenue", ascending=False)
        fig_pie = px.pie(
            ch, names="channel", values="net_revenue", hole=0.52,
            title=f"Revenue Share by {channel_label}", color_discrete_sequence=PALETTE,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_fig(fig_pie, height=380), width="stretch")

    c_a, c_b = st.columns(2)
    with c_a:
        if all_filtered["status"].nunique() > 1:
            status_ch = (
                all_filtered.drop_duplicates("order_id")
                .groupby(["channel", "status"])
                .size()
                .reset_index(name="orders")
            )
            status_ch["share_pct"] = 100 * status_ch["orders"] / status_ch.groupby("channel")["orders"].transform("sum")
            fig_st = px.bar(
                status_ch, x="channel", y="share_pct", color="status",
                title=f"Order Fulfillment Health by {channel_label} (%)",
                labels={"share_pct": "Share (%)", "channel": ""},
                color_discrete_map=STATUS_COLORS, barmode="stack",
            )
            st.plotly_chart(style_fig(fig_st, height=340, legend_top=True), width="stretch")
        else:
            seg_rev = (
                active_df.groupby("gender")
                .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"))
                .reset_index()
                .sort_values("revenue", ascending=False)
            )
            fig_seg_rev = px.bar(
                seg_rev, x="gender", y=["revenue", "profit"], barmode="group",
                title=f"Revenue & Profit by Buyer Segment ({cur})",
                labels={"value": cur, "gender": "", "variable": "Metric"},
                color_discrete_sequence=["#2563EB", "#10B981"],
            )
            st.plotly_chart(style_fig(fig_seg_rev, height=340, legend_top=True), width="stretch")

    with c_b:
        order_lvl = (
            active_df.groupby("order_id")
            .agg(rev=("net_revenue", "sum"), discounted=("is_discounted", "first"))
        )
        disc_comp = (
            order_lvl.groupby("discounted")
            .agg(orders=("rev", "count"), avg_order_value=("rev", "mean"))
            .reset_index()
        )
        disc_comp["Pricing"] = disc_comp["discounted"].map({True: "Discounted (>0%)", False: "Full Price (0%)"})
        fig_disc = px.bar(
            disc_comp, x="Pricing", y="avg_order_value", color="Pricing",
            text=disc_comp["avg_order_value"].map(lambda v: f"{cur}{v:,.0f}"),
            title="Discounted vs Full-Price Average Order Value",
            labels={"avg_order_value": f"Avg Order Value ({cur})", "Pricing": ""},
            color_discrete_sequence=["#0EA5E9", "#F59E0B"],
        )
        fig_disc.update_traces(textposition="outside", showlegend=False)
        st.plotly_chart(style_fig(fig_disc, height=340), width="stretch")


def render_products_regions_tab(active_df: pd.DataFrame, q6: pd.DataFrame, cur: str) -> None:
    """Render Products, Categories & Regions tab."""
    cat = (
        active_df.groupby("category")
        .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"), units=("quantity", "sum"))
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    cat["margin_pct"] = 100 * cat["profit"] / cat["revenue"]

    c1, c2 = st.columns(2)
    with c1:
        fig_cat = px.bar(
            cat, x="category", y=["revenue", "profit"], barmode="group",
            title=f"Revenue vs Profit by Category ({cur})",
            labels={"value": cur, "category": "", "variable": "Metric"},
            color_discrete_sequence=["#2563EB", "#10B981"],
        )
        st.plotly_chart(style_fig(fig_cat, height=370, legend_top=True), width="stretch")

    with c2:
        ct = (
            active_df.groupby(["region", "city"])
            .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"))
            .reset_index()
            .nlargest(12, "revenue")
            .sort_values("revenue", ascending=True)
        )
        ct["margin_pct"] = 100 * ct["profit"] / ct["revenue"]
        fig_city = px.bar(
            ct, x="revenue", y="city", color="region", orientation="h",
            title=f"Top Cities by Revenue & Region ({cur})",
            labels={"revenue": f"Net Revenue ({cur})", "city": ""},
            color_discrete_sequence=PALETTE,
            hover_data={"margin_pct": ":.1f"},
        )
        st.plotly_chart(style_fig(fig_city, height=370, legend_top=True), width="stretch")

    if "sub_category" in active_df.columns and active_df["sub_category"].notna().any():
        sub = (
            active_df.groupby("sub_category")
            .agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"))
            .reset_index()
            .sort_values("profit", ascending=True)
        )
        fig_sub = px.bar(
            sub, x="profit", y="sub_category", orientation="h",
            color=sub["profit"] >= 0,
            color_discrete_map={True: "#10B981", False: "#EF4444"},
            title=f"Profit by Sub-Category ({cur}) — Spotting Margin Drags",
            labels={"profit": f"Profit ({cur})", "sub_category": ""},
        )
        fig_sub.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_sub, height=420), width="stretch")

    st.subheader("SKU / Product Performance Explorer")
    f1, f2 = st.columns([1, 2])
    sel_cat = f1.selectbox("Filter products by category", ["All Categories"] + sorted(active_df["category"].unique()))
    sku_query = f2.text_input("Search Product / SKU name", value="").strip().upper()

    sku_df = active_df if sel_cat == "All Categories" else active_df[active_df["category"] == sel_cat]
    if sku_query:
        sku_df = sku_df[sku_df["sku"].str.upper().str.contains(sku_query, na=False)]

    top_skus = (
        sku_df.groupby(["sku", "category"])
        .agg(
            orders=("order_id", "nunique"),
            units=("quantity", "sum"),
            net_revenue=("net_revenue", "sum"),
            profit=("profit", "sum"),
        )
        .reset_index()
        .sort_values("net_revenue", ascending=False)
    )
    top_skus["margin_pct"] = (100 * top_skus["profit"] / top_skus["net_revenue"]).round(1)

    t_left, t_right = st.columns([3, 2])
    with t_left:
        st.dataframe(
            top_skus.head(15).style.format(
                {"net_revenue": f"{cur}{{:,.0f}}", "profit": f"{cur}{{:,.0f}}", "margin_pct": "{:.1f}%", "units": "{:,}", "orders": "{:,}"}
            ),
            width="stretch",
            hide_index=True,
        )
    with t_right:
        if not q6.empty:
            q6_plot = q6.copy()
            q6_plot["pair"] = q6_plot["cat_a"] + " + " + q6_plot["cat_b"]
            fig_pair = px.bar(
                q6_plot.sort_values("together"), x="together", y="pair", orientation="h",
                title="Top Category Pairs Bought Together (All Orders)",
                labels={"together": "Co-occurrences", "pair": ""},
                color_discrete_sequence=["#8B5CF6"],
            )
            st.plotly_chart(style_fig(fig_pair, height=340), width="stretch")


def render_customers_tab(seg: pd.DataFrame, imp: pd.DataFrame, regions: list, cities: list, cur: str) -> None:
    """Render Customer Intelligence (RFM & Churn) tab responding to geography filters."""
    seg_f = seg.copy()
    if "region" in seg_f.columns and regions:
        seg_f = seg_f[seg_f["region"].isin(regions)]
    if "city" in seg_f.columns and cities:
        seg_f = seg_f[seg_f["city"].isin(cities)]

    if seg_f.empty:
        st.warning("No customer segments match the selected region/city filters.")
        return

    sp = (
        seg_f.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_spend=("monetary", "mean"),
        )
        .reset_index()
        .sort_values("avg_spend", ascending=False)
    )

    k1, k2, k3, k4 = st.columns(4)
    champ = sp[sp["segment"] == "Champions"]
    champ_pct = 100 * champ["customers"].sum() / len(seg_f) if len(seg_f) else 0.0
    k1.metric("Segmented Customers", f"{len(seg_f):,}")
    k2.metric("Champions Share", f"{champ_pct:.1f}%", delta="Highest LTV cohort", delta_color="off")
    k3.metric("Avg Customer Spend", fmt_money(seg_f["monetary"].mean(), cur))
    if "churn_prob" in seg_f.columns:
        high_risk = int((seg_f["churn_prob"] >= 0.60).sum())
        k4.metric("High Churn Risk (≥60%)", f"{high_risk:,}", delta=f"{100*high_risk/len(seg_f):.1f}% of base", delta_color="inverse")
    else:
        k4.metric("Median Recency", f"{seg_f['recency'].median():.0f} days")

    c1, c2 = st.columns(2)
    with c1:
        fig_seg = px.bar(
            sp, x="segment", y="customers", color="segment",
            text="customers",
            title="Customer Count by RFM Segment",
            labels={"customers": "Customers", "segment": ""},
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_seg.update_traces(textposition="outside", showlegend=False)
        st.plotly_chart(style_fig(fig_seg, height=360), width="stretch")

    with c2:
        hover_cols = [c for c in ["customer_id", "city", "recency", "churn_prob"] if c in seg_f.columns]
        fig_sc = px.scatter(
            seg_f, x="frequency", y="monetary", color="segment", symbol="segment",
            log_x=True, log_y=True, opacity=0.72,
            title="RFM Value Map (Frequency vs Lifetime Spend)",
            labels={"frequency": "Orders (log)", "monetary": f"Spend {cur} (log)"},
            color_discrete_map=SEGMENT_COLORS,
            hover_data=hover_cols,
        )
        st.plotly_chart(style_fig(fig_sc, height=360, legend_top=True), width="stretch")

    if "churn_prob" in seg_f.columns or not imp.empty:
        b1, b2 = st.columns([1, 1.4])
        with b1:
            if not imp.empty:
                imp_col = imp.columns[0]
                val_col = imp.columns[1] if len(imp.columns) > 1 else "importance"
                imp_sorted = imp.sort_values(val_col, ascending=True)
                fig_imp = px.bar(
                    imp_sorted, x=val_col, y=imp_col, orientation="h",
                    title="Churn Drivers (Random Forest Importance)",
                    labels={val_col: "Importance", imp_col: "Feature"},
                    color_discrete_sequence=["#2563EB"],
                )
                st.plotly_chart(style_fig(fig_imp, height=340), width="stretch")
        with b2:
            if "churn_prob" in seg_f.columns:
                st.subheader("Priority Retention Watchlist")
                watchlist = (
                    seg_f[seg_f["churn_prob"] >= 0.55]
                    .sort_values(["monetary", "churn_prob"], ascending=[False, False])
                    [["customer_id", "segment", "city", "recency", "frequency", "monetary", "churn_prob"]]
                    .head(25)
                )
                st.dataframe(
                    watchlist.style.format({"monetary": f"{cur}{{:,.0f}}", "churn_prob": "{:.1%}"}),
                    width="stretch",
                    hide_index=True,
                )
                st.download_button(
                    "Download retention watchlist (CSV)",
                    watchlist.to_csv(index=False),
                    "retention_watchlist.csv",
                    mime="text/csv",
                )


def render_forecast_tab(df: pd.DataFrame, fc: pd.DataFrame, cur: str) -> None:
    """Render Forecast & What-If Simulator tab."""
    ok_df = df[df["status"] == "Delivered"]
    base_margin = round(100 * ok_df["profit"].sum() / ok_df["net_revenue"].sum(), 1) if not ok_df.empty else 15.0
    hist = (
        ok_df.groupby("order_month")["net_revenue"]
        .sum()
        .reset_index()
        .sort_values("order_month")
    )
    mape = float(fc["holdout_mape"].iloc[0]) if "holdout_mape" in fc.columns and not fc.empty else None

    s1, s2 = st.columns([2.2, 1])
    with s2:
        st.subheader("What-If Scenario")
        growth_adj = st.slider("Demand / conversion uplift (%)", -20, 30, 0, step=1)
        margin_pct = st.slider("Target profit margin (%)", 5.0, 35.0, float(min(35.0, max(5.0, base_margin))), step=0.2)

        fc_sim = fc.copy()
        factor = 1 + growth_adj / 100.0
        fc_sim["adj_revenue"] = fc_sim["forecast_revenue"] * factor
        fc_sim["est_profit"] = fc_sim["adj_revenue"] * (margin_pct / 100.0)

        st.metric("Projected 6-Mo Revenue", fmt_money(fc_sim["adj_revenue"].sum(), cur), delta=f"{growth_adj:+d}% scenario" if growth_adj else "Baseline")
        st.metric("Projected 6-Mo Profit", fmt_money(fc_sim["est_profit"].sum(), cur), delta=f"{margin_pct:.1f}% margin", delta_color="off")
        if mape is not None:
            st.caption(f"Holt-Winters 6-month hold-out MAPE: **{mape:.1f}%**")

    with s1:
        last_actual = hist.iloc[-1]
        fc_months = [last_actual["order_month"]] + fc_sim["month"].tolist()
        fc_vals = [last_actual["net_revenue"]] + fc_sim["adj_revenue"].tolist()

        fig = go.Figure()
        if {"lower_95", "upper_95"}.issubset(fc_sim.columns):
            lo = [last_actual["net_revenue"]] + (fc_sim["lower_95"] * factor).tolist()
            hi = [last_actual["net_revenue"]] + (fc_sim["upper_95"] * factor).tolist()
            fig.add_trace(
                go.Scatter(
                    x=fc_months + fc_months[::-1],
                    y=hi + lo[::-1],
                    fill="toself",
                    fillcolor="rgba(14, 165, 233, 0.16)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="95% Confidence Band",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=hist["order_month"], y=hist["net_revenue"],
                name="Actual Revenue", mode="lines+markers",
                line=dict(color="#2563EB", width=2.8),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_months, y=fc_vals,
                name="Forecast" + (f" ({growth_adj:+d}%)" if growth_adj else ""),
                mode="lines+markers",
                line=dict(color="#0EA5E9", width=3, dash="dash"),
            )
        )
        fig.update_layout(title="6-Month Revenue Forecast (Holt-Winters Seasonal)", yaxis_title=f"Net Revenue ({cur})")
        st.plotly_chart(style_fig(fig, height=400, legend_top=True), width="stretch")

    st.subheader("Monthly Forecast Breakdown")
    tbl = fc_sim[["month", "forecast_revenue", "adj_revenue", "est_profit"]].rename(
        columns={"month": "Month", "forecast_revenue": "Baseline Forecast", "adj_revenue": "Scenario Revenue", "est_profit": "Est. Profit"}
    )
    st.dataframe(
        tbl.style.format({"Baseline Forecast": f"{cur}{{:,.0f}}", "Scenario Revenue": f"{cur}{{:,.0f}}", "Est. Profit": f"{cur}{{:,.0f}}"}),
        width="stretch",
        hide_index=True,
    )


def render_insights_tab(source_id: str, q4: pd.DataFrame, q5: pd.DataFrame, texts: dict) -> None:
    """Render Statistical Findings, SQL Cohorts, and Reports tab."""
    st.subheader("Key Analytical Findings")
    pareto_text = "Top high-value customers drive 80% of total revenue."
    if not q5.empty:
        c80 = int(q5["customers_for_80pct"].iloc[0])
        tot = int(q5["total_customers"].iloc[0])
        pareto_text = f"<b>{c80:,}</b> of <b>{tot:,}</b> customers ({100*c80/tot:.1f}%) generate <b>80%</b> of net revenue."

    c1, c2 = st.columns(2)
    if source_id == "kaggle":
        c1.markdown(
            """
            <div class="insight-card">
              <h4>🏷️ Discounts & Profitability (Welch t-test & OLS)</h4>
              <p>Discounted orders average lower net order value ($430 vs $490; p = 0.028). In OLS regression (R² = 0.320), each 1% discount associates with ~0.93% lower log order revenue, and steep discounts drive negative profit in Furniture sub-categories like Tables.</p>
            </div>
            <div class="insight-card">
              <h4>📦 Shipping Mode Consistency (ANOVA)</h4>
              <p>Order values do not differ significantly across Standard, Second, First Class, and Same Day shipping modes (ANOVA F = 1.21, p = 0.31), indicating shipping tier is not driven purely by basket size.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c2.markdown(
            f"""
            <div class="insight-card">
              <h4>🎯 Revenue Concentration (SQL Pareto Query)</h4>
              <p>{pareto_text} Focusing retention offers on Champions and Promising segments protects the core US revenue base.</p>
            </div>
            <div class="insight-card">
              <h4>🔁 Repeat Purchase Drivers (RFM & Churn)</h4>
              <p>Lifetime spend, average discount, and customer tenure are the top signals in the 90-day churn model across 793 repeat US Superstore buyers.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        c1.markdown(
            """
            <div class="insight-card">
              <h4>🏷️ Discounts & Order Value (Welch t-test & OLS)</h4>
              <p>Discounted orders average lower net order value (₹9,596) than full-price orders (₹11,241; p &lt; 0.001). Controlling for item count and channel in OLS (R² = 0.257), each 1% discount associates with ~1.2% lower order revenue.</p>
            </div>
            <div class="insight-card">
              <h4>🚚 Channel Fulfillment Consistency (Chi-Square & ANOVA)</h4>
              <p>Return (~7%) and cancellation (~4.6%) rates do not differ significantly across Web, App, Store, and Marketplace (χ² p = 0.52), and log order value is consistent across channels (ANOVA p = 0.089).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c2.markdown(
            f"""
            <div class="insight-card">
              <h4>🎯 Revenue Concentration (SQL Pareto Query)</h4>
              <p>{pareto_text} Protecting and retaining the Champions and Promising cohorts has outsized impact on top-line revenue.</p>
            </div>
            <div class="insight-card">
              <h4>🔁 Churn Predictors (ML Classification)</h4>
              <p>Order frequency and lifetime monetary spend are the strongest predictors of 90-day retention, far outweighing customer age or category breadth.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not q4.empty:
        fig_coh = px.bar(
            q4, x="cohort_month", y="retention_pct",
            text=q4["retention_pct"].map(lambda v: f"{v:.1f}%"),
            title="Acquisition Cohort Repeat Retention Rate (%)",
            labels={"cohort_month": "First-Purchase / Signup Cohort", "retention_pct": "Retained in Later Months (%)"},
            color_discrete_sequence=["#10B981"],
        )
        fig_coh.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig_coh, height=340), width="stretch")

    e1, e2, e3 = st.columns(3)
    with e1.expander("View Statistics Report"):
        st.code(texts["stats"] or "Run statistics stage to generate.", language="text")
    with e2.expander("View ML Report"):
        st.code(texts["ml"] or "Run ML stage to generate.", language="text")
    with e3.expander("View Data Cleaning Log"):
        st.code(texts["clean"] or "Run ETL stage to generate.", language="text")


def main() -> None:
    inject_styles()
    st.sidebar.title("Data & Filters")
    selected_label = st.sidebar.selectbox("Dataset source", list(SOURCES.keys()), index=0)
    src_cfg = SOURCES[selected_label]
    source_id = src_cfg["id"]
    cur = src_cfg["currency"]
    channel_label = src_cfg["channel_label"]

    ensure_pipeline_data(source_id)
    df, seg, fc, imp, q4, q5, q6, texts = load_data(source_id)

    d0, d1, regions, cities, cats, chans, statuses = render_sidebar(df, channel_label)

    base_mask = (
        df["region"].isin(regions)
        & df["city"].isin(cities)
        & df["category"].isin(cats)
        & df["channel"].isin(chans)
        & (df["order_date"].dt.date >= d0)
        & (df["order_date"].dt.date <= d1)
    )
    all_filtered = df[base_mask]
    active_df = all_filtered[all_filtered["status"].isin(statuses)]

    st.markdown(
        f"""
        <div class="hero-banner">
          <h1 class="hero-title">Retail Analytics Executive Hub</h1>
          <p class="hero-subtitle">
            {src_cfg["subtitle"]}
            &nbsp;•&nbsp; <strong>{d0}</strong> to <strong>{d1}</strong>
            &nbsp;•&nbsp; <strong>{len(active_df):,}</strong> matching line items
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if active_df.empty:
        st.warning("No records match the current sidebar filters. Adjust your filters to restore charts.")
        st.stop()

    render_kpis(all_filtered, active_df, d0, d1, cur)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📈 Revenue & Trends",
            "📦 Products & Regions",
            "👥 Customer Intelligence",
            "🔮 Forecast & What-If",
            "🧪 Stats & SQL Insights",
        ]
    )
    with tab1:
        render_trends_tab(all_filtered, active_df, cur, channel_label)
    with tab2:
        render_products_regions_tab(active_df, q6, cur)
    with tab3:
        render_customers_tab(seg, imp, regions, cities, cur)
    with tab4:
        render_forecast_tab(df, fc, cur)
    with tab5:
        render_insights_tab(source_id, q4, q5, texts)

    st.sidebar.divider()
    st.sidebar.subheader("Exports")
    st.sidebar.download_button(
        "Download filtered sales (CSV)",
        active_df.to_csv(index=False),
        f"{source_id}_filtered_sales.csv",
        mime="text/csv",
        width="stretch",
    )
    xlsx_path = ROOT / "reports" / source_id / "retail_report.xlsx"
    if xlsx_path.exists():
        st.sidebar.download_button(
            "Download Excel executive report",
            xlsx_path.read_bytes(),
            f"{source_id}_retail_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )


if __name__ == "__main__":
    main()
