"""Stage 7 - Excel business report (openpyxl): formatted tables, live formulas, conditional formatting, native chart."""
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "fact_sales.csv", parse_dates=["order_date"])
ok = df[df.status == "Delivered"]
seg = pd.read_csv(ROOT / "data" / "processed" / "customer_segments.csv")

HDR = PatternFill("solid", fgColor="1F3864")
wb = Workbook()

def write_table(ws, frame, start_row=1, money_cols=(), pct_cols=()):
    for j, c in enumerate(frame.columns, 1):
        cell = ws.cell(start_row, j, c)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HDR
        cell.alignment = Alignment(horizontal="center")
    for i, row in enumerate(frame.itertuples(index=False), start_row + 1):
        for j, v in enumerate(row, 1):
            cell = ws.cell(i, j, v)
            if frame.columns[j - 1] in money_cols: cell.number_format = '#,##0'
            if frame.columns[j - 1] in pct_cols: cell.number_format = '0.0"%"'
    for j, c in enumerate(frame.columns, 1):
        ws.column_dimensions[get_column_letter(j)].width = max(14, len(str(c)) + 4)
    ws.freeze_panes = ws.cell(start_row + 1, 1)

# --- Summary sheet with live formulas over the Monthly sheet ---
monthly = (ok.groupby("order_month").agg(orders=("order_id", "nunique"), revenue=("net_revenue", "sum"),
                                         profit=("profit", "sum")).reset_index())
monthly["margin_pct"] = 0.0  # replaced by formulas below
ws_m = wb.active; ws_m.title = "Monthly"
write_table(ws_m, monthly, money_cols=("revenue", "profit", "orders"))
n = len(monthly)
for r in range(2, n + 2):
    ws_m.cell(r, 5, f"=ROUND(100*D{r}/C{r},1)").number_format = '0.0"%"'
ws_m.cell(1, 5).value = "margin_pct"
ws_m.conditional_formatting.add(f"C2:C{n+1}", ColorScaleRule(start_type="min", start_color="F8696B", end_type="max", end_color="63BE7B"))
lc = LineChart(); lc.title = "Monthly net revenue"; lc.height, lc.width = 8, 18
lc.add_data(Reference(ws_m, min_col=3, min_row=1, max_row=n + 1), titles_from_data=True)
lc.set_categories(Reference(ws_m, min_col=1, min_row=2, max_row=n + 1))
ws_m.add_chart(lc, "H2")

ws_s = wb.create_sheet("Summary", 0)
ws_s["A1"] = "Retail Analytics - Executive Summary"; ws_s["A1"].font = Font(bold=True, size=16)
kpis = [("Total net revenue (₹)", f"=SUM(Monthly!C2:C{n+1})"), ("Total profit (₹)", f"=SUM(Monthly!D2:D{n+1})"),
        ("Overall margin %", f"=ROUND(100*B4/B3,1)"), ("Delivered orders", f"=SUM(Monthly!B2:B{n+1})"),
        ("Avg order value (₹)", "=ROUND(B3/B6,0)"), ("Best month revenue (₹)", f"=MAX(Monthly!C2:C{n+1})")]
for i, (k, f) in enumerate(kpis, 3):
    ws_s.cell(i, 1, k).font = Font(bold=True); ws_s.cell(i, 2, f).number_format = '#,##0.0' if "%" in k else '#,##0'
ws_s.column_dimensions["A"].width = 28; ws_s.column_dimensions["B"].width = 18

# --- Category, city, channel, segments ---
def group_sheet(name, col):
    g = ok.groupby(col).agg(revenue=("net_revenue", "sum"), profit=("profit", "sum"),
                            units=("quantity", "sum")).reset_index().sort_values("revenue", ascending=False)
    g["margin_pct"] = (100 * g.profit / g.revenue).round(1)
    ws = wb.create_sheet(name); write_table(ws, g, money_cols=("revenue", "profit", "units"), pct_cols=("margin_pct",))
    ch = BarChart(); ch.title = f"Revenue by {col}"; ch.height, ch.width = 8, 16
    ch.add_data(Reference(ws, min_col=2, min_row=1, max_row=len(g) + 1), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=len(g) + 1)); ws.add_chart(ch, "G2")

for nm, col in [("By Category", "category"), ("By City", "city"), ("By Channel", "channel")]:
    group_sheet(nm, col)

sp = seg.groupby("segment").agg(customers=("customer_id", "count"), avg_recency_days=("recency", "mean"),
                                avg_orders=("frequency", "mean"), avg_spend=("monetary", "mean")).round(1).reset_index()
write_table(wb.create_sheet("Segments"), sp, money_cols=("avg_spend",))

(ROOT / "reports").mkdir(parents=True, exist_ok=True)
wb.save(ROOT / "reports" / "retail_report.xlsx")
print("Saved retail_report.xlsx with sheets:", wb.sheetnames)
