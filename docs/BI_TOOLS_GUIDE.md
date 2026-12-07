# Power BI / Tableau / Looker Studio Guide

The pipeline already produces BI-ready files, so you can rebuild the dashboard in a drag-and-drop tool.

## Data sources
| Source | File | Use |
|---|---|---|
| Fact table (flat) | `data/processed/fact_sales.csv` | Main dataset |
| Customer segments | `data/processed/customer_segments.csv` | Join on `customer_id` |
| Forecast | `data/processed/forecast.csv` | Forecast line |
| SQLite warehouse | `data/processed/retail.db` | Star schema via ODBC (SQLite ODBC driver) |

## Power BI
1. **Get Data -> Text/CSV** -> load `fact_sales.csv` and `customer_segments.csv`.
2. **Power Query:** set `order_date` to Date type; remove nothing else (already cleaned).
3. **Model view:** relationship `fact_sales[customer_id]` -> `customer_segments[customer_id]` (many-to-one).
4. **Create a Date table** (DAX): `Dates = CALENDAR(MIN(fact_sales[order_date]), MAX(fact_sales[order_date]))`, mark as date table, relate on `order_date`.
5. **DAX measures:**
```DAX
Net Revenue = SUMX(FILTER(fact_sales, fact_sales[status]="Delivered"), fact_sales[net_revenue])
Profit      = SUMX(FILTER(fact_sales, fact_sales[status]="Delivered"), fact_sales[profit])
Margin %    = DIVIDE([Profit], [Net Revenue])
Orders      = CALCULATE(DISTINCTCOUNT(fact_sales[order_id]), fact_sales[status]="Delivered")
AOV         = DIVIDE([Net Revenue], [Orders])
Revenue LY  = CALCULATE([Net Revenue], SAMEPERIODLASTYEAR(Dates[Date]))
YoY %       = DIVIDE([Net Revenue] - [Revenue LY], [Revenue LY])
Revenue YTD = TOTALYTD([Net Revenue], Dates[Date])
```
6. **Visuals:** KPI cards (Net Revenue, Margin %, Orders, AOV), line chart (Date by month), clustered bar (category), map (city), donut (channel), matrix (segment x category), slicers (date, category, channel).

## Tableau
1. Connect to Text file -> `fact_sales.csv`; relate to `customer_segments.csv` on `customer_id`.
2. Calculated fields:
   - `Net Revenue Delivered` = `IF [status]="Delivered" THEN [net_revenue] END`
   - `Margin %` = `SUM([profit]) / SUM([net_revenue])`
   - `Revenue YoY` = `(ZN(SUM([Net Revenue Delivered])) - LOOKUP(ZN(SUM([Net Revenue Delivered])), -12)) / ABS(LOOKUP(ZN(SUM([Net Revenue Delivered])), -12))` (table calc over months)
3. Build sheets (trend, category bar, city map, segment treemap), then combine on a dashboard with filter actions.

## Looker Studio (free)
Upload CSVs to Google Sheets or BigQuery, connect, and add calculated field `Margin % = SUM(profit)/SUM(net_revenue)`.

## Dashboard design checklist
- KPIs top-left, trends in the middle, breakdowns below.
- One colour for the metric, a second only for comparison; avoid 3D and pie charts with more than 5 slices.
- Always show the date range and last refresh time.
