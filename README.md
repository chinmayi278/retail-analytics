# Retail Analytics - End-to-End Data Analyst Project

A complete analyst workflow supporting **both** the real-world **Kaggle Sample Superstore** dataset (`vivek468/superstore-dataset-final`: 9,994 line items, 5,009 orders, 793 customers, Jan 2014 – Dec 2017) and a **synthetic Indian omnichannel retailer** (3,000 customers, 25k orders, 200 SKUs, Jan 2024 – Nov 2026): from raw ingestion & cleaning to SQL, statistics, machine learning, Excel reporting, and an interactive dashboard with a live dataset switcher.

## Quick start
```bash
pip install -r requirements.txt
python run_pipeline.py                  # runs all stages for both Kaggle + Synthetic
python run_pipeline.py --source kaggle  # Kaggle Sample Superstore only
streamlit run dashboard/app.py          # interactive dashboard
jupyter notebook notebooks/analysis_walkthrough.ipynb
```

## Technologies covered
| Area | Tools | Where |
|---|---|---|
| Data ingestion & simulation | Python, NumPy, pandas, `kagglehub` | `src/01b_load_kaggle_superstore.py`, `src/01_generate_data.py` |
| Data cleaning & ETL | pandas, data validation, referential-integrity asserts | `src/02_clean_etl.py` |
| Data warehousing | SQLite, star schema, indexes | `src/02_clean_etl.py` |
| SQL | CTEs, joins, window functions (LAG, RANK, running SUM), cohorts, self-joins | `sql/analysis_queries.sql`, `src/03_sql_runner.py` |
| EDA & visualisation | matplotlib, seaborn | `src/04_eda_visuals.py` |
| Statistics | t-test, Mann-Whitney, ANOVA, chi-square, bootstrap CI, OLS (scipy, statsmodels) | `src/05_statistics.py` |
| Machine learning | K-Means (RFM), Random Forest and Logistic Regression (churn), Holt-Winters forecasting (scikit-learn, statsmodels) | `src/06_machine_learning.py` |
| Excel reporting | openpyxl: live formulas, conditional formatting, native charts | `src/07_excel_report.py` |
| Dashboarding | Streamlit, Plotly | `dashboard/app.py` |
| BI tools | Power BI (DAX), Tableau, Looker Studio how-to | `docs/BI_TOOLS_GUIDE.md` |
| Engineering practice | Pipeline runner, requirements, .gitignore, Git-ready layout | root |

## Pipeline
```
raw CSVs -> clean/validate -> SQLite warehouse + flat fact table
                                  |-> SQL analysis    -> reports/sql_results/*.csv
                                  |-> EDA charts      -> reports/figures/*.png
                                  |-> statistics      -> reports/statistics_report.txt
                                  |-> ML              -> segments, churn model, forecast
                                  |-> Excel report    -> reports/retail_report.xlsx
                                  '-> Streamlit dashboard
```

## Business questions answered
1. How are revenue and profit trending, and is there seasonality? (Q1, forecast)
2. Which categories and products drive profit, not just revenue?
3. Do discounts raise order value? (hypothesis tests + regression)
4. Do return/cancellation rates differ by channel? (chi-square)
5. Who are the best customers and who is slipping away? (RFM segments, churn model)
6. How concentrated is revenue? (Pareto query)
7. What will revenue look like over the next 6 months? (forecast with hold-out MAPE)

## Key results
**Kaggle Sample Superstore (`vivek468/superstore-dataset-final`):**
- Net revenue: **$2.3M**, profit **$286.4K** (**12.5%** margin), **5,009** orders across **793** customers.
- Discounted orders average lower order value than full-price orders ($430 vs $490; Welch t-test p = 0.028); steep discounts drive negative profit in Furniture sub-categories such as Tables.
- Pareto: **393 of 793** customers (49.6%) generate 80% of net revenue.
- Holt-Winters 6-month hold-out MAPE: **15.6%**.

**Synthetic Indian Omnichannel (seed 42):**
- Delivered net revenue: about ₹227.8M, margin 22.2%, 22,034 orders.
- Discounted orders have a *lower* average order value than full-price orders (t-test and Mann-Whitney both significant).
- Order status does not differ significantly by channel (chi-square p = 0.52).
- Customers split into 4 behavioural segments; Champions are about 17% of customers but spend about 3x the average.
- Churn model AUC is about 0.64-0.65: modest, because the simulated purchase behaviour is largely random. Frequency and monetary value are the strongest signals.
- Holt-Winters forecast hold-out MAPE is about 8.0%.

## Limitations and notes
- The data is **synthetic**, so findings illustrate method, not real market behaviour. To use real data, replace `data/raw/*.csv` with files of the same columns and skip stage 1.
- The churn model is deliberately simple; a production version would add richer features, time-based cross-validation and calibration.
- Forecasting uses 35 monthly points, so seasonal estimates are rough.

## Extension ideas
Add dbt models, schedule with Airflow/cron, host the dashboard on Streamlit Community Cloud, add unit tests (pytest), or swap SQLite for PostgreSQL/BigQuery.
