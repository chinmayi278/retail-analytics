"""Stage 3 - Run every query in sql/analysis_queries.sql against the warehouse; save results as CSV."""
from pathlib import Path
import sqlite3
import pandas as pd

from paths import ROOT, get_source_config

_, proc_dir, rep_dir, _ = get_source_config()
out = rep_dir / "sql_results"
out.mkdir(parents=True, exist_ok=True)

text = (ROOT / "sql" / "analysis_queries.sql").read_text()
queries = [q.strip() for q in text.split(";") if "SELECT" in q.upper()]

with sqlite3.connect(proc_dir / "retail.db") as con:
    for n, q in enumerate(queries, 1):
        df = pd.read_sql_query(q, con)
        df.to_csv(out / f"q{n}.csv", index=False)
        print(f"Q{n}: {len(df)} rows -> q{n}.csv")
        if n in (3, 5):
            print(df.to_string(index=False))
