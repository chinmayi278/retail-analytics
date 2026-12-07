"""Run the whole project end to end:  python run_pipeline.py"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).parent / "src"
STAGES = ["01_generate_data", "02_clean_etl", "03_sql_runner", "04_eda_visuals",
          "05_statistics", "06_machine_learning", "07_excel_report"]

for s in STAGES:
    t = time.time()
    print(f"\n=== {s} ===", flush=True)
    r = subprocess.run([sys.executable, str(SRC / f"{s}.py")])
    if r.returncode:
        sys.exit(f"Stage {s} failed")
    print(f"[{s} done in {time.time()-t:.1f}s]")
print("\nAll stages complete. Launch the dashboard with:  streamlit run dashboard/app.py")
