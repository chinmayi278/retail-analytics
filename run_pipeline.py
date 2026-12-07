"""Run the retail analytics pipeline for Kaggle Superstore, Synthetic data, or both.

Usage:
  python run_pipeline.py                  # runs both kaggle + synthetic
  python run_pipeline.py --source kaggle  # runs Kaggle Superstore only
  python run_pipeline.py --source synthetic
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).parent / "src"
COMMON_STAGES = [
    "03_sql_runner",
    "04_eda_visuals",
    "05_statistics",
    "06_machine_learning",
    "07_excel_report",
]


def run_source(source: str) -> None:
    ingest = ["01b_load_kaggle_superstore"] if source == "kaggle" else ["01_generate_data", "02_clean_etl"]
    for stage in ingest + COMMON_STAGES:
        t = time.time()
        print(f"\n=== [{source}] {stage} ===", flush=True)
        r = subprocess.run([sys.executable, str(SRC / f"{stage}.py"), "--source", source])
        if r.returncode:
            sys.exit(f"Stage {stage} ({source}) failed")
        print(f"[{source}:{stage} done in {time.time() - t:.1f}s]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["kaggle", "synthetic", "all"], default="all")
    args = parser.parse_args()

    targets = ["kaggle", "synthetic"] if args.source == "all" else [args.source]
    for src in targets:
        run_source(src)

    print("\nAll stages complete. Launch the dashboard with:  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
