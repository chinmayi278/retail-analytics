"""Shared source-aware paths and currency config for pipeline stages."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALID_SOURCES = ("kaggle", "synthetic")


def get_source_config(argv=None):
    """Return (source, proc_dir, rep_dir, currency) for the active dataset."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--source", choices=VALID_SOURCES, default=None)
    args, _ = parser.parse_known_args(argv)
    source = args.source or os.environ.get("RETAIL_SOURCE", "kaggle")
    if source not in VALID_SOURCES:
        source = "kaggle"

    proc_dir = ROOT / "data" / "processed" / source
    rep_dir = ROOT / "reports" / source
    proc_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    currency = "$" if source == "kaggle" else "₹"
    return source, proc_dir, rep_dir, currency
