#!/usr/bin/env python3
"""Train the approved first release on the complete 5,000-row source dataset."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path.insert(0, str(ROOT / "src"))
from streeteasy.analysis import run_analysis

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional path to the downloaded full source CSV")
    args = parser.parse_args()
    result = run_analysis(ROOT, args.input)
    print(f"Finished: {result['winner']}; test MAE ${result['test'][0]['mae']:,.0f}/month")
