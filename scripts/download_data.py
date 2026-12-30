#!/usr/bin/env python3
"""Fetch and checksum the complete source, without training any models."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from streeteasy.data import prepare_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    frame, manifest = prepare_data(ROOT, args.input)
    print(f"Verified {len(frame):,} listings; SHA-256 {manifest['sha256']}")
