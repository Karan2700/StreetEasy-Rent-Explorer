#!/usr/bin/env python3
"""Bundle real trained model, development comparables, and UI into one HTML."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from streeteasy.data import CONTINUOUS, BINARY, FEATURES


def build_demo(root=ROOT):
    artifacts = root / "artifacts"
    required = ["results.json", "model.json", "development.csv", "locations.json", "feature_importance.csv"]
    missing = [name for name in required if not (artifacts/name).exists()]
    if missing:
        raise RuntimeError("Actual training outputs are required before building the demo: " + ", ".join(missing))
    frame = pd.read_csv(artifacts / "development.csv")
    if frame.groupby(['borough','neighborhood']).submarket.nunique().max() != 1:
        raise ValueError('Ambiguous location hierarchy. Review submarket mappings before creating dependent selectors.')
    # A real sample row is the deterministic initial example; its asking rent is not prefilled.
    preferred = frame[(frame.neighborhood == "Upper East Side") & (frame.bedrooms == 1)]
    if preferred.empty:
        preferred = frame
    example = preferred.sort_values(["size_sqft", "rental_id"]).iloc[len(preferred)//2][FEATURES].to_dict()
    data = {"results": json.loads((artifacts/"results.json").read_text()),
            "model": json.loads((artifacts/"model.json").read_text()),
            "continuous": CONTINUOUS, "binary": BINARY,
            "ranges": {c: [float(frame[c].min()), float(frame[c].max())] for c in CONTINUOUS},
            "locations": json.loads((artifacts/"locations.json").read_text()),
            "reference": json.loads(frame.to_json(orient="records")),
            "drivers": json.loads(pd.read_csv(artifacts/"feature_importance.csv").to_json(orient="records")),
            "example": example}
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (root / "web/app.html").read_text()
    template = template.replace("__PROJECT_DATA__", payload).replace("__INFERENCE_JS__", (root/"web/inference.js").read_text())
    output = root / "StreetEasy_Rent_Explorer.html"
    output.write_text(template)
    print(f"Built {output.name}: {output.stat().st_size:,} bytes; self-contained and offline.")
    return output

if __name__ == "__main__":
    build_demo()
