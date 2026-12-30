"""Source loading, integrity checks, and reproducible provenance."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

SOURCE_COMMIT = "f9cd7e5b2de6d25e1cf356a337095875e1b546a9"
SOURCE_GIT_BLOB = "800dd25bb45920fa4602eb47a3801a7d860a64bf"
EXPECTED_SHA256 = "53680c520f3897974c6f7bd1ad4b9b9b2ee94c73726153286ec854e1fe0bd98c"
SOURCE_URL = f"https://raw.githubusercontent.com/Codecademy/datasets/{SOURCE_COMMIT}/streeteasy/streeteasy.csv"
SOURCE_PAGE = "https://github.com/Codecademy/datasets/tree/master/streeteasy"
SNAPSHOT_DATE = "2026-12-28"
CONTINUOUS = ["bedrooms", "bathrooms", "size_sqft", "min_to_subway", "floor", "building_age_yrs"]
AMENITIES = ["has_roofdeck", "has_washer_dryer", "has_doorman", "has_elevator", "has_dishwasher", "has_patio", "has_gym"]
BINARY = ["no_fee"] + AMENITIES
CATEGORICAL = ["neighborhood", "submarket", "borough"]
FEATURES = CONTINUOUS + BINARY + CATEGORICAL
COLUMNS = ["rental_id", "building_id", "rent"] + FEATURES


def load_data(path: Path, *, expected_rows: int | None = 5000) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    if set(df.columns) != set(COLUMNS):
        raise ValueError(f"Unexpected schema. Missing: {set(COLUMNS)-set(df.columns)}; extra: {set(df.columns)-set(COLUMNS)}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} source listings, found {len(df):,}. Refusing a partial dataset.")
    for column in ["rental_id", "building_id", "rent"] + CONTINUOUS + BINARY:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if df[["rental_id", "building_id", "rent"]].isna().any().any():
        raise ValueError("Identifiers and target must be present.")
    if not np.isfinite(df["rent"]).all() or (df["rent"] <= 0).any():
        raise ValueError("Rent must be finite and positive. Investigate source data before proceeding.")
    if df["rental_id"].duplicated().any():
        raise ValueError("Repeated rental IDs require investigation; do not split duplicates across folds.")
    for column in BINARY:
        if not set(df[column].dropna().unique()).issubset({0, 1}):
            raise ValueError(f"{column} must contain only 0, 1, or missing values.")
    for column in CATEGORICAL:
        df[column] = df[column].astype(object)
    if df[CATEGORICAL].isna().any().any():
        raise ValueError("Missing locations require an explicit handling decision.")
    numeric = df[CONTINUOUS + BINARY].to_numpy(dtype=float)
    if np.isinf(numeric).any():
        raise ValueError("Infinite predictor values require source investigation.")
    if (df[CONTINUOUS].drop(columns="floor") < 0).any().any() or (df["size_sqft"] <= 0).any():
        raise ValueError("Negative property characteristics or nonpositive size require investigation.")
    return df


def audit_data(df: pd.DataFrame) -> dict:
    counts = df.groupby("building_id").size()
    return {
        "rows": len(df), "columns": len(df.columns), "candidate_predictors": len(FEATURES),
        "buildings": int(counts.size), "buildings_with_multiple_listings": int((counts > 1).sum()),
        "listings_in_repeated_buildings": int(counts[counts > 1].sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items()},
        "borough_counts": {k: int(v) for k, v in df.borough.value_counts().items()},
        "neighborhoods": int(df.neighborhood.nunique()),
        "zero_bathroom_listings": int((df.bathrooms == 0).sum()),
        "fractional_bedroom_listings": int((df.bedrooms % 1 != 0).sum()),
        "cleaning_decision": "Retain source rows, fractional bedrooms, zero bathrooms, and high rents; no data-driven outlier deletion.",
    }


def prepare_data(root: Path, input_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    target = root / "data/raw/streeteasy.csv"
    manifest_path = root / "data/provenance.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if input_path and input_path.resolve() != target.resolve():
        load_data(input_path)
        if hashlib.sha256(input_path.read_bytes()).hexdigest() != EXPECTED_SHA256:
            raise ValueError("Input differs from the pinned upstream source bytes. Preserve its original encoding and line endings, or review it as a separate data snapshot.")
        shutil.copyfile(input_path, target)
    if not target.exists():
        try:
            request = Request(SOURCE_URL, headers={"User-Agent": "StreetEasyRentExplorer/1.0"})
            with urlopen(request, timeout=30) as response:
                payload = response.read()
            target.write_bytes(payload)
        except OSError as exc:
            raise RuntimeError("The complete dataset could not be downloaded. Download the source CSV and run with --input /path/to/streeteasy.csv.") from exc
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Dataset does not match the pinned upstream SHA-256. Review the source before training.")
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("sha256") != digest:
            raise ValueError("Dataset checksum changed. Use a separate project snapshot instead of silently overwriting provenance.")
    df = load_data(target)
    manifest = {
        "source_url": SOURCE_URL, "source_page": SOURCE_PAGE, "source_commit": SOURCE_COMMIT,
        "git_blob_sha": SOURCE_GIT_BLOB, "snapshot_recorded": SNAPSHOT_DATE,
        "sample_period": "June 2016",
        "sha256": digest, "bytes": target.stat().st_size, "rows": len(df), "columns": list(df.columns),
        "version_policy": "Immutable upstream commit URL plus exact-byte SHA-256 and verified Git blob identity. Preserve the original encoding and line endings.",
        "attribution": "StreetEasy rental sample distributed by Codecademy.",
        "publication_note": "Raw data is excluded from Git by default. Preserve source attribution and review redistribution terms before public hosting.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return df, manifest
