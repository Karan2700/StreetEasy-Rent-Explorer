"""Executable analysis: real source data, measured results, portable deployment."""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.base import clone

from .data import FEATURES, CONTINUOUS, BINARY, CATEGORICAL, audit_data, prepare_data
from .modeling import (SEED, candidates, compare_models, export_model, find_comparables,
                       metrics, permutation_drivers, predict_rent, split_buildings, subgroup_metrics)

PALETTE = ["#173e35", "#d57751", "#70a393", "#c2b381", "#6d8293"]


def style():
    plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 160, "font.family": "DejaVu Sans",
        "font.size": 10, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelcolor": "#35443e",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#ddd9cd",
        "axes.facecolor": "#fcfbf7", "figure.facecolor": "#fcfbf7", "grid.color": "#e8e5dc",
        "axes.prop_cycle": plt.cycler(color=PALETTE)})


def save_chart(fig, path):
    fig.tight_layout(pad=1.8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def exploration_charts(dev, directory):
    """Target-based exploration uses development data only."""
    style()
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(dev.rent, bins=50, color=PALETTE[0], edgecolor="#fcfbf7")
    axes[0].set(title="The full rental spectrum", xlabel="Recorded monthly rent (USD)", ylabel="Development listings")
    axes[1].hist(np.log10(dev.rent), bins=35, color=PALETTE[1], edgecolor="#fcfbf7")
    axes[1].set(title="The same distribution, log scale", xlabel="log₁₀ recorded monthly rent", ylabel="Development listings")
    save_chart(fig, directory / "01_rent_distribution.png")

    boroughs = [x for x in ["Manhattan", "Brooklyn", "Queens"] if x in set(dev.borough)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column, label in [(axes[0], "rent", "Monthly rent (USD)"), (axes[1], "rent_per_sqft", "Monthly rent / sq ft (USD)")]:
        data = dev.assign(rent_per_sqft=dev.rent/dev.size_sqft)
        box = ax.boxplot([data.loc[data.borough == b, column] for b in boroughs], tick_labels=[f"{b}\nn={(dev.borough==b).sum():,}" for b in boroughs], patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], PALETTE):
            patch.set_facecolor(color); patch.set_alpha(.75)
        ax.set(ylabel=label, title="Location and recorded rent" if column == "rent" else "Comparing rent per square foot")
        ax.grid(axis="y", alpha=.6)
    fig.suptitle("Development sample · boxplots hide points, not training rows", fontsize=10, y=1.02)
    save_chart(fig, directory / "02_borough_comparison.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    for borough, color in zip(boroughs, PALETTE):
        frame = dev[dev.borough == borough]
        ax.scatter(frame.size_sqft, frame.rent, s=12, alpha=.3, color=color, label=borough, rasterized=True)
    ax.set(xlabel="Apartment size (sq ft)", ylabel="Recorded monthly rent (USD)", title="More space, different rental markets")
    ax.legend(frameon=False); ax.grid(alpha=.4)
    save_chart(fig, directory / "03_size_and_rent.png")

    table = dev.groupby("neighborhood").agg(median_rent=("rent", "median"), n=("rent", "size"))
    table = table[table.n >= 30].sort_values("median_rent", ascending=False).head(15).sort_values("median_rent")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([f"{name} (n={int(row.n)})" for name, row in table.iterrows()], table.median_rent, color=PALETTE[0])
    ax.set(xlabel="Median recorded monthly rent (USD)", title="Highest median rents among supported neighborhoods")
    ax.grid(axis="x", alpha=.4)
    save_chart(fig, directory / "04_neighborhoods.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = pd.cut(dev.min_to_subway, [-1, 3, 6, 10, 20, np.inf], labels=["0–3", "4–6", "7–10", "11–20", "21+"])
    transit = dev.groupby(bins, observed=True).rent.agg(["median", "count"])
    axes[0].bar([f"{i} min\nn={int(row['count'])}" for i, row in transit.iterrows()], transit["median"], color=PALETTE[2])
    axes[0].set(ylabel="Median recorded rent (USD)", title="Subway proximity: unadjusted association")
    amenity = []
    for name in ["has_doorman", "has_elevator", "has_gym", "has_washer_dryer"]:
        yes, no = dev.loc[dev[name] == 1, "rent"], dev.loc[dev[name] == 0, "rent"]
        amenity.append((name.removeprefix("has_").replace("_", " "), yes.median()-no.median()))
    axes[1].barh([x[0] for x in amenity], [x[1] for x in amenity], color=PALETTE[1])
    axes[1].set(xlabel="Median rent difference: present − absent (USD)", title="Amenity differences include location effects")
    save_chart(fig, directory / "05_transit_and_amenities.png")
    table.to_csv(directory.parent / "neighborhood_summary.csv")


def evaluation_charts(comparison, test, prediction, drivers, directory):
    style()
    fig, ax = plt.subplots(figsize=(10, 6))
    chart = comparison.head(12).iloc[::-1]
    ax.barh(chart.model, chart.cv_mae, xerr=chart.cv_mae_std, color=[PALETTE[0] if n == comparison.iloc[0].model else PALETTE[2] for n in chart.model], capsize=3)
    ax.set(xlabel="Five-fold grouped validation MAE (USD/month); bars show fold SD", title="Model selection happens before the test set")
    ax.grid(axis="x", alpha=.4)
    save_chart(fig, directory / "06_model_comparison.png")

    residual = prediction - test.rent.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(test.rent, prediction, s=15, alpha=.35, color=PALETTE[0])
    maximum = max(float(test.rent.max()), float(np.max(prediction)))
    axes[0].plot([0, maximum], [0, maximum], color=PALETTE[1], linestyle="--")
    axes[0].set(xlabel="Recorded monthly rent (USD)", ylabel="Predicted monthly rent (USD)", title="Final test: predicted versus recorded")
    axes[1].scatter(prediction, residual, s=15, alpha=.35, color=PALETTE[2])
    axes[1].axhline(0, color=PALETTE[1], linestyle="--")
    axes[1].set(xlabel="Predicted monthly rent (USD)", ylabel="Prediction − recorded rent (USD)", title="Where prediction errors grow")
    save_chart(fig, directory / "07_test_diagnostics.png")

    chart = drivers.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(chart.feature.str.replace("_", " "), chart.mae_increase, xerr=chart["std"], color=PALETTE[0], capsize=3)
    ax.set(xlabel="Increase in validation MAE after shuffling (USD/month)", title="What the fitted model relies on")
    ax.grid(axis="x", alpha=.4)
    save_chart(fig, directory / "08_prediction_drivers.png")


def run_analysis(root: Path, input_path: Path | None = None):
    root = Path(root).resolve()
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    df, provenance = prepare_data(root, input_path)
    audit = audit_data(df)
    dev, test = split_buildings(df)
    exploration_charts(dev, artifacts / "figures")
    comparison, winner, selected, folds = compare_models(dev)
    comparison.to_json(artifacts / "validation_results.json", orient="records", indent=2)
    # Freeze the model and all tuning choices before any final test metrics.
    selection = {"winner": winner, "selection_metric": "lowest mean grouped CV MAE", "seed": SEED,
                 "test_used_for_selection": False, "candidate_count": len(comparison)}
    (artifacts / "selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    drivers, diagnostic_model = permutation_drivers(selected, dev, folds[0])
    drivers.to_csv(artifacts / "feature_importance.csv", index=False)
    selected.fit(dev[FEATURES], dev.rent)
    prediction = predict_rent(selected, test[FEATURES])
    test_results = [{"model": winner, **metrics(test.rent, prediction)}]
    for name in ["Global median", "Borough median", "Neighborhood median"]:
        if name == winner:
            continue
        baseline = candidates()[name].fit(dev[FEATURES], dev.rent)
        test_results.append({"model": name, **metrics(test.rent, predict_rent(baseline, test[FEATURES]))})
    test_results = pd.DataFrame(test_results)
    test_results.to_csv(artifacts / "test_metrics.csv", index=False)
    subgroup = subgroup_metrics(test, prediction)
    subgroup.to_csv(artifacts / "subgroup_metrics.csv", index=False)
    test.assign(prediction=prediction, residual=prediction-test.rent).to_csv(artifacts / "test_predictions.csv", index=False)
    dev.to_csv(artifacts / "development.csv", index=False)
    splits = pd.concat([dev[["rental_id", "building_id"]].assign(partition="development"), test[["rental_id", "building_id"]].assign(partition="test")])
    splits.to_csv(artifacts / "splits.csv", index=False)
    # A raw Ridge model provides an interpretable, explicitly secondary coefficient view.
    ridge = candidates()["Ridge | raw | alpha=30"].fit(dev[FEATURES], dev.rent)
    coefficients = pd.DataFrame({"feature": ridge.named_steps["preprocess"].get_feature_names_out(), "coefficient": ridge.named_steps["regressor"].coef_})
    coefficients.to_csv(artifacts / "ridge_coefficients.csv", index=False)
    evaluation_charts(comparison, test, prediction, drivers, artifacts / "figures")
    joblib.dump(selected, artifacts / "rent_model.joblib", compress=3)
    portable = export_model(selected)
    (artifacts / "model.json").write_text(json.dumps(portable, separators=(",", ":"), allow_nan=False))
    (artifacts / "audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    case_frame = test[FEATURES].head(40).copy()
    cases = [{"input": row.to_dict(), "expected": float(value)} for (_, row), value in zip(case_frame.iterrows(), predict_rent(selected, case_frame))]
    (artifacts / "parity_cases.json").write_text(json.dumps(cases, allow_nan=False))
    locations = dev.groupby(CATEGORICAL).size().reset_index(name="n").sort_values(CATEGORICAL)
    (artifacts / "locations.json").write_text(locations.to_json(orient="records"))
    result = {
        "project": "StreetEasy NYC Rent Explorer", "data_period": "June 2016",
        "audit": audit, "winner": winner, "test": test_results.to_dict(orient="records"),
        "development_rows": len(dev), "test_rows": len(test),
        "development_buildings": int(dev.building_id.nunique()), "test_buildings": int(test.building_id.nunique()),
        "building_overlap": len(set(dev.building_id)&set(test.building_id)),
        "test_only_neighborhoods": sorted(set(test.neighborhood)-set(dev.neighborhood)),
        "top_drivers": drivers.head(6).to_dict(orient="records"),
        "provenance": provenance,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__, "joblib": joblib.__version__},
        "notes": ["All source rows retained after integrity checks.", "Main target-based EDA uses development data only.",
                  "Test results are final diagnostics, not further tuning inputs.", "Nonnegative prediction floor is identical in evaluation and deployment.",
                  "Log-target predictions are direct inverse transforms; evaluated in dollars, without claiming conditional-mean unbiasedness.",
                  "Permutation importance comes from one grouped development validation fold; correlated features may share predictive information.",
                  "No calibrated prediction interval is claimed in this release."]
    }
    (artifacts / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result
