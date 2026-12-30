#!/usr/bin/env python3
"""Create a standard notebook; execute its Python cells and export readable HTML.

This project uses ordinary Python cells, without magics. The small executor below
captures real stdout and display outputs, fails on errors, and writes standard
nbformat 4.5 JSON. It does not require nbconvert on the build computer.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import html
import io
import json
import re
import sys
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": text.strip()+"\n"}


def code(text):
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": text.strip()+"\n", "execution_count": None, "outputs": []}


def notebook():
    cells = [
        markdown("""# StreetEasy NYC Rent Explorer

## Apartment Rent Analysis

This analysis uses 5,000 StreetEasy listings from June 2016 to estimate monthly rent across Manhattan, Brooklyn, and Queens. It examines rental price differences, compares predictive models, and matches apartments with similar listings. All rents are in USD per month."""),
        markdown("""## 1. Research Questions and Evaluation

How does rent vary with location, size, transit proximity, and amenities? Do nonlinear models improve on linear regression? Which apartments have the largest prediction errors?

Evaluation measures performance on listings in buildings excluded from training. Buildings stay together in every split. Five-fold grouped cross-validation selects a model using development data; approximately 20% of buildings are reserved for testing.

Run the notebook from the project folder, with `src/` and `data/` alongside it. The training cell regenerates the analysis artifacts."""),
        code("""from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from IPython.display import Image

ROOT = next((path for path in [Path.cwd(), *Path.cwd().parents] if (path / 'src/streeteasy').is_dir()), None)
if ROOT is None:
    raise RuntimeError('Open this notebook from the extracted project folder.')
sys.path.insert(0, str(ROOT / 'src'))
from streeteasy.data import FEATURES, CONTINUOUS, BINARY, CATEGORICAL, prepare_data, audit_data
from streeteasy.modeling import split_buildings, find_comparables, predict_rent, validate_apartment
from streeteasy.analysis import run_analysis

pd.set_option('display.max_columns', 24)
pd.set_option('display.float_format', lambda value: f'{value:,.2f}')
print('Project folder:', ROOT.name)"""),
        markdown("""## 2. Data Source and Validation

Source: [Codecademy's StreetEasy dataset](https://github.com/Codecademy/datasets/tree/master/streeteasy).

The dataset contains rent, two identifiers, and 17 predictors covering apartment characteristics, fee status, amenities, and location. Identifiers are excluded from model inputs; building ID is retained for grouped evaluation.

Validation checks the schema, record count, unique rental IDs, and valid targets. Fractional bedrooms, zero bathrooms, and plausible high rents are retained."""),
        code("""source, provenance = prepare_data(ROOT)
audit = audit_data(source)
display(pd.Series({k: v for k, v in audit.items() if not isinstance(v, (list, dict))}, name='Source audit').to_frame())
display(pd.DataFrame({'missing': source.isna().sum(), 'dtype': source.dtypes.astype(str)}))
print('SHA-256:', provenance['sha256'])"""),
        markdown("""## 3. Development and Test Split

Source validation uses the full dataset. Rent-based exploration and model selection use development data only.

Listings from the same building share characteristics, so a random split of individual listings can overstate performance. Grouping by building tests generalization to unseen buildings. The single-month sample does not support time-based evaluation."""),
        code("""development, test = split_buildings(source)
assert not set(development.building_id) & set(test.building_id)
display(pd.DataFrame([
    {'partition': 'development', 'listings': len(development), 'buildings': development.building_id.nunique()},
    {'partition': 'final test', 'listings': len(test), 'buildings': test.building_id.nunique()},
]))
display(development.head())"""),
        markdown("""## 4. Model Training and Selection

The candidates include global, borough, and neighborhood median baselines; linear regression; Ridge; Random Forest; and gradient boosting. Raw and engineered features use the same grouped validation folds. Engineered features include log size, an amenity count, and a floor-by-elevator interaction.

Imputation, encoding, scaling, and baseline medians are fitted within each training fold. Rent per square foot is used only for descriptive analysis because it contains the target. Model selection uses MAE in dollars.

The log-rent candidate uses a direct inverse transformation and is evaluated in dollars. A zero floor is applied consistently to predictions in evaluation and the app."""),
        code("""# Train candidates, evaluate the selected model, and save analysis artifacts.
results = run_analysis(ROOT)
ARTIFACTS = ROOT / 'artifacts'
comparison = pd.read_json(ARTIFACTS / 'validation_results.json')
selection = json.loads((ARTIFACTS / 'selection.json').read_text())
display(comparison.drop(columns='fold_mae'))
print('Frozen selection:', selection['winner'])"""),
        markdown("""## 5. Rent Distributions by Borough

The charts show rent distributions on ordinary and logarithmic scales, followed by borough comparisons. Boxplots hide extreme points for readability; those listings remain in the analysis. Borough medians are unadjusted for differences in apartment characteristics."""),
        code("""def show_chart(filename):
    display(Image(filename=str(ARTIFACTS / 'figures' / filename)))

show_chart('01_rent_distribution.png')
show_chart('02_borough_comparison.png')
display(development.groupby('borough').agg(n=('rent', 'size'), median_rent=('rent', 'median'), median_size=('size_sqft', 'median')))"""),
        markdown("""## 6. Size, Neighborhood, Transit, and Amenities

Neighborhood comparisons include locations with at least 30 development listings. Counts are shown alongside medians. Transit and amenity comparisons are unadjusted associations: apartments with a doorman or gym may also be larger or located in more expensive neighborhoods."""),
        code("""show_chart('03_size_and_rent.png')
show_chart('04_neighborhoods.png')
show_chart('05_transit_and_amenities.png')"""),
        markdown("""## 7. Model Comparison

Compare mean validation MAE, variation across the five building groups, and training error. Error bars show the standard deviation across folds. The configuration with the lowest mean validation MAE is selected before final test evaluation."""),
        code("""show_chart('06_model_comparison.png')
best_baseline = comparison[comparison.model.isin(['Global median', 'Borough median', 'Neighborhood median'])].sort_values('cv_mae').iloc[0]
winner = comparison.iloc[0]
print(f"Selected: {winner['model']}")
print(f"Grouped validation MAE: ${winner['cv_mae']:,.0f}/month")
print(f"Best median baseline validation MAE: ${best_baseline['cv_mae']:,.0f}/month")
print(f"Validation MAE reduction: {(1-winner['cv_mae']/best_baseline['cv_mae']):.1%}")"""),
        markdown("""## 8. Test Performance and Error Analysis

The test set contains buildings excluded from development. MAE measures average absolute dollar error, while RMSE gives greater weight to large errors. R² measures explained variation. The within-10% and within-20% metrics report the share of predictions within those tolerances of asking rent.

Results are also grouped by borough, bedroom count, and fixed rent bands at $2,500, $5,000, and $10,000. Small groups are flagged. These breakdowns identify where performance is weaker."""),
        code("""test_metrics = pd.read_csv(ARTIFACTS / 'test_metrics.csv')
subgroups = pd.read_csv(ARTIFACTS / 'subgroup_metrics.csv')
display(test_metrics)
display(subgroups)
show_chart('07_test_diagnostics.png')
print('Test-only neighborhoods:', results['test_only_neighborhoods'] or 'None')"""),
        markdown("""## 9. Feature Importance

Permutation importance measures the increase in prediction error after shuffling a feature on a development validation fold. Location fields are shuffled together to preserve their hierarchy. The model is fitted only on that fold's training buildings.

Correlated variables can share importance, and these results do not establish causal effects. Ridge coefficients provide a secondary view, with numeric coefficients expressed per training standard deviation."""),
        code("""show_chart('08_prediction_drivers.png')
drivers = pd.read_csv(ARTIFACTS / 'feature_importance.csv')
display(drivers)
coefficients = pd.read_csv(ARTIFACTS / 'ridge_coefficients.csv')
display(coefficients.assign(abs_coefficient=coefficients.coefficient.abs()).sort_values('abs_coefficient', ascending=False).head(15).drop(columns='abs_coefficient'))"""),
        markdown("""## 10. Example Estimate and Comparable Listings

This apartment is drawn from development data to demonstrate the prediction workflow. Independent performance is measured by the test results above.

Comparable listings are matched by location, bedroom count, and size. Rent does not affect matching. The example apartment is excluded from its own comparable set."""),
        code("""import joblib
model = joblib.load(ARTIFACTS / 'rent_model.joblib')
example = development.sort_values('rental_id').iloc[len(development)//2]
apartment = example[FEATURES].to_dict()
errors, cautions = validate_apartment(apartment, development)
assert not errors, errors
estimate = predict_rent(model, pd.DataFrame([apartment]))[0]
print(f"Illustrative historical estimate: ${estimate:,.0f}/month")
print('Apartment:', apartment)
print('Support cautions:', cautions or 'No basic range or location support warning.')
comparable_rows, rule = find_comparables(development[development.rental_id != example.rental_id], apartment)
print('Comparable rule:', rule)
display(comparable_rows[['neighborhood', 'borough', 'bedrooms', 'bathrooms', 'size_sqft', 'rent']])"""),
        markdown("""## 11. Findings

The summary below reports the selected model's test performance, improvement over the neighborhood-median baseline, and leading validation features. Interpret these results alongside subgroup errors and the dataset's June 2016 scope."""),
        code("""measured = results['test'][0]
baseline = next((r for r in results['test'] if r['model'] == 'Neighborhood median'), measured)
print(f"Selected model: {results['winner']}.")
print(f"Final test MAE: ${measured['mae']:,.0f}/month; RMSE: ${measured['rmse']:,.0f}; R²: {measured['r2']:.3f}.")
print(f"Predictions within 20% of recorded rent: {measured['within_20_percent']:.1%}.")
print(f"Test MAE reduction versus neighborhood median: {(1-measured['mae']/baseline['mae']):.1%}.")
print(f"Buildings shared between development and test: {results['building_overlap']}.")
print('Largest validation permutation drivers:', ', '.join(drivers.head(3).feature))
display(subgroups[subgroups.dimension == 'price_band'][['segment', 'n', 'mae', 'rmse', 'small_sample']])"""),
        markdown("""## 12. Reproducibility and Extensions

The source modules handle validation, preprocessing, grouped model selection, comparable matching, and model export. The app runs offline, and verification checks agreement between Python and browser predictions. The dataset version and SHA-256 checksum are recorded in `data/provenance.json`.

Potential extensions include prediction intervals assessed on separate calibration buildings, neighborhood holdout experiments, and an analysis using newer rental data.

References: [Codecademy dataset](https://github.com/Codecademy/datasets/tree/master/streeteasy), [grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data), and [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html)."""),
        code("""display(pd.Series(results['environment'], name='Executed environment').to_frame())
print('Source snapshot SHA-256:', results['provenance']['sha256'])
print('Next: python scripts/build_demo.py')"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9"}, "project": "StreetEasy NYC Rent Explorer", "execution_status": "not_executed"}, "nbformat": 4, "nbformat_minor": 5}


def execute(book, root):
    namespace = {"__name__": "__main__"}
    original = Path.cwd()
    import os
    os.chdir(root)
    try:
        count = 0
        for cell in book["cells"]:
            if cell["cell_type"] != "code":
                continue
            count += 1
            cell["execution_count"] = count
            outputs = cell["outputs"]
            def display(obj):
                data = {}
                png = getattr(obj, "_repr_png_", None)
                if callable(png):
                    value = png()
                    if isinstance(value, tuple): value = value[0]
                    if value: data["image/png"] = base64.b64encode(value).decode() if isinstance(value, bytes) else value
                repr_html = getattr(obj, "_repr_html_", None)
                if callable(repr_html):
                    value = repr_html()
                    if value: data["text/html"] = value
                data["text/plain"] = repr(obj)
                outputs.append({"output_type": "display_data", "metadata": {}, "data": data})
            namespace["display"] = display
            stdout, stderr = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    exec(compile(cell["source"], f"StreetEasy_Notebook_cell_{count}", "exec"), namespace)
            except Exception as exc:
                outputs.append({"output_type": "error", "ename": type(exc).__name__, "evalue": str(exc), "traceback": traceback.format_exc().splitlines()})
                book["metadata"]["execution_status"] = "failed"
                raise
            finally:
                if stdout.getvalue(): outputs.insert(0, {"output_type": "stream", "name": "stdout", "text": stdout.getvalue()})
                if stderr.getvalue(): outputs.append({"output_type": "stream", "name": "stderr", "text": stderr.getvalue()})
            print(f"Executed notebook cell {count}", flush=True)
        book["metadata"]["execution_status"] = "completed"
        book["metadata"]["language_info"]["version"] = sys.version.split()[0]
    finally:
        os.chdir(original)


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2" target="_blank" rel="noopener noreferrer">\1</a>', text)


def markdown_html(text):
    rendered, paragraph = [], []
    def flush():
        if paragraph:
            rendered.append('<p>'+inline(' '.join(paragraph))+'</p>')
            paragraph.clear()
    for line in text.strip().splitlines():
        heading = re.match(r'^(#{1,6})\s+(.+)$', line)
        if heading:
            flush()
            level = len(heading.group(1))
            rendered.append(f'<h{level}>{inline(heading.group(2))}</h{level}>')
        elif not line.strip():
            flush()
        else:
            paragraph.append(line)
    flush()
    return "\n".join(rendered)


def export_html(book, output):
    parts = []
    for cell in book["cells"]:
        if cell["cell_type"] == "markdown":
            parts.append('<section class="narrative">'+markdown_html(cell["source"])+"</section>")
        else:
            parts.append('<section class="execution"><details><summary>Python · cell '+str(cell["execution_count"] or "—")+'</summary><pre><code>'+html.escape(cell["source"])+"</code></pre></details>")
            for item in cell["outputs"]:
                if item["output_type"] == "stream": parts.append('<pre class="output">'+html.escape(item["text"])+"</pre>")
                elif item["output_type"] == "error": parts.append('<pre class="error">'+html.escape(item["evalue"])+"</pre>")
                else:
                    data = item.get("data", {})
                    if "image/png" in data: parts.append('<img alt="Executed analysis figure" src="data:image/png;base64,'+data["image/png"]+'">')
                    elif "text/html" in data: parts.append('<div class="table-wrap">'+data["text/html"]+"</div>")
                    else: parts.append("<pre>"+html.escape(data.get("text/plain", ""))+"</pre>")
            parts.append("</section>")
    status = book["metadata"]["execution_status"]
    banner = "Rental Analysis · June 2016 StreetEasy Sample" if status == "completed" else "Analysis not yet executed"
    css = "body{margin:0;background:#f6f3ea;color:#193d33;font:15px/1.7 Arial,sans-serif}main{max-width:1120px;padding:35px 5vw 70px;margin:auto}header{border-bottom:1px solid #d8d9cd;padding:20px 5vw;font-size:11px;letter-spacing:.14em}h1{font:52px/1.1 Georgia,serif;letter-spacing:-.03em}h2{font:30px/1.25 Georgia,serif;border-top:1px solid #d8d9cd;padding-top:28px;margin-top:45px}p{max-width:850px}.banner{font-size:12px;border-left:3px solid #bf6545;padding:12px 16px;background:#e8e9dc;margin-bottom:25px}a{color:#236952}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;line-height:1.65;background:#eeeee4;padding:18px;border-radius:4px}.execution{margin:18px 0 30px}.execution details{border:1px solid #d8d9cd;border-radius:4px;padding:9px 13px;font-size:12px}.execution summary{cursor:pointer}.execution img{width:100%;height:auto;display:block;margin:20px 0}.table-wrap{overflow:auto;padding:12px 0}table{border-collapse:collapse;font-size:11px;line-height:1.5;background:#fffdf7;max-width:100%}td,th{padding:9px;border:1px solid #e0e2d7;text-align:left!important}th{color:#193d33;background:#e7eddf}.output{background:#fffdf7;border-left:2px solid #79a18c}.error{color:#9c352e}footer{border-top:1px solid #d8d9cd;margin-top:45px;padding-top:20px;font-size:11px;color:#667268}@media(max-width:700px){h1{font-size:36px}h2{font-size:26px}main{padding-inline:20px}body{font-size:14px}}"
    output.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>StreetEasy NYC Rent Explorer · Analysis</title><style>'+css+'</style></head><body><header>STREETEASY · RENTAL ANALYSIS</header><main><div class="banner">'+banner+'</div>'+"\n".join(parts)+'<footer>StreetEasy NYC Rent Explorer · Data: Codecademy</footer></main></body></html>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    book = notebook()
    try:
        if args.execute: execute(book, ROOT)
    finally:
        (ROOT / "StreetEasy_Rent_Analysis.ipynb").write_text(json.dumps(book, indent=1, ensure_ascii=False)+"\n")
        export_html(book, ROOT / "StreetEasy_Analysis_Report.html")
    print(f"Notebook status: {book['metadata']['execution_status']}")
