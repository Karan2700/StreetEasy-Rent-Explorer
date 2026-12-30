#!/usr/bin/env python3
"""Update the project overview and findings from saved evaluation results."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def model_label(name):
    return name.replace(" | ", " · ")


def write_summary(root=ROOT):
    results = json.loads((root / 'artifacts/results.json').read_text())
    verification = json.loads((root / 'artifacts/release_verification.json').read_text())
    if verification.get('status') != 'complete':
        raise RuntimeError('Run release verification before updating the summary.')
    test = results['test'][0]
    baseline = next((row for row in results['test'] if row['model'] == 'Neighborhood median'), test)
    improvement = 1 - test['mae'] / baseline['mae']
    overview = (
        "The selected model is gradient boosting with engineered features and a log-transformed rent target. "
        f"On {results['test_rows']:,} test listings from {results['test_buildings']:,} buildings excluded from training, it achieves:\n\n"
        "| Metric | Result |\n| --- | ---: |\n"
        f"| Mean absolute error | ${test['mae']:,.0f}/month |\n"
        f"| Root mean squared error | ${test['rmse']:,.0f}/month |\n"
        f"| R² | {test['r2']:.3f} |\n"
        f"| Predictions within 20% of asking rent | {test['within_20_percent']:.1%} |\n"
        f"| MAE reduction versus neighborhood-median baseline | {improvement:.1%} |\n\n"
    )
    with (root / 'artifacts/subgroup_metrics.csv').open() as source:
        bands = [row for row in csv.DictReader(source) if row['dimension'] == 'price_band']
    luxury = next(row for row in bands if row['segment'] == '$10,000+')
    overview += (
        "Performance varies by price range. For listings asking $10,000 or more, "
        f"MAE rises to ${float(luxury['mae']):,.0f}/month. See `RESULTS.md` for the full comparison and limitations.\n\n"
    )
    readme = (root / 'README.md').read_text()
    readme, count = re.subn(r'(?<=## Results\n\n).*?(?=## Project contents)', lambda _: overview, readme, flags=re.S)
    if count != 1:
        raise ValueError('Expected one Results section in README.md.')
    (root / 'README.md').write_text(readme)

    rows = ['| Model | MAE / month | RMSE / month | R² | Within 20% |',
            '| --- | ---: | ---: | ---: | ---: |']
    for row in results['test']:
        rows.append(f"| {model_label(row['model'])} | ${row['mae']:,.0f} | ${row['rmse']:,.0f} | {row['r2']:.3f} | {row['within_20_percent']:.1%} |")
    band_rows = ['| Asking-rent band | Test listings | MAE / month | Within 20% |',
                 '| --- | ---: | ---: | ---: |']
    for row in bands:
        band_rows.append(f"| {row['segment']} | {row['n']} | ${float(row['mae']):,.0f} | {float(row['within_20_percent']):.1%} |")
    feature_labels = {'size_sqft': 'apartment size', 'Location (joint)': 'location',
                      'bathrooms': 'bathrooms', 'building_age_yrs': 'building age'}
    drivers = ', '.join(feature_labels.get(row['feature'], row['feature'].replace('_', ' '))
                        for row in results['top_drivers'][:4])
    findings = (
        "# StreetEasy Rental Analysis Results\n\n"
        "## Dataset and Evaluation\n\n"
        f"The June 2016 sample contains {results['audit']['rows']:,} listings in {results['audit']['buildings']:,} buildings. "
        "All listings were retained after validation. "
        f"Development uses {results['development_rows']:,} listings in {results['development_buildings']:,} buildings; "
        f"testing uses {results['test_rows']:,} listings in {results['test_buildings']:,} separate buildings.\n\n"
        "The model was selected using five-fold grouped cross-validation before test evaluation. "
        "All rents and dollar errors are in USD per month.\n\n"
        "## Test Results\n\n" + '\n'.join(rows) + '\n\n'
        f"The selected model reduces MAE by {improvement:.1%} relative to the neighborhood-median baseline. "
        f"Median absolute error is ${test['median_absolute_error']:,.0f}/month.\n\n"
        "## Performance by Rent Range\n\n" + '\n'.join(band_rows) + '\n\n'
        "Dollar errors increase with asking rent. Luxury listings are the least accurate segment on this measure.\n\n"
        f"## Feature Importance\n\nThe leading validation features are {drivers}. "
        "Location fields are evaluated together. Importance reflects the fitted model's predictive use of each feature; "
        "correlated variables can share importance. These results do not establish causal amenity premiums.\n\n"
        "## Limitations\n\nThe sample covers one month and three boroughs and is concentrated in Manhattan. "
        "It omits factors such as condition and views. Estimates may be less reliable for sparse locations and unusual apartments. "
        "Asking rents can differ from signed lease rents. Prediction intervals are not included.\n\n"
        "Full subgroup metrics are in `artifacts/subgroup_metrics.csv`; diagnostic plots are in `artifacts/figures/`.\n\n"
        "## Reproducibility\n\nThe source commit and checksum are recorded in `data/provenance.json`. "
        "Python and browser predictions use the same fitted model, preprocessing, and zero floor. "
        "Verification results are in `artifacts/release_verification.json`.\n"
    )
    (root / 'RESULTS.md').write_text(findings)
    print('Updated README.md and RESULTS.md from saved evaluation results.')


if __name__ == '__main__':
    write_summary()
