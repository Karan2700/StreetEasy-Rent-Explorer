# StreetEasy NYC Rent Explorer

[Interactive dashboard](https://karan2700.github.io/StreetEasy-Rent-Explorer/StreetEasy_Rent_Explorer.html) · [Analysis report](https://karan2700.github.io/StreetEasy-Rent-Explorer/StreetEasy_Analysis_Report.html)

Predict apartment rents, compare similar listings, and examine rental price differences across Manhattan, Brooklyn, and Queens using 5,000 StreetEasy listings from June 2016. All rents are in USD per month.

## Results

The selected model is gradient boosting with engineered features and a log-transformed rent target. On 1,053 test listings from 463 buildings excluded from training, it achieves:

| Metric | Result |
| --- | ---: |
| Mean absolute error | $696/month |
| Root mean squared error | $1,191/month |
| R² | 0.850 |
| Predictions within 20% of asking rent | 76.9% |
| MAE reduction versus neighborhood-median baseline | 59.9% |

Performance varies by price range. For listings asking $10,000 or more, MAE rises to $2,739/month. See `RESULTS.md` for the full comparison and limitations.

## Project contents

- **Analysis notebook:** data audit, exploratory analysis, model comparison, evaluation, and feature importance.
- **HTML report:** the notebook's charts, tables, and findings in a readable format.
- **Rent explorer:** an offline browser app with rent estimates, asking-rent comparisons, and similar listings.
- **Source code:** data validation, preprocessing, model training, comparable matching, and browser model export.

| File or folder | Purpose |
| --- | --- |
| `StreetEasy_Rent_Analysis.ipynb` | Executed analysis notebook |
| `StreetEasy_Analysis_Report.html` | Readable analysis report |
| `StreetEasy_Rent_Explorer.html` | Interactive rent explorer |
| `src/streeteasy/` | Data processing, modeling, and analysis |
| `web/` | App template and browser inference code |
| `scripts/` | Data download, training, builds, and verification |
| `tests/` | Data, modeling, and browser parity checks |
| `artifacts/` | Metrics, charts, splits, and model exports |
| `data/provenance.json` | Dataset source, version, and checksum |

## Run locally

Open `StreetEasy_Rent_Explorer.html` directly in a browser to use the app. It includes the fitted model and reference listings and works offline.

To run the analysis, use Python 3.10–3.12 for a new environment. The existing results were produced with Python 3.9.6 and the pinned dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/build_notebook.py --execute
python scripts/build_demo.py
```

On Windows, activate the environment with `.venv\Scripts\activate`. Run commands from this folder. To use a local copy of the dataset, run `python scripts/download_data.py --input /absolute/path/to/streeteasy.csv`.

For Jupyter, install `requirements-notebook.txt` and run `jupyter lab`. Keep the notebook alongside `src/` and `data/`.

Run the checks with:

```bash
python -m unittest discover -s tests -v
python scripts/verify_release.py
```

Node.js is required for browser parity verification. Automated verification results are recorded in `artifacts/release_verification.json`.

## Methodology

The dataset contains the rent target, two identifiers, and 17 predictors. Rental and building IDs are excluded from the model; building ID is used to keep related listings together during evaluation. Rent per square foot is used only for descriptive analysis.

Approximately 20% of buildings are reserved for testing with a fixed seed of 27. Five-fold grouped cross-validation on the remaining buildings compares median baselines, linear regression, Ridge, Random Forest, and gradient boosting. Imputation, encoding, scaling, and baseline medians are fitted within each training fold. The model is selected by validation MAE before the test set is evaluated.

Feature engineering adds log size, an amenity count, and a floor-by-elevator interaction. Log-target predictions are transformed back to dollars for evaluation. Predictions are floored at zero in both Python and the browser.

Feature importance is measured on a development validation fold, with location columns shuffled together. Correlated predictors can share importance. Amenity differences and model coefficients describe associations rather than causal effects.

## Comparable listings

The app first matches listings with the same neighborhood and bedroom count within 25% of the entered size. If fewer than three match, it expands the size tolerance to 50%, then tries the same rules within the borough. It displays up to six listings, ranked by relative size difference, with rental ID as a tie-breaker. Rent does not affect matching or ranking.

The reference pool contains development listings only. The app shows the matching rule and available count.

## Limitations

These estimates describe the June 2016 sample. The data covers three boroughs, is concentrated in Manhattan, and omits factors such as apartment condition and views. Results may be less reliable for sparse locations, unusual apartments, and luxury listings. Asking rents may differ from signed lease rents. Prediction intervals are not included.

## Data source

Dataset: [Codecademy StreetEasy sample](https://github.com/Codecademy/datasets/tree/master/streeteasy). The pinned upstream commit and SHA-256 checksum are recorded in `data/provenance.json`.

The raw CSV is excluded from Git by default. The standalone app embeds source-derived reference listings; retain source attribution and check redistribution terms before public hosting.
