# StreetEasy Rental Analysis Results

## Dataset and Evaluation

The June 2016 sample contains 5,000 listings in 2,315 buildings. All listings were retained after validation. Development uses 3,947 listings in 1,852 buildings; testing uses 1,053 listings in 463 separate buildings.

The model was selected using five-fold grouped cross-validation before test evaluation. All rents and dollar errors are in USD per month.

## Test Results

| Model | MAE / month | RMSE / month | R² | Within 20% |
| --- | ---: | ---: | ---: | ---: |
| Gradient boosting · engineered · log rent | $696 | $1,191 | 0.850 | 76.9% |
| Global median | $1,984 | $3,299 | -0.150 | 36.7% |
| Borough median | $1,873 | $3,137 | -0.040 | 35.9% |
| Neighborhood median | $1,735 | $2,926 | 0.095 | 38.6% |

The selected model reduces MAE by 59.9% relative to the neighborhood-median baseline. Median absolute error is $371/month.

## Performance by Rent Range

| Asking-rent band | Test listings | MAE / month | Within 20% |
| --- | ---: | ---: | ---: |
| Under $2,500 | 147 | $297 | 72.1% |
| $2,500–4,999 | 597 | $400 | 83.1% |
| $5,000–9,999 | 229 | $1,010 | 72.1% |
| $10,000+ | 80 | $2,739 | 53.8% |

Dollar errors increase with asking rent. Luxury listings are the least accurate segment on this measure.

## Feature Importance

The leading validation features are apartment size, location, bathrooms, building age. Location fields are evaluated together. Importance reflects the fitted model's predictive use of each feature; correlated variables can share importance. These results do not establish causal amenity premiums.

## Limitations

The sample covers one month and three boroughs and is concentrated in Manhattan. It omits factors such as condition and views. Estimates may be less reliable for sparse locations and unusual apartments. Asking rents can differ from signed lease rents. Prediction intervals are not included.

Full subgroup metrics are in `artifacts/subgroup_metrics.csv`; diagnostic plots are in `artifacts/figures/`.

## Reproducibility

The source commit and checksum are recorded in `data/provenance.json`. Python and browser predictions use the same fitted model, preprocessing, and zero floor. Verification results are in `artifacts/release_verification.json`.
