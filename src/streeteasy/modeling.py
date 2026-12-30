"""Leakage-conscious regression and deployment helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score, make_scorer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import AMENITIES, BINARY, CATEGORICAL, CONTINUOUS, FEATURES

SEED = 27


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Deterministic features, without target or identifier access."""
    def __init__(self, engineered=False):
        self.engineered = engineered

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.loc[:, FEATURES].copy()
        if self.engineered:
            result["log_size_sqft"] = np.log1p(result.size_sqft)
            result["amenity_count"] = result[AMENITIES].sum(axis=1, min_count=len(AMENITIES))
            result["floor_elevator"] = result.floor * result.has_elevator
        return result


class LocationMedianRegressor(RegressorMixin, BaseEstimator):
    """Fit location medians only on the current training fold."""
    def __init__(self, level="global"):
        self.level = level

    def fit(self, X, y):
        work = X.copy()
        work["_rent"] = np.asarray(y)
        self.global_ = float(np.median(y))
        self.borough_ = work.groupby("borough")._rent.median().to_dict()
        self.neighborhood_ = work.groupby(["borough", "neighborhood"])._rent.median().to_dict()
        return self

    def predict(self, X):
        if self.level == "global":
            return np.full(len(X), self.global_)
        result = []
        for row in X.itertuples():
            fallback = self.borough_.get(row.borough, self.global_)
            result.append(self.neighborhood_.get((row.borough, row.neighborhood), fallback) if self.level == "neighborhood" else fallback)
        return np.asarray(result)


def make_model(regressor, *, engineered=False, scale=False, log_target=False):
    numeric = CONTINUOUS + BINARY + (["log_size_sqft", "amenity_count", "floor_elevator"] if engineered else [])
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    pre = ColumnTransformer([
        ("numeric", Pipeline(steps), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ], sparse_threshold=0)
    if log_target:
        regressor = TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("features", FeatureBuilder(engineered)), ("preprocess", pre), ("regressor", regressor)])


def predict_rent(model, X):
    """Apply the same nonnegative floor in evaluation and deployment."""
    return np.maximum(0.0, model.predict(X))


def positive_mae(y, prediction):
    return mean_absolute_error(y, np.maximum(0.0, prediction))

MAE_SCORER = make_scorer(positive_mae, greater_is_better=False)


def metrics(y, prediction):
    y, prediction = np.asarray(y), np.maximum(0.0, np.asarray(prediction))
    relative = np.abs(y-prediction)/y
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "r2": float(r2_score(y, prediction)),
        "median_absolute_error": float(median_absolute_error(y, prediction)),
        "within_10_percent": float((relative <= .10).mean()),
        "within_20_percent": float((relative <= .20).mean()),
        "n": int(len(y)),
    }


def candidates():
    result = {
        "Global median": LocationMedianRegressor("global"),
        "Borough median": LocationMedianRegressor("borough"),
        "Neighborhood median": LocationMedianRegressor("neighborhood"),
        "Linear regression | raw": make_model(LinearRegression(), scale=True),
        "Ridge | raw | alpha=30": make_model(Ridge(alpha=30), scale=True),
    }
    for alpha in [3, 30, 300]:
        result[f"Ridge | engineered | alpha={alpha}"] = make_model(Ridge(alpha=alpha), engineered=True, scale=True)
    for leaves in [60, 150]:
        result[f"Random forest | engineered | leaves={leaves}"] = make_model(
            RandomForestRegressor(n_estimators=160, max_leaf_nodes=leaves, min_samples_leaf=3, max_features=.8, random_state=SEED, n_jobs=1), engineered=True)
    for engineered in [False, True]:
        for depth in [2, 3]:
            result[f"Gradient boosting | {'engineered' if engineered else 'raw'} | depth={depth}"] = make_model(
                GradientBoostingRegressor(n_estimators=220, learning_rate=.05, max_depth=depth, min_samples_leaf=8, loss="huber", random_state=SEED), engineered=engineered)
    result["Gradient boosting | engineered | log rent"] = make_model(
        GradientBoostingRegressor(n_estimators=220, learning_rate=.05, max_depth=3, min_samples_leaf=8, loss="squared_error", random_state=SEED), engineered=True, log_target=True)
    return result


def split_buildings(df):
    development, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(df, groups=df.building_id))
    dev, holdout = df.iloc[development].copy(), df.iloc[test].copy()
    assert not set(dev.building_id) & set(holdout.building_id)
    return dev, holdout


def compare_models(dev):
    X, y = dev[FEATURES], dev.rent
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=dev.building_id))
    for train, validation in folds:
        assert not set(dev.iloc[train].building_id) & set(dev.iloc[validation].building_id)
    models, rows = candidates(), []
    for name, model in models.items():
        print(f"Cross-validating: {name}", flush=True)
        scores = cross_validate(model, X, y, cv=folds, scoring=MAE_SCORER, return_train_score=True, n_jobs=1, error_score="raise")
        rows.append({"model": name, "cv_mae": float(-scores["test_score"].mean()),
                     "cv_mae_std": float(scores["test_score"].std()), "train_mae": float(-scores["train_score"].mean()),
                     "mean_fit_seconds": float(scores["fit_time"].mean()),
                     "fold_mae": (-scores["test_score"]).tolist()})
    table = pd.DataFrame(rows).sort_values("cv_mae", kind="stable").reset_index(drop=True)
    name = str(table.iloc[0].model)
    print(f"Selection frozen before test evaluation: {name}", flush=True)
    return table, name, clone(models[name]), folds


def permutation_drivers(model, dev, fold, repeats=5):
    train, validation = fold
    fitted = clone(model).fit(dev.iloc[train][FEATURES], dev.iloc[train].rent)
    X, y = dev.iloc[validation][FEATURES].copy(), dev.iloc[validation].rent
    baseline = positive_mae(y, fitted.predict(X))
    groups = [("Location (joint)", CATEGORICAL)] + [(c, [c]) for c in CONTINUOUS + BINARY]
    rng, rows = np.random.default_rng(SEED), []
    for label, columns in groups:
        changes = []
        for _ in range(repeats):
            order = rng.permutation(len(X))
            shuffled = X.copy()
            shuffled.loc[:, columns] = X.iloc[order][columns].to_numpy()
            changes.append(positive_mae(y, fitted.predict(shuffled))-baseline)
        rows.append({"feature": label, "mae_increase": float(np.mean(changes)), "std": float(np.std(changes))})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False), fitted


def subgroup_metrics(test, prediction):
    work = test.copy()
    work["prediction"] = prediction
    work["price_band"] = pd.cut(work.rent, [0, 2500, 5000, 10000, np.inf], labels=["Under $2,500", "$2,500–4,999", "$5,000–9,999", "$10,000+"], right=False)
    tables = []
    for field in ["borough", "bedrooms", "price_band"]:
        for group, frame in work.groupby(field, observed=True):
            tables.append({"dimension": field, "segment": str(group), **metrics(frame.rent, frame.prediction), "small_sample": len(frame)<30})
    return pd.DataFrame(tables)


def find_comparables(reference, apartment, k=6):
    """Rent is never used to select or rank comparable sample listings."""
    borough = reference[reference.borough == apartment["borough"]].copy()
    neighborhood = borough[borough.neighborhood == apartment["neighborhood"]]
    stages = [
        ("Same neighborhood, same bedroom count, size within 25%", neighborhood, .25, True),
        ("Same neighborhood, same bedroom count, size within 50%", neighborhood, .50, True),
        ("Same borough, same bedroom count, size within 25%", borough, .25, True),
        ("Same borough, same bedroom count, size within 50%", borough, .50, True),
    ]
    chosen = pd.DataFrame()
    label = "No supported comparable sample listings"
    for label, frame, tolerance, _ in stages:
        chosen = frame[(frame.bedrooms == apartment["bedrooms"]) & ((frame.size_sqft/apartment["size_sqft"]-1).abs() <= tolerance)].copy()
        if len(chosen) >= min(3, k):
            break
    if chosen.empty:
        return chosen, label
    chosen["size_difference_pct"] = (chosen.size_sqft/apartment["size_sqft"]-1).abs()*100
    return chosen.sort_values(["size_difference_pct", "rental_id"], kind="stable").head(k), label


def validate_apartment(apartment, reference):
    errors, warnings = [], []
    for name in CONTINUOUS + BINARY:
        value = apartment.get(name)
        if not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
            errors.append(f"{name} must be a finite number.")
            continue
        if name in BINARY and value not in (0, 1):
            errors.append(f"{name} must be 0 or 1.")
        if name == "size_sqft" and value <= 0 or name in ["bedrooms", "bathrooms", "min_to_subway", "building_age_yrs"] and value < 0:
            errors.append(f"{name} is outside its valid range.")
        if name in CONTINUOUS and (value < reference[name].min() or value > reference[name].max()):
            warnings.append(f"{name} is outside the training sample's range.")
    matches = reference[(reference.borough == apartment.get("borough")) & (reference.neighborhood == apartment.get("neighborhood")) & (reference.submarket == apartment.get("submarket"))]
    if matches.empty:
        errors.append("Choose a supported borough, neighborhood, and submarket combination.")
    elif len(matches) < 30:
        warnings.append(f"Only {len(matches)} development listings support this location.")
    return errors, warnings


def _tree_payload(tree):
    return {"left": tree.children_left.tolist(), "right": tree.children_right.tolist(), "feature": tree.feature.tolist(),
            "threshold": tree.threshold.tolist(), "value": tree.value[:, 0, 0].tolist()}


def export_model(model):
    """Portable numerical model; no executable pickle is needed by the browser."""
    if isinstance(model, LocationMedianRegressor):
        return {"kind": "median", "level": model.level, "global": model.global_, "borough": model.borough_,
                "neighborhood": [{"borough": b, "neighborhood": n, "value": v} for (b, n), v in model.neighborhood_.items()]}
    pre = model.named_steps["preprocess"]
    numeric = pre.named_transformers_["numeric"]
    columns = list(pre.transformers_[0][2])
    encoder = pre.named_transformers_["category"]
    scaler = numeric.named_steps.get("scale")
    payload = {
        "engineered": bool(model.named_steps["features"].engineered), "numeric": columns,
        "imputer": numeric.named_steps["imputer"].statistics_.tolist(),
        "mean": scaler.mean_.tolist() if scaler else None, "scale": scaler.scale_.tolist() if scaler else None,
        "categorical": CATEGORICAL, "categories": [x.tolist() for x in encoder.categories_], "log_target": False,
    }
    regressor = model.named_steps["regressor"]
    if isinstance(regressor, TransformedTargetRegressor):
        payload["log_target"] = True
        regressor = regressor.regressor_
    if isinstance(regressor, (LinearRegression, Ridge)):
        payload.update(kind="linear", coefficients=regressor.coef_.tolist(), intercept=float(regressor.intercept_))
    elif isinstance(regressor, RandomForestRegressor):
        payload.update(kind="forest", trees=[_tree_payload(t.tree_) for t in regressor.estimators_])
    elif isinstance(regressor, GradientBoostingRegressor):
        payload.update(kind="boosting", trees=[_tree_payload(t[0].tree_) for t in regressor.estimators_],
                       intercept=float(regressor.init_.constant_[0, 0]), learning_rate=float(regressor.learning_rate))
    else:
        raise TypeError(f"No browser export for {type(regressor).__name__}")
    return payload
