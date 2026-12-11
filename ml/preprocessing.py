"""Preprocessing pipelines (Stage 2).

A **Pipeline** chains steps so they always run in the same order and are
fitted together:

    raw house rows
      -> FeatureEngineer      (add engineered columns)
      -> ColumnTransformer    (impute, scale, encode; different per column type)
      -> model                (added in Stage 3)

wrapped in a **TransformedTargetRegressor**, which trains on log(price) and
turns predictions back into dollars automatically.

Why bother? Every learned statistic (medians for imputation, means for scaling,
zip-code averages) is computed during ``fit`` on the training data only. Run
inside cross-validation, the pipeline is re-fitted on each training fold, so
the validation fold never leaks into preprocessing. This is the most common
source of over-optimistic ML results, and pipelines prevent it by design.

There are two flavours, because different models need different inputs:

* ``"linear"`` (Linear/Ridge/Lasso): log-sized areas, scaled features, spline
  curves for non-linear effects (age, distance, lat/long), and no collinear
  duplicates.
* ``"tree"`` (Decision Tree, Random Forest, XGBoost/LightGBM): raw values are
  fine (trees don't care about scale or skew), so we just impute and encode.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from ml.features import FeatureEngineer, OutOfFoldTargetEncoder

# ---------------------------------------------------------------- column sets
ORDINAL = ["grade", "view", "condition"]          # ordered ratings, kept as numbers
BINARY = ["waterfront", "was_renovated", "has_basement"]
CATEGORICAL = ["zipcode"]                          # -> out-of-fold target encoding

LINEAR_NUMERIC = [
    "bedrooms", "bathrooms", "floors", "log_sqft_living", "log_sqft_lot",
    "log_sqft_living15", "log_sqft_lot15", "living_vs_neighbors",
    "bath_per_bed", "years_since_renovation", "days_since_start",
]
LINEAR_SPLINE = ["house_age", "dist_to_downtown_km", "lat", "long"]  # curved effects

TREE_NUMERIC = [
    "bedrooms", "bathrooms", "floors", "sqft_living", "sqft_lot", "sqft_above",
    "sqft_basement", "sqft_living15", "sqft_lot15", "house_age",
    "years_since_renovation", "living_vs_neighbors", "lot_vs_neighbors",
    "bath_per_bed", "lat", "long", "dist_to_downtown_km", "rot45_x", "rot45_y",
    "sale_month", "days_since_start",
]

# Raw input columns a request must contain (the API in Stage 7 validates these).
INPUT_COLUMNS = [
    "date", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "grade", "sqft_above", "sqft_basement",
    "yr_built", "yr_renovated", "zipcode", "lat", "long", "sqft_living15", "sqft_lot15",
]


def build_column_transformer(kind: str = "tree") -> ColumnTransformer:
    """Per-column-type preprocessing. ``kind`` is "linear" or "tree"."""
    zip_encoder = OutOfFoldTargetEncoder()

    if kind == "linear":
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),          # mean 0, std 1: needed for Ridge/Lasso
        ])
        spline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            # 3rd-degree splines let a linear model draw smooth curves,
            # e.g. the U-shaped price-vs-age effect found in the EDA
            ("spline", SplineTransformer(n_knots=6, degree=3, extrapolation="linear")),
        ])
        steps = [
            ("num", numeric, LINEAR_NUMERIC + ORDINAL),
            ("spline", spline, LINEAR_SPLINE),
            ("bin", "passthrough", BINARY),
            ("zip", Pipeline([("te", zip_encoder), ("scale", StandardScaler())]), CATEGORICAL),
        ]
    elif kind == "tree":
        steps = [
            ("num", SimpleImputer(strategy="median"), TREE_NUMERIC + ORDINAL),
            ("bin", "passthrough", BINARY),
            ("zip", zip_encoder, CATEGORICAL),
        ]
    else:
        raise ValueError("kind must be 'linear' or 'tree'")

    return ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False)


def build_preprocessor(kind: str = "tree") -> Pipeline:
    """FeatureEngineer + ColumnTransformer, ready to put in front of a model."""
    return Pipeline([
        ("features", FeatureEngineer()),
        ("columns", build_column_transformer(kind)),
    ])


def build_model_pipeline(model, kind: str = "tree") -> TransformedTargetRegressor:
    """Full pipeline: raw rows in, price in dollars out.

    The model is trained on log1p(price); predictions are converted back with
    expm1, so callers always see dollars.
    """
    pipe = Pipeline([("prep", build_preprocessor(kind)), ("model", model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1,
                                      check_inverse=False)
