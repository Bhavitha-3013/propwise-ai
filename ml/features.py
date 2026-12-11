"""Feature engineering (Stage 2).

Two custom scikit-learn transformers live here:

* ``FeatureEngineer`` turns raw house columns into more useful ones (age,
  distance to downtown, log of areas...). It is **stateless**: each new
  column is computed from the same row only, so it can't leak anything.
* ``OutOfFoldTargetEncoder`` replaces a category (the zip code) with the
  average price of that category, computed **out of fold** so that a house's
  own price is never used to build its own feature.

Because both follow the scikit-learn API (fit / transform), they slot into a
Pipeline. The exact same code then runs at training time and inside the API,
so a prediction request is processed the same way as the training data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted

from ml import config

# Fixed reference date for the time-trend feature (first month of the data).
REFERENCE_DATE = pd.Timestamp("2014-05-01")


# Names of the columns FeatureEngineer adds, in the order it adds them.
NEW_FEATURES = [
    "sale_year", "sale_month", "days_since_start", "house_age", "was_renovated",
    "years_since_renovation", "has_basement", "log_sqft_living", "log_sqft_lot",
    "log_sqft_living15", "log_sqft_lot15", "living_vs_neighbors",
    "lot_vs_neighbors", "bath_per_bed", "dist_to_downtown_km", "rot45_x", "rot45_y",
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance in km between two points on Earth (great-circle distance)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add engineered columns to a cleaned house DataFrame.

    New columns (each one comes from an EDA finding):

    =========================  ==================================================
    sale_year, sale_month      seasonality (spring peak)
    days_since_start           slow market trend over the 13 months
    house_age                  easier to read than yr_built; U-shaped effect
    was_renovated              yr_renovated == 0 means "never", not year 0
    years_since_renovation     age of the most recent work on the house
    has_basement               replaces the collinear sqft_basement
    log_sqft_*                 sizes are skewed; price ~ size on log-log axes
    living_vs_neighbors        bigger than the neighbours' homes? (sqft_living15)
    lot_vs_neighbors           same for the land
    bath_per_bed               layout quality
    dist_to_downtown_km        price per sq ft falls with distance (rho = -0.63)
    rot45_x, rot45_y           lat/long rotated 45 degrees, so tree models can
                               split along diagonal lines as well
    =========================  ==================================================
    """

    def fit(self, X, y=None):
        # Nothing to learn: every feature uses one row only.
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        df = X.copy()
        date = pd.to_datetime(df["date"])

        df["sale_year"] = date.dt.year
        df["sale_month"] = date.dt.month
        df["days_since_start"] = (date - REFERENCE_DATE).dt.days

        df["house_age"] = (df["sale_year"] - df["yr_built"]).clip(lower=0)
        df["was_renovated"] = (df["yr_renovated"] > 0).astype(int)
        last_work = df["yr_renovated"].where(df["yr_renovated"] > 0, df["yr_built"])
        df["years_since_renovation"] = (df["sale_year"] - last_work).clip(lower=0)

        df["has_basement"] = (df["sqft_basement"] > 0).astype(int)
        for col in ["sqft_living", "sqft_lot", "sqft_living15", "sqft_lot15"]:
            df[f"log_{col}"] = np.log1p(df[col])
        df["living_vs_neighbors"] = df["sqft_living"] / df["sqft_living15"]
        df["lot_vs_neighbors"] = df["sqft_lot"] / df["sqft_lot15"]
        # bedrooms may be NaN (cleaned 0s); the result is then NaN and imputed later
        df["bath_per_bed"] = df["bathrooms"] / df["bedrooms"]

        df["dist_to_downtown_km"] = haversine_km(
            df["lat"], df["long"], config.CITY_CENTER_LAT, config.CITY_CENTER_LON)
        # Centre the coordinates first so the rotation is around the city
        dlat = df["lat"] - config.CITY_CENTER_LAT
        dlon = (df["long"] - config.CITY_CENTER_LON) * np.cos(np.radians(config.CITY_CENTER_LAT))
        df["rot45_x"] = (dlon - dlat) / np.sqrt(2)
        df["rot45_y"] = (dlon + dlat) / np.sqrt(2)

        return df.drop(columns=["date"])

    def get_feature_names_out(self, input_features=None):
        kept = [c for c in self.feature_names_in_ if c != "date"]
        return np.asarray(kept + NEW_FEATURES, dtype=object)


class OutOfFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Leakage-safe target encoding for high-cardinality categories.

    **The problem.** Zip code is a strong signal, but it has 70 values.
    One-hot encoding adds 70 sparse columns. Target encoding replaces each zip
    code with the average (log) price of houses in it: one dense, very
    informative column.

    **The trap.** If a house's own price is part of the average used as its
    feature, the feature partly contains the answer (leakage). The model then
    looks great in training and worse on new data. Rare categories make it
    worse: a zip code with 3 sales is basically "the answer" for those 3 rows.

    **The fix (two parts).**
    1. *Out-of-fold* during training: the data is split into K folds, and rows
       in fold k are encoded with averages computed from the other K-1 folds
       only. So no row ever sees its own price.
    2. *Smoothing*: small categories are pulled toward the overall mean,
       ``(n * category_mean + m * global_mean) / (n + m)``, so a zip code with
       few sales can't produce an extreme value.

    At prediction time (``transform``) the averages from the whole training
    set are used, because a new house's price is unknown and can't leak.

    scikit-learn's own ``TargetEncoder`` does the same thing; this version is
    written out so every step is visible, and it works on any sklearn version.
    """

    def __init__(self, n_splits: int = 5, smoothing: float = 20.0,
                 random_state: int = config.RANDOM_STATE):
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state

    # -- helpers ------------------------------------------------------------
    def _stats(self, col: pd.Series, y: np.ndarray, global_mean: float) -> pd.Series:
        g = pd.DataFrame({"c": col.to_numpy(), "y": y}).groupby("c")["y"].agg(["sum", "count"])
        return (g["sum"] + self.smoothing * global_mean) / (g["count"] + self.smoothing)

    @staticmethod
    def _as_frame(X) -> pd.DataFrame:
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return X.astype(str)

    # -- sklearn API ----------------------------------------------------------
    def fit(self, X, y):
        X = self._as_frame(X)
        y = np.asarray(y, dtype=float)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.global_mean_ = float(y.mean())
        self.mappings_ = {c: self._stats(X[c], y, self.global_mean_) for c in X.columns}
        return self

    def transform(self, X):
        check_is_fitted(self, "mappings_")
        X = self._as_frame(X)
        out = np.column_stack([
            X[c].map(self.mappings_[c]).fillna(self.global_mean_).to_numpy(dtype=float)
            for c in self.feature_names_in_
        ])
        return out

    def fit_transform(self, X, y=None, **fit_params):
        """Training path: fit on everything, but return OUT-OF-FOLD encodings."""
        self.fit(X, y)
        X = self._as_frame(X)
        y = np.asarray(y, dtype=float)
        out = np.empty((len(X), self.n_features_in_), dtype=float)
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr_idx, val_idx in kf.split(X):
            fold_mean = float(y[tr_idx].mean())
            for j, c in enumerate(self.feature_names_in_):
                stats = self._stats(X[c].iloc[tr_idx], y[tr_idx], fold_mean)
                out[val_idx, j] = (X[c].iloc[val_idx].map(stats)
                                   .fillna(fold_mean).to_numpy(dtype=float))
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_te" for c in self.feature_names_in_], dtype=object)
