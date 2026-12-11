"""Market segmentation and geospatial price zones (Stage 6).

Two kinds of clustering, two different questions:

1. **Property segments** (K-Means on *house* features): "what kind of home
   is this?" Clustering is *unsupervised*: it groups houses by similarity
   without looking at price. So a new house can be placed in a segment
   before we know its price, and the API can say "this is an Upscale
   suburban home".

2. **Geospatial price zones** (K-Means on *map coordinates*): "which
   micro-market is this in?" We cut the county into compact areas, then
   describe each area by its median price per sq ft. These zones power the
   map in the app.

K-Means in one paragraph: pick k centre points, assign every house to its
nearest centre, move each centre to the average of its houses, and repeat
until nothing changes. Features are standardised first (mean 0, std 1),
because otherwise "sq ft" (thousands) would drown out "grade" (1-13).

Run from the project root:

    python -m ml.segmentation      # ~30 s; saves models/segmentation.joblib + reports + map
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from ml import config
from ml.features import FeatureEngineer
from ml.preprocessing import INPUT_COLUMNS

SEGMENT_FILE = config.MODELS_DIR / "segmentation.joblib"
REPORTS_DIR = config.PROJECT_ROOT / "reports"

# Features that describe *what kind of property* it is (no price!)
SEGMENT_FEATURES = ["log_sqft_living", "log_sqft_lot", "grade", "house_age", "dist_to_downtown_km"]


def to_km(lat, lon):
    """Project lat/long to flat x/y kilometres around downtown Seattle, so that
    K-Means distances are real distances (1° of longitude is only ~75 km here)."""
    x = (np.asarray(lon) - config.CITY_CENTER_LON) * 111.32 * np.cos(np.radians(config.CITY_CENTER_LAT))
    y = (np.asarray(lat) - config.CITY_CENTER_LAT) * 110.57
    return np.column_stack([x, y])


def choose_k(Z, k_values=range(2, 11), sample: int = 5000, random_state: int = config.RANDOM_STATE):
    """Inertia (for the elbow plot) and silhouette score for each k.

    * **Inertia**: total squared distance of houses to their centre. It always
      falls as k grows; look for the "elbow" where it stops falling fast.
    * **Silhouette** (-1 to 1): how much closer each house is to its own
      cluster than to the next one. Higher = better separated clusters.
    """
    idx = np.random.default_rng(random_state).choice(len(Z), min(sample, len(Z)), replace=False)
    rows = []
    for k in k_values:
        km = KMeans(k, n_init=10, random_state=random_state).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Z[idx], km.labels_[idx])})
    return pd.DataFrame(rows).set_index("k")


def _name_segments(profile: pd.DataFrame) -> dict:
    """Give the 5 segments readable names from their profiles, using rules
    (not cluster numbers, which can change between library versions)."""
    if len(profile) != 5:
        return {c: f"Segment {i + 1}" for i, c in enumerate(profile.index)}
    names, left = {}, list(profile.index)
    rural = profile.loc[left, "lot_sqft"].idxmax(); names[rural] = "Rural & acreage"; left.remove(rural)
    town = profile.loc[left, "lot_sqft"].idxmin(); names[town] = "New urban townhomes"; left.remove(town)
    upscale = profile.loc[left, "grade"].idxmax(); names[upscale] = "Upscale suburban"; left.remove(upscale)
    classic = profile.loc[left, "house_age"].idxmax(); names[classic] = "Classic city homes"; left.remove(classic)
    names[left[0]] = "Affordable outer suburbs"
    return names


class MarketSegmenter(BaseEstimator, TransformerMixin):
    """FeatureEngineer -> standardise -> K-Means, with readable segment names."""

    def __init__(self, n_segments: int = 5, random_state: int = config.RANDOM_STATE):
        self.n_segments = n_segments
        self.random_state = random_state

    def _features(self, X):
        return FeatureEngineer().fit(X[INPUT_COLUMNS]).transform(X[INPUT_COLUMNS])[SEGMENT_FEATURES]

    def fit(self, X, y=None):
        F = self._features(X)
        self.medians_ = F.median()
        self.scaler_ = StandardScaler().fit(F.fillna(self.medians_))
        Z = self.scaler_.transform(F.fillna(self.medians_))
        self.kmeans_ = KMeans(self.n_segments, n_init=10, random_state=self.random_state).fit(Z)
        labels = self.kmeans_.labels_
        prof = pd.DataFrame({"lot_sqft": np.expm1(F["log_sqft_lot"]), "grade": F["grade"],
                             "house_age": F["house_age"], "seg": labels}).groupby("seg").median()
        self.names_ = {int(k): v for k, v in _name_segments(prof).items()}
        return self

    def transform(self, X):
        """Distance to each segment centre (useful as model features)."""
        check_is_fitted(self, "kmeans_")
        return self.kmeans_.transform(self.scaler_.transform(self._features(X).fillna(self.medians_)))

    def predict(self, X) -> np.ndarray:
        check_is_fitted(self, "kmeans_")
        labels = self.kmeans_.predict(self.scaler_.transform(self._features(X).fillna(self.medians_)))
        return np.array([self.names_[int(l)] for l in labels], dtype=object)

    @property
    def segment_names(self):
        return [self.names_[i] for i in range(self.n_segments)]


class GeoZones(BaseEstimator):
    """K-Means on map coordinates (km) -> compact micro-market zones."""

    def __init__(self, n_zones: int = 30, random_state: int = config.RANDOM_STATE):
        self.n_zones = n_zones
        self.random_state = random_state

    def fit(self, lat, lon, price=None, sqft=None):
        xy = to_km(lat, lon)
        self.kmeans_ = KMeans(self.n_zones, n_init=10, random_state=self.random_state).fit(xy)
        if price is not None:
            d = pd.DataFrame({"zone": self.kmeans_.labels_, "lat": np.asarray(lat), "long": np.asarray(lon),
                              "price": np.asarray(price), "ppsf": np.asarray(price) / np.asarray(sqft)})
            self.zones_ = d.groupby("zone").agg(houses=("price", "size"), lat=("lat", "mean"), long=("long", "mean"),
                                                median_price=("price", "median"), median_ppsf=("ppsf", "median"))
            # rank zones from most to least expensive per sq ft (1 = most expensive)
            self.zones_["value_rank"] = self.zones_["median_ppsf"].rank(ascending=False).astype(int)
        return self

    def predict(self, lat, lon) -> np.ndarray:
        check_is_fitted(self, "kmeans_")
        return self.kmeans_.predict(to_km(lat, lon))


class ClusterFeatures(BaseEstimator, TransformerMixin):
    """Clustering as feature engineering (experiment in notebook 06).

    Adds two kinds of columns to the raw house rows:
    * ``geo_zone``: which geospatial zone the house is in (a category, which the
      pipeline then target-encodes out of fold, like the zip code);
    * ``seg_dist_0..k``: distance to each property-segment centre.

    Both clusterings are fitted inside ``fit`` on the training rows only and
    never see prices, so they can't leak the answer.
    """

    def __init__(self, n_zones: int = 30, n_segments: int = 5):
        self.n_zones = n_zones
        self.n_segments = n_segments

    def fit(self, X, y=None):
        self.zones_ = GeoZones(self.n_zones).fit(X["lat"], X["long"])
        self.segmenter_ = MarketSegmenter(self.n_segments).fit(X)
        return self

    def transform(self, X):
        out = X.copy()
        out["geo_zone"] = self.zones_.predict(X["lat"], X["long"]).astype(str)
        d = self.segmenter_.transform(X)
        for i in range(d.shape[1]):
            out[f"seg_dist_{i}"] = d[:, i]
        return out


def lightgbm_with_clusters(params: dict | None = None, n_zones: int = 30):
    """Tuned LightGBM + cluster features, same leakage-safe setup as Stage 4."""
    from lightgbm import LGBMRegressor
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    from ml.features import OutOfFoldTargetEncoder
    from ml.preprocessing import BINARY, ORDINAL, TREE_NUMERIC

    p = {**(params or {})}
    cols = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"),
         TREE_NUMERIC + ORDINAL + [f"seg_dist_{i}" for i in range(5)]),
        ("bin", "passthrough", BINARY),
        ("cat", OutOfFoldTargetEncoder(), ["zipcode", "geo_zone"]),
    ], verbose_feature_names_out=False)
    model = LGBMRegressor(**p, subsample_freq=1 if p.get("subsample", 1) < 1 else 0,
                          random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
    pipe = Pipeline([("clusters", ClusterFeatures(n_zones)), ("features", FeatureEngineer()),
                     ("columns", cols), ("model", model)])
    return TransformedTargetRegressor(pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False)


def segment_profiles(df: pd.DataFrame, segments) -> pd.DataFrame:
    d = df.assign(segment=segments, ppsf=df.price / df.sqft_living,
                  house_age=df.date.dt.year - df.yr_built)
    return d.groupby("segment").agg(
        houses=("price", "size"), share_pct=("price", lambda s: 100 * len(s) / len(d)),
        median_price=("price", "median"), median_ppsf=("ppsf", "median"),
        median_sqft=("sqft_living", "median"), median_lot=("sqft_lot", "median"),
        median_grade=("grade", "median"), median_age=("house_age", "median"),
        waterfront_pct=("waterfront", lambda s: 100 * s.mean()),
        lat=("lat", "mean"), long=("long", "mean"),
    ).sort_values("median_price")


def main():
    from ml.mapping import build_map
    from ml.train_advanced import load_test
    from ml.train_baselines import load_train

    train, test = load_train(), load_test()
    # Import from the module (not __main__) so the saved file loads anywhere
    from ml.segmentation import GeoZones as _Zones, MarketSegmenter as _Seg
    seg = _Seg(n_segments=5).fit(train)
    zones = _Zones(n_zones=30).fit(train.lat, train.long, train.price, train.sqft_living)

    train_seg, test_seg = seg.predict(train), seg.predict(test)
    profiles = segment_profiles(train, train_seg)
    print(profiles.round(1).to_string())

    REPORTS_DIR.mkdir(exist_ok=True)
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"segmenter": seg, "zones": zones}, SEGMENT_FILE, compress=3)
    profiles.round(2).to_csv(REPORTS_DIR / "segment_profiles.csv")
    zones.zones_.round(4).to_csv(REPORTS_DIR / "geo_zones.csv")
    pd.DataFrame({"id": test[config.ID_COL], "segment": test_seg,
                  "zone": zones.predict(test.lat, test.long)}).to_csv(REPORTS_DIR / "test_segments.csv", index=False)

    # Small JSON for the web frontend's map (Stage 8)
    map_data = {
        "segments": profiles.reset_index().round(2).to_dict(orient="records"),
        "zones": zones.zones_.reset_index().round(4).to_dict(orient="records"),
    }
    (REPORTS_DIR / "map_data.json").write_text(json.dumps(map_data, indent=1))

    path = build_map(train.assign(segment=train_seg), zones.zones_)
    from ml.build_models import write_versions
    write_versions()          # records the library versions the models were built with
    print(f"\nSaved {SEGMENT_FILE.name}, segment/zone reports and the interactive map: {path}")


if __name__ == "__main__":
    main()
