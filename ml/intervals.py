"""Price ranges: quantile regression + conformal calibration (Stage 5).

A single number ("$612,000") hides how sure the model is. A **90% price
range** ("$540K to $700K") says: for houses like this, the real price lands
inside the range 9 times out of 10.

**Step 1: quantile regression.** A normal model predicts the *average* price.
A quantile model predicts a chosen *percentile* instead, by using the
"pinball" loss, which punishes being under the target more than being over
it (or the other way round). We train two LightGBM models: one for the 5th
percentile (lower edge) and one for the 95th (upper edge).

**Step 2: conformal calibration.** Quantile models are often a bit
over-confident: their "90%" ranges may only catch 85% of prices. Conformal
prediction fixes this with a simple, distribution-free rule:

1. Get out-of-fold lower/upper predictions for every training house.
2. For each house, measure how far its true price fell *outside* its range
   (negative if it was inside): ``score = max(lower - y, y - upper)``.
3. Take the 90th percentile of those scores and widen every range by it.

Under mild assumptions this guarantees about 90% coverage on new houses.
(This method is called Conformalized Quantile Regression, CQR.)

**Centred on the main model.** The quantile models are plain LightGBMs; for
very unusual houses (mansions) they can disagree with the more accurate
stacking ensemble. So we use them for the range's *width* only: the range is
placed around the ensemble's prediction, using how far the quantile models'
edges sit from their own middle (a 50th-percentile model). The conformal
step is then measured against the ensemble's out-of-fold predictions. Everything
happens in log-price space, so ranges widen in *percent*: expensive homes get
proportionally wider ranges in dollars.

Run from the project root:

    python -m ml.intervals        # ~2-4 min, after ml.train_advanced; saves models/interval_model.joblib
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import cross_val_predict

from ml import config
from ml.preprocessing import INPUT_COLUMNS, build_model_pipeline
from ml.split import get_cv

INTERVAL_FILE = config.MODELS_DIR / "interval_model.joblib"
REPORTS_DIR = config.PROJECT_ROOT / "reports"


def quantile_pipeline(alpha: float, params: dict | None = None):
    p = {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20,
         **(params or {})}
    model = LGBMRegressor(objective="quantile", alpha=alpha, **p,
                          subsample_freq=1 if p.get("subsample", 1) < 1 else 0,
                          random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
    return build_model_pipeline(model, "tree")


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)) * 100)


class PriceIntervalModel(BaseEstimator):
    """Calibrated (1 - miscoverage) price ranges, e.g. 90% ranges, centred on a
    point prediction from the main model."""

    def __init__(self, miscoverage: float = 0.10, params: dict | None = None, n_splits: int = 5):
        self.miscoverage = miscoverage
        self.params = params
        self.n_splits = n_splits

    def _half_widths(self, lo, mid, hi):
        """Distance (log units) from the middle to each edge; never negative."""
        return np.maximum(mid - lo, 1e-3), np.maximum(hi - mid, 1e-3)

    def fit(self, X, y, point_oof, groups=None):
        """``point_oof``: out-of-fold predictions of the main model for these rows."""
        a = self.miscoverage
        self.models_ = {q: quantile_pipeline(q, self.params) for q in (a / 2, 0.5, 1 - a / 2)}
        cv = list(get_cv(self.n_splits).split(X, y, groups)) if groups is not None else self.n_splits
        lo, mid, hi = (np.log1p(np.clip(cross_val_predict(clone(m), X, y, cv=cv), 1, None))
                       for m in self.models_.values())
        down, up = self._half_widths(lo, mid, hi)
        centre = np.log1p(np.asarray(point_oof, dtype=float))
        ylog = np.log1p(np.asarray(y, dtype=float))
        scores = np.maximum((centre - down) - ylog, ylog - (centre + up))
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - a)) / n)
        self.adjustment_ = float(np.quantile(scores, level, method="higher"))
        self.oof_ = {"lower_raw": np.expm1(centre - down), "upper_raw": np.expm1(centre + up),
                     "lower": np.expm1(centre - down - self.adjustment_),
                     "upper": np.expm1(centre + up + self.adjustment_)}
        for m in self.models_.values():
            m.fit(X, y)
        return self

    def predict_interval(self, X, point, calibrated: bool = True):
        """Return (lower, upper) in dollars around the main model's ``point`` predictions."""
        lo, mid, hi = (np.log1p(np.clip(m.predict(X), 1, None)) for m in self.models_.values())
        down, up = self._half_widths(lo, mid, hi)
        adj = self.adjustment_ if calibrated else 0.0
        c = np.log1p(np.asarray(point, dtype=float))
        return np.expm1(c - down - adj), np.expm1(c + up + adj)


def main():
    from ml.train_advanced import MODEL_FILE, load_best_params, load_test
    from ml.train_baselines import load_train

    t0 = time.perf_counter()
    train, test = load_train(), load_test()
    X, y = train[INPUT_COLUMNS], train[config.TARGET]
    params = load_best_params().get("lightgbm")
    # Use the class from the importable module (not __main__), so the saved file
    # can be loaded later by notebooks and the API.
    from ml.intervals import PriceIntervalModel as Interval
    oof = pd.read_csv(REPORTS_DIR / "oof_predictions.csv", dtype={"id": str})
    assert (oof["id"].to_numpy() == train[config.ID_COL].to_numpy()).all(), "re-run ml.train_advanced"
    model = Interval(miscoverage=0.10, params=params).fit(
        X, y, point_oof=oof["Stacking ensemble"], groups=train[config.ID_COL])

    point = joblib.load(MODEL_FILE).predict(test[INPUT_COLUMNS])
    lo_raw, hi_raw = model.predict_interval(test[INPUT_COLUMNS], point, calibrated=False)
    lo, hi = model.predict_interval(test[INPUT_COLUMNS], point)
    yt = test[config.TARGET]
    o = model.oof_
    res = {
        "target_coverage_%": 90,
        "conformal_adjustment_log": round(model.adjustment_, 4),
        "conformal_adjustment_pct": round(100 * (np.exp(model.adjustment_) - 1), 2),
        "train_oof_coverage_raw_%": round(coverage(y, o["lower_raw"], o["upper_raw"]), 2),
        "train_oof_coverage_calibrated_%": round(coverage(y, o["lower"], o["upper"]), 2),
        "test_coverage_raw_%": round(coverage(yt, lo_raw, hi_raw), 2),
        "test_coverage_calibrated_%": round(coverage(yt, lo, hi), 2),
        "test_median_width_%_of_price": round(float(np.median((hi - lo) / point * 100)), 1),
        "test_median_width_$": round(float(np.median(hi - lo)), 0),
    }
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, INTERVAL_FILE, compress=3)
    (REPORTS_DIR / "interval_results.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"id": test[config.ID_COL], "price": yt, "predicted": point, "lower": lo, "upper": hi,
                  "lower_raw": lo_raw, "upper_raw": hi_raw}).to_csv(REPORTS_DIR / "test_intervals.csv", index=False)
    pd.DataFrame({"id": train[config.ID_COL], "price": y, **o}).to_csv(
        REPORTS_DIR / "oof_intervals.csv", index=False)
    print(json.dumps(res, indent=2))
    print(f"Saved {INTERVAL_FILE.name} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
