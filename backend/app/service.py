"""PropWise prediction service: loads the saved models once and answers questions.

The API layer (main.py) stays thin: it validates input and calls these
methods. Keeping the logic here makes it easy to test without HTTP, and to
reuse from a notebook.

Nothing is trained here. Everything comes from files saved by the ml scripts
(all built at once by ``python -m ml.build_models``):

    models/propwise_model.joblib    stacking ensemble       (ml.train_advanced)
    models/interval_model.joblib    90% price ranges        (ml.intervals)
    models/segmentation.joblib      segments + price zones  (ml.segmentation)
    models/versions.json            library versions they were built with
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from backend.app import analytics
from backend.app.lookups import training_data, zip_defaults
from backend.app.schemas import HouseFeatures
from ml import config
from ml.explain import StackExplainer
from ml.intervals import INTERVAL_FILE
from ml.preprocessing import INPUT_COLUMNS
from ml.segmentation import SEGMENT_FILE
from ml.train_advanced import MODEL_CARD, MODEL_FILE

REPORTS = config.PROJECT_ROOT / "reports"
DEFAULT_SALE_DATE = pd.Timestamp("2015-05-27")      # last date in the data
PRICE_NOTE = ("Estimated in 2014-15 King County market prices (the period of the training data). "
              "Today's prices are higher; see the README for how to retrain on newer data.")

BUILD_HINT = "Run: python -m ml.build_models --force"


class ModelsMissing(RuntimeError):
    pass


class PropWiseService:
    def __init__(self):
        missing = [p.name for p in (MODEL_FILE, INTERVAL_FILE, SEGMENT_FILE, MODEL_CARD) if not p.exists()]
        if missing:
            raise ModelsMissing(f"Missing model files: {', '.join(missing)}. {BUILD_HINT}")
        try:
            self.model = joblib.load(MODEL_FILE)
            self.intervals = joblib.load(INTERVAL_FILE)
            seg = joblib.load(SEGMENT_FILE)
        except Exception as e:      # e.g. a file saved by a different XGBoost/scikit-learn version
            raise ModelsMissing(f"Could not load the saved models ({type(e).__name__}: {e}). {BUILD_HINT}") from e
        self.segmenter, self.zones = seg["segmenter"], seg["zones"]
        self.card = json.loads(MODEL_CARD.read_text())
        self.explainer = StackExplainer(self.model, training_data().sample(2000, random_state=config.RANDOM_STATE))
        self.zip_defaults = zip_defaults()

    # ------------------------------------------------------------------ helpers
    def to_frame(self, houses: list[HouseFeatures]) -> pd.DataFrame:
        """Turn validated API inputs into the exact raw columns the model expects."""
        rows = []
        for h in houses:
            z = self.zip_defaults.loc[h.zipcode]
            rows.append({
                "date": pd.Timestamp(h.sale_date) if h.sale_date else DEFAULT_SALE_DATE,
                "bedrooms": h.bedrooms, "bathrooms": h.bathrooms,
                "sqft_living": h.sqft_living, "sqft_lot": h.sqft_lot, "floors": h.floors,
                "waterfront": int(h.waterfront), "view": h.view, "condition": h.condition, "grade": h.grade,
                "sqft_above": h.sqft_living - h.sqft_basement, "sqft_basement": h.sqft_basement,
                "yr_built": h.yr_built, "yr_renovated": h.yr_renovated, "zipcode": h.zipcode,
                "lat": h.lat if h.lat is not None else z.lat,
                "long": h.long if h.long is not None else z.long,
                "sqft_living15": h.sqft_living15 or z.sqft_living15,
                "sqft_lot15": h.sqft_lot15 or z.sqft_lot15,
            })
        return pd.DataFrame(rows)[INPUT_COLUMNS]

    # ------------------------------------------------------------------ core operations
    def predict(self, houses: list[HouseFeatures]) -> list[dict]:
        X = self.to_frame(houses)
        price = self.model.predict(X)
        lo, hi = self.intervals.predict_interval(X, point=price)
        segments = self.segmenter.predict(X)
        zone_ids = self.zones.predict(X["lat"], X["long"])
        zt = self.zones.zones_
        out = []
        for i in range(len(X)):
            z = zt.loc[int(zone_ids[i])]
            out.append({
                "predicted_price": round(float(price[i]), -2),
                "price_range_90": (round(float(lo[i]), -3), round(float(hi[i]), -3)),
                "price_per_sqft": round(float(price[i] / X["sqft_living"].iloc[i]), 1),
                "segment": str(segments[i]),
                "zone": {"zone_id": int(zone_ids[i]), "median_price_per_sqft": round(float(z.median_ppsf), 1),
                         "value_rank": int(z.value_rank), "n_zones": len(zt)},
                "note": PRICE_NOTE,
            })
        return out

    def explain(self, house: HouseFeatures, top: int = 8) -> dict:
        e = self.explainer.explain_one(self.to_frame([house]), top=top)
        return {
            "predicted_price": round(e["predicted_price"], -2),
            "baseline_price": round(e["baseline_price"], -2),
            "effects": [{"feature": x["feature"], "effect_pct": round(x["effect_pct"], 1)} for x in e["effects"]],
        }

    def assess(self, house: HouseFeatures, asking_price: float) -> dict:
        p = self.predict([house])[0]
        pred, (lo, hi) = p["predicted_price"], p["price_range_90"]
        diff = 100 * (asking_price - pred) / pred
        if asking_price < lo:
            verdict, label = "under_priced", "Under-priced"
            msg = (f"The asking price is below the 90% range (${lo:,.0f} to ${hi:,.0f}). "
                   "It looks like a bargain, or the house has issues the data doesn't capture.")
        elif asking_price > hi:
            verdict, label = "over_priced", "Over-priced"
            msg = (f"The asking price is above the 90% range (${lo:,.0f} to ${hi:,.0f}). "
                   "Expect room to negotiate, unless the house has features the model can't see.")
        else:
            verdict = "fair"
            label = "Fair price" if abs(diff) <= 5 else ("Fair, below estimate" if diff < 0 else "Fair, above estimate")
            msg = f"The asking price is inside the 90% range (${lo:,.0f} to ${hi:,.0f})."
        return {"verdict": verdict, "label": label, "asking_price": asking_price, "predicted_price": pred,
                "price_range_90": (lo, hi), "difference_pct": round(diff, 1), "message": msg}

    def compare(self, items) -> dict:
        preds = self.predict([it.house for it in items])
        results = []
        for it, p in zip(items, preds):
            effects = self.explain(it.house, top=3)["effects"][:3]
            results.append({"label": it.label, "predicted_price": p["predicted_price"],
                            "price_range_90": p["price_range_90"], "price_per_sqft": p["price_per_sqft"],
                            "segment": p["segment"], "top_effects": effects})
        by_price = sorted(results, key=lambda r: r["predicted_price"])
        return {"results": results, "cheapest": by_price[0]["label"], "most_expensive": by_price[-1]["label"]}

    # ------------------------------------------------------------------ read-only info
    def metrics(self) -> dict:
        card = self.card
        comparison = pd.read_csv(REPORTS / "advanced_results.csv", index_col="model")[["MAPE", "MAE", "RMSE", "R2"]]
        out = {
            "model": card["model"], "trained_at": card["trained_at"],
            "train_rows": card["train_rows"], "test_rows": card["test_rows"],
            "test_metrics": {k: round(v, 4) for k, v in card["test_metrics"].items()},
            "cv_metrics": {k: round(v, 4) for k, v in card["cv_metrics"].items()},
            "stack_weights": {k: round(v, 3) for k, v in (card.get("stack_weights") or {}).items()},
            "model_comparison_cv": comparison.round(4).reset_index().to_dict(orient="records"),
        }
        ir = REPORTS / "interval_results.json"
        if ir.exists():
            out["price_ranges"] = json.loads(ir.read_text())
        return out

    def meta(self) -> dict:
        z = self.zip_defaults
        return {
            "zipcodes": [{"zipcode": k, "median_price": float(r.median_price), "sales": int(r.sales)}
                         for k, r in z.sort_index().iterrows()],
            "segments": list(self.segmenter.segment_names),
            "default_sale_date": str(DEFAULT_SALE_DATE.date()),
            "price_note": PRICE_NOTE,
        }

    def map_data(self) -> dict:
        data = json.loads((REPORTS / "map_data.json").read_text())
        if not hasattr(self, "_zone_details"):     # computed once, on first request
            train = training_data()
            self._zone_details = analytics.zone_details(train, self.zones, self.segmenter.predict(train))
        data["zone_details"] = self._zone_details
        return data

    def evaluation(self) -> dict:
        """Real test-set predictions vs actual prices: scatter, residuals, error by price band."""
        if not hasattr(self, "_evaluation"):
            self._evaluation = {"model": self.card["model"], **analytics.evaluation(REPORTS)}
        return self._evaluation
