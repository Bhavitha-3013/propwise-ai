"""SHAP explanations for the PropWise model (Stage 5).

**What SHAP answers:** "why did the model predict *this* price for *this*
house?" It splits a prediction into a starting point (the average
prediction) plus one contribution per feature:

    log(price) = base value + contribution(size) + contribution(zip) + ...

The contributions add up exactly to the prediction. They come from Shapley
values in game theory: each feature gets its fair share of the credit,
averaged over every order in which features could be added.

**How we get exact SHAP values for a stacking ensemble.** Our final model is

    log(price) = b + w1*f_ridge(x) + w2*f_lgbm(x) + w3*f_xgb(x)

where each f is that model's log-price prediction. SHAP values add up in the
same way, so the ensemble's SHAP value for a feature is just the weighted sum
of each model's SHAP value for it:

* **LightGBM / XGBoost:** exact TreeSHAP, built into both libraries
  (``pred_contrib``), the same algorithm as the ``shap`` package uses.
* **Ridge:** for a linear model, SHAP is exact and simple:
  ``coef * (x - average x)``.

Feature names differ between the linear and tree pipelines (e.g. Ridge uses
``log_sqft_living`` and spline pieces ``house_age_sp_3``). ``feature_group``
maps them back to one readable name, so contributions are summed per idea.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import xgboost as xgb

from ml.preprocessing import INPUT_COLUMNS

# Human-readable names for the charts and the API
READABLE = {
    "sqft_living": "Living area", "sqft_lot": "Lot size", "sqft_above": "Area above ground",
    "sqft_basement": "Basement area", "has_basement": "Has basement",
    "sqft_living15": "Neighbours' living area", "sqft_lot15": "Neighbours' lot size",
    "living_vs_neighbors": "Size vs neighbours", "lot_vs_neighbors": "Lot vs neighbours",
    "bedrooms": "Bedrooms", "bathrooms": "Bathrooms", "bath_per_bed": "Baths per bedroom",
    "floors": "Floors", "grade": "Build grade", "condition": "Condition", "view": "View",
    "waterfront": "Waterfront", "house_age": "House age", "was_renovated": "Renovated",
    "years_since_renovation": "Years since renovation", "zipcode_te": "Zip code (neighbourhood)",
    "lat": "Latitude", "long": "Longitude", "rot45_x": "Location (diagonal axis)",
    "rot45_y": "Location (diagonal axis 2)", "dist_to_downtown_km": "Distance to downtown",
    "sale_month": "Month of sale", "days_since_start": "Sale date (market trend)",
}

# Location features are grouped into one "Location" idea for the simple view
LOCATION = {"Latitude", "Longitude", "Location (diagonal axis)", "Location (diagonal axis 2)",
            "Distance to downtown"}


def feature_group(model_input: str) -> str:
    """Map a model input name (from either pipeline) to a readable feature name."""
    name = re.sub(r"_sp_\d+$", "", model_input)          # spline piece -> its feature
    name = re.sub(r"^log_", "", name)                     # log_sqft_living -> sqft_living
    return READABLE.get(name, name)


class StackExplainer:
    """Exact SHAP values for the fitted GroupStackingRegressor.

    ``background`` (a sample of training houses) defines the "average house"
    the Ridge contributions are measured against.
    """

    def __init__(self, stack, background: pd.DataFrame):
        self.stack = stack
        self.weights = stack.weights_
        self._ridge_mean = {}
        for name, ttr in stack.estimators_:
            pipe = ttr.regressor_
            if not hasattr(pipe.named_steps["model"], "get_booster") and \
               not hasattr(pipe.named_steps["model"], "booster_"):
                Xt = pipe.named_steps["prep"].transform(background[INPUT_COLUMNS])
                self._ridge_mean[name] = Xt.mean(axis=0)

    def _model_shap(self, name, pipe, X):
        prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
        Xt = prep.transform(X)
        cols = list(prep.get_feature_names_out())
        if hasattr(model, "booster_"):                     # LightGBM
            c = model.booster_.predict(Xt, pred_contrib=True)
        elif hasattr(model, "get_booster"):                # XGBoost
            c = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
        else:                                              # linear model
            mu = self._ridge_mean[name]
            phi = model.coef_ * (Xt - mu)
            base = model.intercept_ + model.coef_ @ mu
            c = np.column_stack([phi, np.full(len(Xt), base)])
        shap = pd.DataFrame(c[:, :-1], columns=cols)
        grouped = shap.T.groupby(feature_group).sum().T      # sum spline pieces etc.
        return grouped, c[:, -1]

    def explain(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Return (contributions in log-price units, base value per row).

        base + contributions.sum(axis=1) == log1p(predicted price), exactly.
        """
        X = X[INPUT_COLUMNS].reset_index(drop=True)
        total, base = None, np.full(len(X), float(self.stack.meta_.intercept_))
        for name, ttr in self.stack.estimators_:
            w = self.weights[name]
            phi, b = self._model_shap(name, ttr.regressor_, X)
            total = w * phi if total is None else total.add(w * phi, fill_value=0.0)
            base = base + w * b
        return total, base

    def explain_one(self, house: pd.DataFrame, top: int = 8, group_location: bool = True) -> dict:
        """A ready-to-display explanation for a single house (used by the API).

        Effects are shown as percentages: +12% means this feature raises the
        price 12% above what it would be at the average value.
        """
        phi, base = self.explain(house)
        s = phi.iloc[0]
        if group_location:
            loc = s[s.index.isin(LOCATION)].sum()
            s = s[~s.index.isin(LOCATION)]
            s["Location (lat/long, distance)"] = loc
        s = s.reindex(s.abs().sort_values(ascending=False).index)
        shown, rest = s.iloc[:top], s.iloc[top:].sum()
        return {
            "baseline_price": float(np.expm1(base[0])),
            "predicted_price": float(np.expm1(base[0] + s.sum())),
            "effects": [{"feature": k, "effect_pct": float(100 * (np.exp(v) - 1)), "log_effect": float(v)}
                        for k, v in shown.items()] +
                       [{"feature": "Other features", "effect_pct": float(100 * (np.exp(rest) - 1)),
                         "log_effect": float(rest)}],
        }
