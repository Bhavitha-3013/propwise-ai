"""Model evaluation helpers (Stage 3 onwards).

Metrics we report, and what each one tells you:

=========  =====================================================================
MAE        average error in dollars: "we're off by $X on a typical house"
RMSE       like MAE, but big misses count much more (sensitive to luxury homes)
R²         share of the price variation the model explains (1.0 = perfect)
MAPE       average error in percent: fair across cheap and expensive homes
MedAE      median error in dollars: half of all predictions are closer than this
=========  =====================================================================

All cross-validation here is **grouped by house id** (see ml/split.py), and
the whole pipeline is re-fitted inside every fold, so the validation fold
never leaks into preprocessing.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             median_absolute_error, r2_score, root_mean_squared_error)

from ml import config
from ml.cleaning import local_outlier_mask
from ml.preprocessing import INPUT_COLUMNS
from ml.split import get_cv


def regression_metrics(y_true, y_pred) -> dict:
    """The five metrics above, as plain floats."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE": float(100 * mean_absolute_percentage_error(y_true, y_pred)),
        "MedAE": float(median_absolute_error(y_true, y_pred)),
    }


def cross_validate_model(estimator, train: pd.DataFrame, n_splits: int = 5,
                         drop_train_outliers: bool = False) -> dict:
    """Grouped K-fold cross-validation, written out step by step.

    For each fold: fit a fresh copy of the pipeline on the training part,
    predict the validation part, and score both parts (the train score shows
    overfitting). Returns per-fold scores plus out-of-fold predictions, which
    are a prediction for every training house from a model that never saw it.

    ``drop_train_outliers=True`` removes local price outliers from the
    *training part of each fold only*. Validation folds are never filtered,
    so the comparison stays honest.
    """
    X, y, groups = train[INPUT_COLUMNS], train[config.TARGET], train[config.ID_COL]
    oof = np.full(len(train), np.nan)
    rows = []
    for fold, (tr, va) in enumerate(get_cv(n_splits).split(X, y, groups)):
        if drop_train_outliers:
            keep = ~local_outlier_mask(train.iloc[tr]).to_numpy()
            tr = tr[keep]
        model = clone(estimator)
        t0 = time.perf_counter()
        if getattr(model, "accepts_groups", False):     # e.g. the stacking ensemble
            model.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
        else:
            model.fit(X.iloc[tr], y.iloc[tr])
        fit_s = time.perf_counter() - t0
        pred_va = model.predict(X.iloc[va])
        pred_tr = model.predict(X.iloc[tr])
        oof[va] = pred_va
        val = regression_metrics(y.iloc[va], pred_va)
        trn = regression_metrics(y.iloc[tr], pred_tr)
        rows.append({"fold": fold, "fit_seconds": fit_s,
                     **{f"val_{k}": v for k, v in val.items()},
                     **{f"train_{k}": v for k, v in trn.items()}})
    return {"folds": pd.DataFrame(rows), "oof_pred": oof}


def summarize_cv(folds: pd.DataFrame) -> dict:
    """Mean and standard deviation across folds for the headline metrics."""
    out = {}
    for m in ["MAE", "RMSE", "R2", "MAPE", "MedAE"]:
        out[m] = folds[f"val_{m}"].mean()
        out[f"{m}_std"] = folds[f"val_{m}"].std()
        out[f"train_{m}"] = folds[f"train_{m}"].mean()
    out["fit_seconds"] = folds["fit_seconds"].mean()
    return out


def error_by_segment(y_true, y_pred, segment: pd.Series) -> pd.DataFrame:
    """MAPE / MAE per group (e.g. price band). Shows *where* a model struggles."""
    seg = pd.Series(segment).reset_index(drop=True)   # keeps category order (e.g. price bands)
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred), "seg": seg})
    d["ape"] = (d.p - d.y).abs() / d.y * 100
    d["ae"] = (d.p - d.y).abs()
    d["bias"] = (d.p - d.y) / d.y * 100
    g = d.groupby("seg", observed=True)
    return pd.DataFrame({"houses": g.size(), "MAPE": g.ape.mean(), "MAE": g.ae.mean(),
                         "median_bias_%": g.bias.median()})
