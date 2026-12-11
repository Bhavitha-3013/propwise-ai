"""Grouped stacking ensemble (Stage 4).

**Stacking** combines several different models. Instead of picking one, a
small "meta-model" learns how much to trust each of them:

    house -> Ridge          -> prediction 1 \
          -> Random Forest  -> prediction 2  >  meta-model -> final price
          -> LightGBM       -> prediction 3 /
          -> XGBoost        -> prediction 4

Stage 3 showed why this can help: the linear model handles expensive homes
better (it can extrapolate), the trees handle typical homes better.

**The leakage trap.** The meta-model must learn from predictions the base
models made on houses they did *not* train on, or it would just learn to
trust whichever model memorised the training data best (the Random Forest).
So the base models' training-set predictions are produced *out of fold*,
using the same grouped folds as everywhere else (no house in two folds).

**Why write our own?** scikit-learn's ``StackingRegressor`` can't pass house
ids to its internal folds, so repeat sales could leak there. This version
accepts ``groups``. It also blends in log space with non-negative weights,
which keeps the weights easy to read ("40% LightGBM, 30% XGBoost...").
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.utils.validation import check_is_fitted

from ml import config
from ml.split import get_cv


class GroupStackingRegressor(BaseEstimator, RegressorMixin):
    accepts_groups = True   # tells ml.evaluate to pass house ids to fit()

    def __init__(self, estimators, n_splits: int = 5, n_jobs: int | None = None):
        self.estimators = estimators        # list of (name, estimator) predicting dollars
        self.n_splits = n_splits
        self.n_jobs = n_jobs

    def _base_matrix(self, preds):
        return np.log1p(np.clip(np.column_stack(preds), 1.0, None))

    def fit(self, X, y, groups=None):
        if groups is not None:
            cv = list(get_cv(self.n_splits).split(X, y, groups))
        else:
            cv = KFold(self.n_splits, shuffle=True, random_state=config.RANDOM_STATE)
        # 1. out-of-fold predictions from every base model -> meta-model training data
        oof = [cross_val_predict(clone(est), X, y, cv=cv, n_jobs=self.n_jobs)
               for _, est in self.estimators]
        self.oof_predictions_ = np.column_stack(oof)
        # 2. meta-model: log(price) = intercept + sum(w_i * log(pred_i)), all w_i >= 0
        self.meta_ = LinearRegression(positive=True).fit(self._base_matrix(oof), np.log1p(y))
        # 3. refit every base model on all the training data for future predictions
        self.estimators_ = [(name, clone(est).fit(X, y)) for name, est in self.estimators]
        return self

    def predict(self, X):
        check_is_fitted(self, "meta_")
        preds = [est.predict(X) for _, est in self.estimators_]
        return np.expm1(self.meta_.predict(self._base_matrix(preds)))

    def base_predictions(self, X) -> dict:
        """Each base model's prediction, useful for explaining the blend."""
        check_is_fitted(self, "meta_")
        return {name: est.predict(X) for name, est in self.estimators_}

    @property
    def weights_(self) -> dict:
        check_is_fitted(self, "meta_")
        return {name: float(w) for (name, _), w in zip(self.estimators, self.meta_.coef_)}


def cv_stack_from_oof(oof_preds: np.ndarray, y, folds) -> tuple[np.ndarray, list]:
    """Fast, honest estimate of how well the stack would do.

    ``oof_preds`` already holds, for every training house, each base model's
    prediction from a model that never saw that house. So we can evaluate
    the meta-model with the same folds directly: fit it on the other folds'
    rows, predict this fold's rows. This avoids re-training every base model
    25 times (full nested CV) and gives nearly the same answer.

    Returns the stacked out-of-fold predictions and the meta weights per fold.
    """
    Z = np.log1p(np.clip(oof_preds, 1.0, None))
    ylog = np.log1p(np.asarray(y, dtype=float))
    out = np.full(len(ylog), np.nan)
    weights = []
    for tr, va in folds:
        meta = LinearRegression(positive=True).fit(Z[tr], ylog[tr])
        out[va] = np.expm1(meta.predict(Z[va]))
        weights.append(meta.coef_.copy())
    return out, weights
