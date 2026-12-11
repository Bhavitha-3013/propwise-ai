"""Advanced model definitions (Stage 4).

Gradient boosting, in one paragraph: a Random Forest grows many deep trees
*independently* and averages them (that reduces variance). Boosting grows
many *small* trees **one after another**; each new tree is trained to fix the
errors the previous trees still make, and is added with a small weight (the
learning rate). That steadily reduces bias. Regularisation settings (leaf
size, row/column subsampling, L1/L2 penalties) stop it from overfitting.

Two popular implementations are used:

* **LightGBM** (Microsoft): grows trees leaf-by-leaf, very fast.
* **XGBoost**: grows trees level-by-level, very robust; the classic Kaggle winner.

Both plug into the same Stage 2 "tree" pipeline and train on log(price).
"""
from __future__ import annotations

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from ml import config
from ml.preprocessing import build_model_pipeline

# Sensible starting points (before tuning), so we can measure what tuning adds.
LGBM_DEFAULTS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31)
XGB_DEFAULTS = dict(n_estimators=500, learning_rate=0.05, max_depth=6)


def lightgbm_pipeline(params: dict | None = None, n_jobs: int = -1):
    p = {**LGBM_DEFAULTS, **(params or {})}
    model = LGBMRegressor(**p, subsample_freq=1 if p.get("subsample", 1) < 1 else 0,
                          random_state=config.RANDOM_STATE, n_jobs=n_jobs, verbose=-1)
    return build_model_pipeline(model, "tree")


def xgboost_pipeline(params: dict | None = None, n_jobs: int = -1):
    p = {**XGB_DEFAULTS, **(params or {})}
    model = XGBRegressor(**p, tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=n_jobs)
    return build_model_pipeline(model, "tree")


# ---------------------------------------------------------------- Optuna search spaces
# Each function asks the Optuna "trial" for one value per hyperparameter.
# Log scales (log=True) are used where good values span orders of magnitude.

def suggest_lightgbm(trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 2000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


def suggest_xgboost(trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 2000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


TUNABLE = {
    "lightgbm": (suggest_lightgbm, lightgbm_pipeline),
    "xgboost": (suggest_xgboost, xgboost_pipeline),
}
