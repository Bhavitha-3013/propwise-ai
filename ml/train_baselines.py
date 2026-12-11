"""Stage 3: train and compare the baseline models.

Run from the project root (after ``python -m ml.make_dataset``):

    python -m ml.train_baselines

It cross-validates every model on the TRAINING set only (5-fold, grouped by
house id) and writes:

    reports/baseline_results.csv    one row per model, mean and std of each metric
    reports/baseline_folds.csv      every fold of every model (for charts / stats)

The test set is not touched here. It's kept for the final check in Stage 4,
so that choosing between models never peeks at it.

Why these models, in this order? Each one adds one idea:

==================  =========================================================
Median (dummy)      predicts the median price for everyone: the floor any
                    real model must beat
Linear Regression   straight-line relationships, no regularisation
Ridge               Linear + L2 penalty: shrinks coefficients, handles
                    correlated features (sizes, grade, bathrooms)
Lasso               Linear + L1 penalty: can set coefficients to exactly 0,
                    i.e. automatic feature selection
Decision Tree       learns if/else rules, captures interactions and curves,
                    but overfits easily (high variance)
Random Forest       hundreds of trees on random subsets, averaged: keeps the
                    flexibility, cancels out much of the variance (bagging)
==================  =========================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.tree import DecisionTreeRegressor

from ml import config
from ml.evaluate import cross_validate_model, summarize_cv
from ml.preprocessing import build_model_pipeline

REPORTS_DIR = config.PROJECT_ROOT / "reports"


def load_train() -> pd.DataFrame:
    path = config.PROCESSED_DATA_DIR / "train.csv"
    if not path.exists():
        raise FileNotFoundError("Run `python -m ml.make_dataset` first.")
    return pd.read_csv(path, dtype={"id": str, "zipcode": str}, parse_dates=["date"])


def baseline_models(n_jobs: int = -1) -> dict:
    """name -> full pipeline (preprocessing + model, log target)."""
    rs = config.RANDOM_STATE
    return {
        "Median (dummy)": build_model_pipeline(DummyRegressor(strategy="median"), "tree"),
        "Linear Regression": build_model_pipeline(LinearRegression(), "linear"),
        "Ridge": build_model_pipeline(RidgeCV(alphas=np.logspace(-3, 3, 25)), "linear"),
        "Lasso": build_model_pipeline(LassoCV(alphas=np.logspace(-5, -1, 25), max_iter=20_000,
                                              cv=3, random_state=rs), "linear"),
        "Decision Tree": build_model_pipeline(
            DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=rs), "tree"),
        "Random Forest": build_model_pipeline(
            RandomForestRegressor(n_estimators=300, min_samples_leaf=1, max_features=0.5,
                                  n_jobs=n_jobs, random_state=rs), "tree"),
    }


def main():
    train = load_train()
    summaries, folds = {}, []
    for name, model in baseline_models().items():
        res = cross_validate_model(model, train)
        summaries[name] = summarize_cv(res["folds"])
        folds.append(res["folds"].assign(model=name))
        s = summaries[name]
        print(f"{name:<18}  MAPE {s['MAPE']:5.1f}%  MAE ${s['MAE']:>9,.0f}  "
              f"RMSE ${s['RMSE']:>9,.0f}  R² {s['R2']:.3f} ± {s['R2_std']:.3f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).T.round(4).to_csv(REPORTS_DIR / "baseline_results.csv",
                                             index_label="model")
    pd.concat(folds).round(4).to_csv(REPORTS_DIR / "baseline_folds.csv", index=False)
    print(f"\nSaved results to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
