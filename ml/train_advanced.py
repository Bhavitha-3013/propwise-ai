"""Stage 4: compare advanced models, pick the best, test it once, save it.

Run from the project root (after ``python -m ml.make_dataset``):

    python -m ml.tune              # optional: re-tune (~10 min). Tuned settings are
                                   # already saved in models/best_params.json
    python -m ml.train_advanced    # ~5 min

What it does, in order:

1. **Cross-validate** every candidate on the training set (5-fold, grouped
   by house id) and log each run to MLflow.
2. **Pick the winner by CV MAPE.** This rule is fixed *before* we look at
   the test set, so the test score can't influence the choice.
3. **Refit the winner on the whole training set** and score it **once** on
   the test set. That's the number to quote on your resume.
4. **Save** the fitted model (``models/propwise_model.joblib``) and a model
   card with its scores and settings (``models/model_card.json``).
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV

from ml import config, tracking
from ml.evaluate import cross_validate_model, regression_metrics, summarize_cv
from ml.models import LGBM_DEFAULTS, lightgbm_pipeline, xgboost_pipeline
from ml.preprocessing import INPUT_COLUMNS, build_model_pipeline
from ml.split import get_cv
from ml.stacking import GroupStackingRegressor, cv_stack_from_oof
from ml.train_baselines import load_train
from ml.tune import BEST_PARAMS_FILE

REPORTS_DIR = config.PROJECT_ROOT / "reports"
MODEL_FILE = config.MODELS_DIR / "propwise_model.joblib"
MODEL_CARD = config.MODELS_DIR / "model_card.json"
STACK_NAME = "Stacking ensemble"


def load_test() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DATA_DIR / "test.csv",
                       dtype={"id": str, "zipcode": str}, parse_dates=["date"])


def load_best_params() -> dict:
    if not BEST_PARAMS_FILE.exists():
        print("No models/best_params.json found: using default settings. "
              "Run `python -m ml.tune` to tune them.")
        return {}
    return {k: v["params"] for k, v in json.loads(BEST_PARAMS_FILE.read_text()).items()}


def candidate_models(best: dict) -> dict:
    """The single models compared in Stage 4 (the stack is built from these)."""
    return {
        "Ridge": build_model_pipeline(RidgeCV(alphas=np.logspace(-3, 3, 25)), "linear"),
        "Random Forest": build_model_pipeline(
            RandomForestRegressor(n_estimators=200, max_features=0.5, min_samples_leaf=2,
                                  n_jobs=-1, random_state=config.RANDOM_STATE), "tree"),
        "LightGBM (default)": lightgbm_pipeline(),
        "LightGBM (tuned)": lightgbm_pipeline(best.get("lightgbm")),
        "XGBoost (tuned)": xgboost_pipeline(best.get("xgboost")),
    }


STACK_MEMBERS = ["Ridge", "Random Forest", "LightGBM (tuned)", "XGBoost (tuned)"]


def build_stack(models: dict, members=STACK_MEMBERS) -> GroupStackingRegressor:
    return GroupStackingRegressor([(n, models[n]) for n in members])


def main():
    t_start = time.perf_counter()
    train, test = load_train(), load_test()
    best = load_best_params()
    models = candidate_models(best)
    y = train[config.TARGET]
    folds = list(get_cv().split(train[INPUT_COLUMNS], y, train[config.ID_COL]))

    # ---------------------------------------------------------- 1. cross-validation
    summaries, all_folds, oof = {}, [], {}
    for name, model in models.items():
        t0 = time.perf_counter()
        res = cross_validate_model(model, train)
        summaries[name] = s = summarize_cv(res["folds"])
        all_folds.append(res["folds"].assign(model=name))
        oof[name] = res["oof_pred"]
        params = best.get({"LightGBM (tuned)": "lightgbm", "XGBoost (tuned)": "xgboost"}.get(name, ""), {})
        with tracking.run(name, params=params or None, tags={"stage": "4", "kind": "cv"}) as log:
            log({f"cv_{k}": s[k] for k in ["MAPE", "MAE", "RMSE", "R2", "MedAE"]})
        print(f"{name:<20} MAPE {s['MAPE']:5.2f}%  MAE ${s['MAE']:>8,.0f}  RMSE ${s['RMSE']:>9,.0f}  "
              f"R² {s['R2']:.4f}   ({time.perf_counter() - t0:.0f}s)")

    # stacking, evaluated on the base models' out-of-fold predictions
    oof_matrix = np.column_stack([oof[m] for m in STACK_MEMBERS])
    stack_oof, fold_weights = cv_stack_from_oof(oof_matrix, y, folds)
    rows = []
    for k, (tr, va) in enumerate(folds):
        m = regression_metrics(y.iloc[va], stack_oof[va])
        rows.append({"fold": k, **{f"val_{a}": b for a, b in m.items()}})
    stack_folds = pd.DataFrame(rows)
    summaries[STACK_NAME] = s = {**{a: stack_folds[f"val_{a}"].mean() for a in ["MAPE", "MAE", "RMSE", "R2", "MedAE"]},
                                 **{f"{a}_std": stack_folds[f"val_{a}"].std() for a in ["MAPE", "MAE", "RMSE", "R2", "MedAE"]}}
    all_folds.append(stack_folds.assign(model=STACK_NAME))
    oof[STACK_NAME] = stack_oof
    mean_w = {m: float(w) for m, w in zip(STACK_MEMBERS, np.mean(fold_weights, axis=0).round(3))}
    # Members the meta-model ignores (weight ~0 in every fold) only add size and
    # training time, so the final ensemble leaves them out. Decided from CV only.
    active = [m for m in STACK_MEMBERS if mean_w[m] > 0.01]
    dropped = [m for m in STACK_MEMBERS if m not in active]
    with tracking.run(STACK_NAME, params={f"weight_{k}": v for k, v in mean_w.items()},
                      tags={"stage": "4", "kind": "cv"}) as log:
        log({f"cv_{k}": s[k] for k in ["MAPE", "MAE", "RMSE", "R2", "MedAE"]})
    print(f"{STACK_NAME:<20} MAPE {s['MAPE']:5.2f}%  MAE ${s['MAE']:>8,.0f}  RMSE ${s['RMSE']:>9,.0f}  "
          f"R² {s['R2']:.4f}   weights {mean_w}")

    REPORTS_DIR.mkdir(exist_ok=True)
    results = pd.DataFrame(summaries).T
    results.round(4).to_csv(REPORTS_DIR / "advanced_results.csv", index_label="model")
    pd.concat(all_folds).round(4).to_csv(REPORTS_DIR / "advanced_folds.csv", index=False)
    pd.DataFrame({"id": train[config.ID_COL], "price": y, **oof}).to_csv(
        REPORTS_DIR / "oof_predictions.csv", index=False)

    # ---------------------------------------------------------- 2. select by CV MAPE
    winner = results["MAPE"].idxmin()
    print(f"\nSelected by lowest CV MAPE: {winner}")

    # ---------------------------------------------------------- 3. refit + one test evaluation
    final = build_stack(models, active) if winner == STACK_NAME else models[winner]
    if winner == STACK_NAME and dropped:
        print(f"Leaving out members with ~0 weight in CV: {', '.join(dropped)}")
    X_tr, X_te = train[INPUT_COLUMNS], test[INPUT_COLUMNS]
    if getattr(final, "accepts_groups", False):
        final.fit(X_tr, y, groups=train[config.ID_COL])
    else:
        final.fit(X_tr, y)
    test_pred = final.predict(X_te)
    test_metrics = regression_metrics(test[config.TARGET], test_pred)
    cv_metrics = {k: float(results.loc[winner, k]) for k in ["MAPE", "MAE", "RMSE", "R2", "MedAE"]}
    print(f"Test set (used once):  MAPE {test_metrics['MAPE']:.2f}%  MAE ${test_metrics['MAE']:,.0f}  "
          f"RMSE ${test_metrics['RMSE']:,.0f}  R² {test_metrics['R2']:.4f}  MedAE ${test_metrics['MedAE']:,.0f}")

    pd.DataFrame({"id": test[config.ID_COL], "price": test[config.TARGET], "predicted": test_pred}).to_csv(
        REPORTS_DIR / "test_predictions.csv", index=False)

    # ---------------------------------------------------------- 4. save model + model card
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_FILE, compress=3)
    card = {
        "model": winner,
        "selection_rule": "lowest 5-fold grouped CV MAPE on the training set",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": len(train), "test_rows": len(test),
        "cv_metrics": cv_metrics, "test_metrics": test_metrics,
        "stack_weights": final.weights_ if hasattr(final, "weights_") else None,
        "stack_cv_weights": mean_w,
        "stack_members_dropped": dropped if winner == STACK_NAME else None,
        "tuned_params": best,
        "input_columns": INPUT_COLUMNS,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "file_size_mb": round(MODEL_FILE.stat().st_size / 1e6, 1),
    }
    MODEL_CARD.write_text(json.dumps(card, indent=2))
    with tracking.run(f"FINAL: {winner}", params={"selection_rule": card["selection_rule"]},
                      tags={"stage": "4", "kind": "final"}) as log:
        log({**{f"cv_{k}": v for k, v in cv_metrics.items()},
             **{f"test_{k}": v for k, v in test_metrics.items()}}, artifact=MODEL_CARD)

    print(f"Saved {MODEL_FILE.name} ({card['file_size_mb']} MB) and {MODEL_CARD.name} "
          f"in {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    main()
