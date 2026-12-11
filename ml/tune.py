"""Hyperparameter tuning with Optuna (Stage 4).

Run from the project root:

    python -m ml.tune                        # both models, 25 trials each (~10-15 min)
    python -m ml.tune --model lightgbm --trials 20

**What is hyperparameter tuning?** Settings like the learning rate or tree
depth aren't learned from data; we choose them. Grid search tries every
combination (slow); random search tries random ones. **Optuna** uses a
smarter strategy, TPE (Tree-structured Parzen Estimator), a form of
*Bayesian optimisation*: it remembers which settings scored well and
samples new candidates near them, so it finds good values in fewer trials.

**Pruning.** Each trial runs 5-fold grouped CV. After every fold, Optuna
compares the running score with other trials at the same point. If a trial
is worse than the median of finished trials at the same fold, it is stopped
early (pruned), saving time.

**What we optimise:** cross-validated MAPE (average % error), the main
metric. Tuning only ever sees the TRAINING set. The test set stays locked.

Output:
    models/best_params.json          best settings per model (used by ml.train_advanced)
    reports/optuna.db                the full study (for plots in notebook 04)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.metrics import mean_absolute_percentage_error

from ml import config
from ml.models import TUNABLE
from ml.preprocessing import INPUT_COLUMNS
from ml.split import get_cv
from ml.train_baselines import load_train

BEST_PARAMS_FILE = config.MODELS_DIR / "best_params.json"
STUDY_DB = f"sqlite:///{(config.PROJECT_ROOT / 'reports' / 'optuna.db').as_posix()}"


def _worse_than_median(trial, step: int, value: float, n_startup: int = 8) -> bool:
    """Median stopping rule on the running CV average.

    Optuna's built-in MedianPruner compares a trial's *best* step so far.
    Our steps are CV folds, and fold 0 happens to be the easiest, so "best
    step" would almost always be fold 0 and nothing would ever be pruned.
    So we compare the running average at this fold with the median running
    average of finished trials at the same fold.
    """
    if step == 0:
        return False
    done = trial.study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    if len(done) < n_startup:
        return False
    others = [t.intermediate_values[step] for t in done if step in t.intermediate_values]
    return bool(others) and value > float(np.median(others))


def make_objective(model_name: str, train):
    suggest, build = TUNABLE[model_name]
    X, y, groups = train[INPUT_COLUMNS], train[config.TARGET], train[config.ID_COL]
    folds = list(get_cv().split(X, y, groups))

    def objective(trial):
        pipe = build(suggest(trial))
        scores = []
        for step, (tr, va) in enumerate(folds):
            model = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
            scores.append(100 * mean_absolute_percentage_error(y.iloc[va], model.predict(X.iloc[va])))
            running = float(np.mean(scores))
            trial.report(running, step)                       # running average so far
            if _worse_than_median(trial, step, running):
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    return objective


def tune(model_name: str, n_trials: int = 40, train=None) -> optuna.Study:
    train = load_train() if train is None else train
    study = optuna.create_study(
        study_name=model_name, storage=STUDY_DB, load_if_exists=False,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
    )
    study.optimize(make_objective(model_name, train), n_trials=n_trials, show_progress_bar=False)
    return study


def save_best_params(name: str, study: optuna.Study):
    best = json.loads(BEST_PARAMS_FILE.read_text()) if BEST_PARAMS_FILE.exists() else {}
    best[name] = {"params": study.best_params, "cv_mape": round(study.best_value, 4),
                  "trials": sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
                                 for t in study.trials),
                  "pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)}
    BEST_PARAMS_FILE.parent.mkdir(parents=True, exist_ok=True)
    BEST_PARAMS_FILE.write_text(json.dumps(best, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Tune boosting models with Optuna")
    ap.add_argument("--model", choices=[*TUNABLE, "all"], default="all")
    ap.add_argument("--trials", type=int, default=25)
    args = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train = load_train()
    for name in (TUNABLE if args.model == "all" else [args.model]):
        # start a fresh study each run (delete an old one with the same name)
        try:
            optuna.delete_study(study_name=name, storage=STUDY_DB)
        except KeyError:
            pass
        print(f"Tuning {name} with {args.trials} trials ...")
        study = tune(name, args.trials, train)
        save_best_params(name, study)
        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        print(f"  best CV MAPE {study.best_value:.2f}%  ({pruned} of {len(study.trials)} trials pruned)")
        print(f"  best params: {study.best_params}")
    print(f"\nSaved best settings to {BEST_PARAMS_FILE}")


if __name__ == "__main__":
    main()
