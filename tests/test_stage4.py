"""Tests for Stage 4: boosting pipelines, Optuna objective, stacking, saved model."""
import json

import joblib
import numpy as np
import optuna
import pytest
from sklearn.linear_model import Ridge

from ml import config
from ml.cleaning import clean_raw
from ml.data_loader import load_raw_data
from ml.models import TUNABLE, lightgbm_pipeline, xgboost_pipeline
from ml.preprocessing import INPUT_COLUMNS, build_model_pipeline
from ml.split import get_cv, train_test_split_grouped
from ml.stacking import GroupStackingRegressor, cv_stack_from_oof
from ml.train_advanced import MODEL_CARD, MODEL_FILE


@pytest.fixture(scope="module")
def data():
    train, test = train_test_split_grouped(clean_raw(load_raw_data()))
    return train.sample(2500, random_state=0).reset_index(drop=True), test.head(300)


@pytest.mark.parametrize("build", [lightgbm_pipeline, xgboost_pipeline])
def test_boosting_pipelines_predict_dollars(data, build):
    train, test = data
    pipe = build({"n_estimators": 100}).fit(train[INPUT_COLUMNS], train["price"])
    pred = pipe.predict(test[INPUT_COLUMNS])
    assert (pred > 10_000).all()
    assert np.median(np.abs(pred / test["price"] - 1)) < 0.25


@pytest.mark.parametrize("name", list(TUNABLE))
def test_search_space_builds_valid_model(data, name):
    suggest, build = TUNABLE[name]
    study = optuna.create_study()
    t = study.ask()
    params = suggest(t)
    assert params["n_estimators"] >= 300
    train, _ = data
    build({**params, "n_estimators": 50}).fit(train[INPUT_COLUMNS].head(500), train["price"].head(500))


def test_stacking_uses_groups_and_returns_weights(data):
    train, test = data
    stack = GroupStackingRegressor([
        ("ridge", build_model_pipeline(Ridge(), "linear")),
        ("lgbm", lightgbm_pipeline({"n_estimators": 100})),
    ], n_splits=3)
    stack.fit(train[INPUT_COLUMNS], train["price"], groups=train["id"])
    w = stack.weights_
    assert set(w) == {"ridge", "lgbm"} and all(v >= 0 for v in w.values())
    pred = stack.predict(test[INPUT_COLUMNS])
    assert pred.shape == (len(test),) and (pred > 10_000).all()


def test_cv_stack_from_oof_beats_or_matches_worst_member():
    rng = np.random.default_rng(0)
    y = np.exp(rng.normal(13, 0.5, 2000))
    good = y * np.exp(rng.normal(0, 0.1, 2000))
    bad = y * np.exp(rng.normal(0, 0.4, 2000))
    folds = list(get_cv().split(np.zeros(2000), y, np.arange(2000)))
    stacked, weights = cv_stack_from_oof(np.column_stack([good, bad]), y, folds)
    err = lambda p: np.mean(np.abs(p / y - 1))
    assert err(stacked) <= err(bad)
    assert np.mean(weights, axis=0)[0] > np.mean(weights, axis=0)[1]   # trusts the good model more


@pytest.mark.skipif(not MODEL_FILE.exists(), reason="run `python -m ml.train_advanced` first")
def test_saved_model_loads_and_predicts(data):
    _, test = data
    model = joblib.load(MODEL_FILE)
    pred = model.predict(test[INPUT_COLUMNS])
    assert (pred > 10_000).all()
    card = json.loads(MODEL_CARD.read_text())
    assert card["input_columns"] == INPUT_COLUMNS
    assert card["test_metrics"]["MAPE"] < 15
