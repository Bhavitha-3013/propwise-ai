"""Tests for Stage 3: metrics, grouped cross-validation, error analysis."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from ml.cleaning import clean_raw
from ml.data_loader import load_raw_data
from ml.evaluate import cross_validate_model, error_by_segment, regression_metrics, summarize_cv
from ml.preprocessing import build_model_pipeline
from ml.split import train_test_split_grouped
from ml.train_baselines import baseline_models


@pytest.fixture(scope="module")
def small_train():
    train, _ = train_test_split_grouped(clean_raw(load_raw_data()))
    return train.sample(3000, random_state=0).reset_index(drop=True)


def test_regression_metrics_known_values():
    m = regression_metrics([100, 200], [110, 180])
    assert m["MAE"] == pytest.approx(15)
    assert m["RMSE"] == pytest.approx(np.sqrt((100 + 400) / 2))
    assert m["MAPE"] == pytest.approx(10)          # (10% + 10%) / 2
    assert m["MedAE"] == pytest.approx(15)


def test_cross_validation_gives_every_row_one_prediction(small_train):
    res = cross_validate_model(build_model_pipeline(Ridge(), "linear"), small_train)
    assert len(res["folds"]) == 5
    assert not np.isnan(res["oof_pred"]).any()
    s = summarize_cv(res["folds"])
    assert 0.6 < s["R2"] < 1 and s["MAPE"] < 25


def test_outlier_drop_only_changes_training(small_train):
    res = cross_validate_model(build_model_pipeline(Ridge(), "linear"), small_train,
                               drop_train_outliers=True)
    assert not np.isnan(res["oof_pred"]).any()     # every validation row still scored


def test_error_by_segment_keeps_category_order():
    seg = pd.Series(pd.Categorical(["high", "low", "low"], categories=["low", "high"]))
    out = error_by_segment([100, 100, 100], [110, 90, 100], seg)
    assert list(out.index) == ["low", "high"]
    assert out.loc["high", "MAPE"] == pytest.approx(10)


def test_all_baselines_build():
    assert set(baseline_models()) == {"Median (dummy)", "Linear Regression", "Ridge", "Lasso",
                                      "Decision Tree", "Random Forest"}
