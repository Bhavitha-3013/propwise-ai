"""Tests for Stage 5: SHAP explanations and calibrated price ranges."""
import joblib
import numpy as np
import pytest

from ml.cleaning import clean_raw
from ml.data_loader import load_raw_data
from ml.explain import StackExplainer, feature_group
from ml.intervals import PriceIntervalModel, coverage
from ml.preprocessing import INPUT_COLUMNS
from ml.split import train_test_split_grouped
from ml.train_advanced import MODEL_FILE


@pytest.fixture(scope="module")
def data():
    return train_test_split_grouped(clean_raw(load_raw_data()))


def test_feature_group_maps_both_pipelines():
    assert feature_group("log_sqft_living") == feature_group("sqft_living") == "Living area"
    assert feature_group("house_age_sp_3") == "House age"
    assert feature_group("zipcode_te") == "Zip code (neighbourhood)"


@pytest.mark.skipif(not MODEL_FILE.exists(), reason="run `python -m ml.train_advanced` first")
def test_shap_values_add_up_to_prediction(data):
    train, test = data
    model = joblib.load(MODEL_FILE)
    ex = StackExplainer(model, train.sample(300, random_state=0))
    X = test[INPUT_COLUMNS].head(50)
    phi, base = ex.explain(X)
    assert np.allclose(base + phi.sum(axis=1).to_numpy(), np.log1p(model.predict(X)), atol=1e-3)


@pytest.mark.skipif(not MODEL_FILE.exists(), reason="run `python -m ml.train_advanced` first")
def test_explain_one_is_ready_for_the_api(data):
    train, test = data
    model = joblib.load(MODEL_FILE)
    e = StackExplainer(model, train.sample(300, random_state=0)).explain_one(test.head(1), top=5)
    assert len(e["effects"]) == 6 and e["effects"][-1]["feature"] == "Other features"
    assert e["predicted_price"] == pytest.approx(model.predict(test[INPUT_COLUMNS].head(1))[0], rel=1e-3)


def test_conformal_ranges_reach_target_coverage(data):
    train, test = data
    tr = train.sample(3000, random_state=1).reset_index(drop=True)
    te = test.sample(1000, random_state=1)
    point_oof = np.full(len(tr), tr["price"].median())         # a deliberately weak "model"
    m = PriceIntervalModel(miscoverage=0.2, params={"n_estimators": 100}, n_splits=3).fit(
        tr[INPUT_COLUMNS], tr["price"], point_oof=point_oof, groups=tr["id"])
    assert coverage(tr["price"], m.oof_["lower"], m.oof_["upper"]) == pytest.approx(80, abs=1.5)
    lo, hi = m.predict_interval(te[INPUT_COLUMNS], point=np.full(len(te), tr["price"].median()))
    assert (lo < hi).all()
    assert 70 < coverage(te["price"], lo, hi) < 90
