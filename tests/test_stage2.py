"""Tests for Stage 2: cleaning, features, target encoding, split, pipelines.

Run from the project root:  pytest
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from ml import config
from ml.cleaning import clean_raw, local_outlier_mask
from ml.data_loader import load_raw_data
from ml.features import NEW_FEATURES, FeatureEngineer, OutOfFoldTargetEncoder, haversine_km
from ml.preprocessing import INPUT_COLUMNS, build_model_pipeline, build_preprocessor
from ml.split import check_no_overlap, train_test_split_grouped


@pytest.fixture(scope="module")
def clean():
    return clean_raw(load_raw_data())


@pytest.fixture(scope="module")
def split(clean):
    return train_test_split_grouped(clean)


# ---------------------------------------------------------------- cleaning
def test_cleaning_fixes_typo_and_hidden_missing(clean):
    assert clean["bedrooms"].max() <= 11
    assert (clean["bedrooms"] == 0).sum() == 0
    assert clean["bedrooms"].isna().sum() == 13
    assert clean["bathrooms"].isna().sum() == 10
    assert len(clean) == 21613


def test_cleaning_does_not_modify_input():
    raw = load_raw_data()
    before = raw.copy()
    clean_raw(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_local_outlier_mask_is_small(clean):
    share = local_outlier_mask(clean).mean()
    assert 0 < share < 0.02


# ---------------------------------------------------------------- split
def test_grouped_split_has_no_shared_houses(split):
    train, test = split
    assert check_no_overlap(train, test) == 0
    assert len(train) + len(test) == 21613
    assert 0.18 < len(test) / 21613 < 0.22


def test_split_is_reproducible(clean):
    a, _ = train_test_split_grouped(clean)
    b, _ = train_test_split_grouped(clean)
    assert a["id"].tolist() == b["id"].tolist()


# ---------------------------------------------------------------- features
def test_haversine_known_distance():
    # Seattle downtown to Bellevue downtown is about 10 km
    d = haversine_km(47.6097, -122.3422, 47.6101, -122.2015)
    assert 10 < d < 11


def test_feature_engineer_adds_columns_without_target(clean):
    X = clean[INPUT_COLUMNS]          # no price column at all
    out = FeatureEngineer().fit_transform(X)
    for c in NEW_FEATURES:
        assert c in out.columns
    assert "date" not in out.columns
    assert (out["house_age"] >= 0).all()
    assert out.loc[clean["yr_renovated"] == 0, "was_renovated"].eq(0).all()
    assert list(FeatureEngineer().fit(X).get_feature_names_out()) == list(out.columns)


# ---------------------------------------------------------------- target encoding
def test_target_encoder_is_out_of_fold():
    # 2,000 random categories with pure-noise targets: an in-sample encoder
    # would look predictive; the out-of-fold one must not.
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"cat": rng.integers(0, 2000, 10_000).astype(str)})
    y = rng.normal(size=10_000)
    enc = OutOfFoldTargetEncoder(smoothing=1.0)
    oof = enc.fit_transform(X, y)[:, 0]
    naive = enc.transform(X)[:, 0]
    assert abs(np.corrcoef(oof, y)[0, 1]) < 0.05
    assert np.corrcoef(naive, y)[0, 1] > 0.3


def test_target_encoder_handles_unseen_category():
    X = pd.DataFrame({"zip": ["a", "a", "b", "b", "b"]})
    enc = OutOfFoldTargetEncoder(n_splits=2).fit(X, [1, 1, 5, 5, 5])
    out = enc.transform(pd.DataFrame({"zip": ["zzz"]}))
    assert out[0, 0] == pytest.approx(enc.global_mean_)


# ---------------------------------------------------------------- pipelines
@pytest.mark.parametrize("kind", ["linear", "tree"])
def test_preprocessor_output_is_numeric_and_complete(split, kind):
    train, test = split
    prep = build_preprocessor(kind)
    Xtr = prep.fit_transform(train[INPUT_COLUMNS], np.log1p(train["price"]))
    Xte = prep.transform(test[INPUT_COLUMNS])
    assert Xtr.shape[1] == Xte.shape[1] == len(prep.get_feature_names_out())
    assert not np.isnan(Xtr).any() and not np.isnan(Xte).any()


@pytest.mark.parametrize("kind,model", [("linear", Ridge(alpha=1.0)),
                                        ("tree", DecisionTreeRegressor(max_depth=8, random_state=0))])
def test_full_pipeline_predicts_dollars(split, kind, model):
    train, test = split
    pipe = build_model_pipeline(model, kind).fit(train[INPUT_COLUMNS], train["price"])
    pred = pipe.predict(test[INPUT_COLUMNS])
    assert (pred > 10_000).all()                          # dollars, not log units
    assert np.median(np.abs(pred / test["price"] - 1)) < 0.25
