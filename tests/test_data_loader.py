"""Quick checks that the dataset loads the way the rest of the project expects.

Run from the project root:  pytest
"""
import pandas as pd
import pytest

from ml import config
from ml.data_loader import EXPECTED_COLUMNS, load_raw_data, summarize, _sha256


@pytest.fixture(scope="module")
def df():
    return load_raw_data()


def test_file_matches_reference_copy():
    assert _sha256(config.RAW_DATA_FILE) == config.DATA_SHA256


def test_shape_and_columns(df):
    assert df.shape == (21613, 21)
    assert list(df.columns) == EXPECTED_COLUMNS


def test_types(df):
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["zipcode"].str.match(r"^98\d{3}$").all()  # labels, all King County
    assert pd.api.types.is_numeric_dtype(df["price"])


def test_known_statistics(df):
    s = summarize(df)
    assert s["missing_values"] == 0
    assert s["zipcodes"] == 70
    assert s["price_median"] == 450_000
    assert abs(s["price_mean"] - 540_088.14) < 1


def test_target_is_positive(df):
    assert (df[config.TARGET] > 0).all()
