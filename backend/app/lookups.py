"""Zip-code lookups built from the training split of the dataset.

Used to fill in the neighbourhood columns a user wouldn't know (lat/long,
neighbours' average sizes) from the zip code. Built once at import time from
data/raw (always present), using only the training split so nothing from the
test set is used.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from ml.cleaning import clean_raw
from ml.data_loader import load_raw_data
from ml.split import train_test_split_grouped


@lru_cache(maxsize=1)
def training_data() -> pd.DataFrame:
    train, _ = train_test_split_grouped(clean_raw(load_raw_data()))
    return train


@lru_cache(maxsize=1)
def zip_defaults() -> pd.DataFrame:
    return training_data().groupby("zipcode").agg(
        lat=("lat", "median"), long=("long", "median"),
        sqft_living15=("sqft_living15", "median"), sqft_lot15=("sqft_lot15", "median"),
        median_price=("price", "median"), sales=("price", "size"))


KNOWN_ZIPCODES = frozenset(zip_defaults().index)
