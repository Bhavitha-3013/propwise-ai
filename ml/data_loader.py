"""Load and validate the King County house sales data.

What it does, in plain words:
1. If the CSV is missing, download it from the public mirror.
2. Check the file is the one we expect (checksum + column names).
3. Read it with the right data types (dates as dates, zip codes as text).

Run it from the project root to download and print a quick summary:

    python -m ml.data_loader
"""
from __future__ import annotations

import hashlib
import urllib.request

import pandas as pd

from ml import config

EXPECTED_COLUMNS = [
    "id", "date", "price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "waterfront", "view", "condition", "grade", "sqft_above",
    "sqft_basement", "yr_built", "yr_renovated", "zipcode", "lat", "long",
    "sqft_living15", "sqft_lot15",
]


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_data(force: bool = False) -> None:
    """Download the raw CSV into data/raw/ if it is not already there."""
    path = config.RAW_DATA_FILE
    if path.exists() and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset to {path} ...")
    urllib.request.urlretrieve(config.DATA_URL, path)
    digest = _sha256(path)
    if digest != config.DATA_SHA256:
        print("Warning: checksum differs from the reference copy; "
              "the mirror may have changed.")


def load_raw_data(path=None, verify: bool = True) -> pd.DataFrame:
    """Return the raw dataset as a DataFrame with clean types.

    - ``date`` becomes a real datetime (it is stored as '20141013T000000')
    - ``zipcode`` stays a string, because 98103 is a label, not a quantity
    - ``id`` stays a string too (some houses were sold twice, same id)
    """
    if path is None:
        download_data()
        path = config.RAW_DATA_FILE

    df = pd.read_csv(path, dtype={"id": str, "zipcode": str})

    if verify:
        missing = set(EXPECTED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%S")
    df["floors"] = df["floors"].astype(float)
    return df


def summarize(df: pd.DataFrame) -> dict:
    """A few headline numbers, handy for sanity checks and the README."""
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "date_range": (df["date"].min().date().isoformat(),
                       df["date"].max().date().isoformat()),
        "price_mean": round(float(df["price"].mean()), 2),
        "price_median": float(df["price"].median()),
        "missing_values": int(df.isna().sum().sum()),
        "repeat_sales": int(df["id"].duplicated().sum()),
        "zipcodes": int(df["zipcode"].nunique()),
    }


if __name__ == "__main__":
    data = load_raw_data()
    for k, v in summarize(data).items():
        print(f"{k:>15}: {v}")
