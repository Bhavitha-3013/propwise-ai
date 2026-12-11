"""Build the train and test files (Stage 2).

Run from the project root:

    python -m ml.make_dataset

Steps: load raw CSV -> clean (row-by-row fixes) -> grouped 80/20 split ->
save data/processed/train.csv, test.csv and split_report.json.

The saved files hold *cleaned raw columns*, not engineered features. Features
are created inside the model pipeline, so the API can send raw house details
and get exactly the same processing.
"""
from __future__ import annotations

import json

import numpy as np

from ml import config
from ml.cleaning import clean_raw, local_outlier_mask
from ml.data_loader import load_raw_data
from ml.split import check_no_overlap, train_test_split_grouped

TRAIN_FILE = config.PROCESSED_DATA_DIR / "train.csv"
TEST_FILE = config.PROCESSED_DATA_DIR / "test.csv"
REPORT_FILE = config.PROCESSED_DATA_DIR / "split_report.json"


def _price_stats(d):
    return {
        "rows": int(len(d)),
        "houses": int(d[config.ID_COL].nunique()),
        "price_median": float(d.price.median()),
        "price_mean": round(float(d.price.mean()), 2),
        "log_price_std": round(float(np.log1p(d.price).std()), 4),
    }


def main():
    raw = load_raw_data()
    df = clean_raw(raw, verbose=True)
    train, test = train_test_split_grouped(df)

    overlap = check_no_overlap(train, test)
    assert overlap == 0, "a house appears in both train and test"

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)

    report = {
        "random_state": config.RANDOM_STATE,
        "split": "GroupShuffleSplit by house id, 80/20",
        "train": _price_stats(train),
        "test": _price_stats(test),
        "ids_in_both": overlap,
        "train_local_outliers": int(local_outlier_mask(train).sum()),
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved {TRAIN_FILE.name} and {TEST_FILE.name} to {config.PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
