"""Row-by-row data cleaning (Stage 2).

Important idea: **only fixes that look at one row at a time go here.**
Things like "replace missing bedrooms with the median" need statistics from the
data, and those statistics must be learned from the *training* set only, or
the test set leaks into training. So imputation lives in the scikit-learn
pipeline (ml/preprocessing.py), which is fitted on training data only.

Every fix found during EDA (notebooks/01_eda.ipynb, section 2) is listed here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# House 2402100895 is listed with 33 bedrooms but has 1,620 sq ft and 1.75
# baths. Every other house that size has 2-4 bedrooms, so this is a typo for 3.
KNOWN_TYPOS = {("2402100895", "bedrooms"): (33, 3)}


def clean_raw(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Return a cleaned copy of the raw dataset. The input is never modified."""
    df = df.copy()
    log = []

    # 1. Fix known typos (only if the value is still the wrong one)
    for (house_id, col), (wrong, right) in KNOWN_TYPOS.items():
        mask = (df["id"] == house_id) & (df[col] == wrong)
        if mask.any():
            df.loc[mask, col] = right
            log.append(f"fixed {col} {wrong}->{right} for id {house_id}")

    # 2. 0 bedrooms / 0 bathrooms are missing values in disguise. Every house
    #    here has living space, so mark them NaN and let the pipeline impute.
    for col in ["bedrooms", "bathrooms"]:
        mask = df[col] == 0
        df[col] = df[col].astype(float)
        df.loc[mask, col] = np.nan
        log.append(f"{col} == 0 -> NaN: {int(mask.sum())} rows")

    # 3. Exact duplicate rows (none in this file, but keep the guard)
    n = len(df)
    df = df.drop_duplicates()
    log.append(f"dropped exact duplicates: {n - len(df)} rows")

    if verbose:
        print("\n".join(log))
    return df.reset_index(drop=True)


def local_outlier_mask(df: pd.DataFrame, threshold: float = 4.0) -> pd.Series:
    """True for homes whose price per sq ft is far from their zip code's norm.

    Uses a *robust* z-score: (value - median) / (1.4826 * MAD), on the log of
    price per sq ft, within each zip code. Median and MAD are not pulled by
    the outliers themselves, unlike the mean and standard deviation.

    Only ever call this on the TRAINING set. The test set must stay untouched,
    because in real life we can't throw away houses we're asked to price.
    """
    lppsf = np.log(df["price"] / df["sqft_living"])
    grp = lppsf.groupby(df["zipcode"])
    med = grp.transform("median")
    mad = grp.transform(lambda s: (s - s.median()).abs().median())
    z = (lppsf - med) / (1.4826 * mad)
    return z.abs() > threshold
