"""Train/test splitting and cross-validation folds (Stage 2).

**Why "grouped" splitting?** 176 houses were sold more than once in the data.
With a plain random split, one sale of a house could land in training and
another sale of the *same house* in the test set. The model would then be
graded partly on houses it has already seen, and the test score would look
better than real-world performance. Grouping by house ``id`` keeps every sale
of a house on the same side of the split.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from ml import config


def train_test_split_grouped(df: pd.DataFrame, test_size: float = 0.2,
                             random_state: int = config.RANDOM_STATE):
    """Split rows into train and test so that no house id appears in both."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, groups=df[config.ID_COL]))
    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    return train, test


def get_cv(n_splits: int = 5, random_state: int = config.RANDOM_STATE) -> GroupKFold:
    """5-fold cross-validation that also keeps each house in one fold.

    Use it with ``groups=train[config.ID_COL]`` in cross_val_score / cross_validate.
    """
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def check_no_overlap(train: pd.DataFrame, test: pd.DataFrame) -> int:
    """Number of house ids that appear on both sides (should be 0)."""
    return len(set(train[config.ID_COL]) & set(test[config.ID_COL]))
