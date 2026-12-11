"""Group-aware stratified splitting so duplicate articles never straddle a split.

Many rows of the MSK data share the same article text (e.g. rows 1 and 2 in the original
notebook's cell 32 output). With a plain random split the same paper lands in train and
test, and text features can recognise the paper instead of generalising. Here every row is
grouped by a hash of its (cleaned) text and splits are made with ``StratifiedGroupKFold``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .data import text_group_ids


class TextGroupKFold:
    """Stratified K-fold that derives groups from a text column of ``X`` (a DataFrame).

    Because the groups are computed from ``X`` itself, this splitter can be passed as ``cv=``
    to any scikit-learn API (``GridSearchCV``, ``cross_val_predict``, ``CalibratedClassifierCV``,
    ``StackingClassifier``) that only forwards ``X`` and ``y``.
    With ``group_by_text=False`` it falls back to ``StratifiedKFold``.
    """

    def __init__(self, n_splits: int = 5, group_column: str = "TEXT", group_by_text: bool = True, random_state=0):
        self.n_splits = n_splits
        self.group_column = group_column
        self.group_by_text = group_by_text
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if not self.group_by_text:
            yield from StratifiedKFold(self.n_splits, shuffle=True, random_state=self.random_state).split(X, y)
            return
        if groups is None:
            if not isinstance(X, pd.DataFrame) or self.group_column not in X.columns:
                raise ValueError(f"TextGroupKFold needs a DataFrame with a '{self.group_column}' column (or groups=)")
            groups = text_group_ids(X[self.group_column])
        cv = StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        yield from cv.split(X, y, groups)

    def __repr__(self) -> str:
        return (
            f"TextGroupKFold(n_splits={self.n_splits}, group_column={self.group_column!r}, "
            f"group_by_text={self.group_by_text}, random_state={self.random_state})"
        )


def grouped_train_test_split(
    df: pd.DataFrame, y, test_size: float = 0.2, group_column: str = "TEXT", group_by_text: bool = True, seed=0
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified (and, by default, text-grouped) hold-out split. Returns (train_idx, test_idx).

    Implemented as one fold of a ``round(1 / test_size)``-fold stratified group split, so the
    test share is approximately ``test_size``. ``StratifiedGroupKFold`` does not guarantee that
    every class reaches every fold (and which fold misses one depends on the scikit-learn
    version), so the fold is chosen deterministically: among the folds whose test part contains
    every class, the one whose class proportions are closest (L1) to the overall proportions;
    if no fold contains every class, the closest fold overall.
    """
    y = np.asarray(y)
    n_splits = max(2, round(1 / test_size))
    splitter = TextGroupKFold(n_splits, group_column=group_column, group_by_text=group_by_text, random_state=seed)
    classes, counts = np.unique(y, return_counts=True)
    overall = counts / counts.sum()

    def score(test_idx):
        present = np.isin(classes, y[test_idx])
        props = np.array([(y[test_idx] == c).mean() for c in classes])
        return (not present.all(), float(np.abs(props - overall).sum()))

    train_idx, test_idx = min(splitter.split(df, y), key=lambda fold: score(fold[1]))
    return np.sort(train_idx), np.sort(test_idx)
