import numpy as np
import pandas as pd
import pytest

from cancer_variants.data import make_synthetic, text_group_ids
from cancer_variants.splits import TextGroupKFold, grouped_train_test_split


@pytest.fixture(scope="module")
def df():
    return make_synthetic(300, seed=3, duplicate_frac=0.3)


def test_no_text_group_spans_train_and_validation_folds(df):
    groups = text_group_ids(df["TEXT"])
    assert len(set(groups)) < len(df)  # the fixture really has duplicates
    folds = list(TextGroupKFold(5, random_state=0).split(df, df["Class"]))
    assert len(folds) == 5
    seen_test = np.concatenate([te for _, te in folds])
    assert sorted(seen_test) == list(range(len(df)))  # every row validated exactly once
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])


def test_grouped_train_test_split_has_no_shared_articles_and_keeps_strata(df):
    groups = text_group_ids(df["TEXT"])
    tr, te = grouped_train_test_split(df, df["Class"], test_size=0.2, seed=0)
    assert not set(groups[tr]) & set(groups[te])
    assert len(set(tr) | set(te)) == len(df) and not set(tr) & set(te)
    assert 0.15 < len(te) / len(df) < 0.25
    assert set(df["Class"].iloc[te]) == set(df["Class"])  # every class present in test


def test_plain_stratified_fallback_and_missing_column_error(df):
    folds = list(TextGroupKFold(5, group_by_text=False).split(df, df["Class"]))
    assert len(folds) == 5
    with pytest.raises(ValueError, match="TEXT"):
        next(TextGroupKFold(5).split(pd.DataFrame({"Gene": ["a"] * 10}), np.arange(10) % 2))


def test_grouped_train_test_split_prefers_a_fold_with_every_class():
    # Regression: StratifiedGroupKFold does not guarantee every class in every fold; on scikit-learn 1.7
    # the first fold missed a class (CI, Python 3.10). The split now picks a fold that has them all.
    for seed in range(5):
        df = make_synthetic(300, seed=seed, duplicate_frac=0.3)
        tr, te = grouped_train_test_split(df, df["Class"], test_size=0.2, seed=seed)
        assert set(df["Class"].iloc[te]) == set(df["Class"])
        tr2, te2 = grouped_train_test_split(df, df["Class"], test_size=0.2, seed=seed)
        assert np.array_equal(te, te2)  # deterministic
