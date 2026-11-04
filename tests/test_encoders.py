import math
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import normalize

from cancer_variants.data import make_synthetic, text_group_ids
from cancer_variants.encoders import (
    ColumnL2Normalizer,
    OutOfFoldTargetEncoder,
    OutOfFoldTextResponseEncoder,
    TopKBySum,
)
from cancer_variants.features import TextOptions, onehot_features

K = 9


def _labels(n, seed=0):
    y = np.random.default_rng(seed).integers(1, K + 1, n)
    y[:K] = np.arange(1, K + 1)  # every class present
    return y


# ---------------------------------------------------------------- out-of-fold target encoder
def test_unique_categories_expose_in_sample_leakage_but_not_oof():
    """Every value occurs once: an in-sample encoding reveals each row's own label, OOF cannot."""
    n = 180
    X = pd.DataFrame({"Variation": [f"V{i}" for i in range(n)]})
    y = _labels(n)
    enc = OutOfFoldTargetEncoder(cv=5)

    in_sample = enc.fit(X, y).transform(X)  # what the original notebook did for training rows
    assert np.mean(enc.classes_[in_sample.argmax(1)] == y) == 1.0

    oof = enc.fit_transform(X, y)
    np.testing.assert_allclose(oof, 1.0 / K)  # unseen in the other folds -> uniform, no label info


def test_oof_target_encoding_of_a_row_does_not_change_when_its_own_label_changes():
    rng = np.random.default_rng(1)
    n = 240
    X = pd.DataFrame({"Gene": rng.integers(0, 25, n).astype(str), "Variation": rng.integers(0, 60, n).astype(str)})
    y = _labels(n, 1)
    enc = OutOfFoldTargetEncoder(cv=5, random_state=0)
    folds = enc.oof_folds(X, y)
    enc.oof_folds = lambda X_, y_: folds  # keep the folds fixed while labels are perturbed
    base = enc.fit_transform(X, y)
    for i in rng.choice(n, 25, replace=False):
        y2 = y.copy()
        y2[i] = y[i] % K + 1
        changed = enc.fit_transform(X, y2)
        np.testing.assert_array_equal(changed[i], base[i])  # own label never used
        fold_of_i = next(f for f, (_, te) in enumerate(folds) if i in te)
        other = np.concatenate([te for f, (_, te) in enumerate(folds) if f != fold_of_i])
        same_value = other[(X["Gene"].to_numpy()[other] == X["Gene"][i])]
        if len(same_value):  # ...but it is used for rows of the other folds with the same value
            assert not np.array_equal(changed[same_value], base[same_value])


def test_oof_rows_equal_statistics_from_the_other_folds():
    rng = np.random.default_rng(2)
    n = 150
    X = pd.DataFrame({"Gene": rng.integers(0, 10, n).astype(str)})
    y = _labels(n, 2)
    enc = OutOfFoldTargetEncoder(cv=3, alpha=0.5)
    oof = enc.fit_transform(X, y)
    for fit_idx, enc_idx in enc.oof_folds(X, y):
        ref = OutOfFoldTargetEncoder(alpha=0.5)
        ref.fit(X.iloc[fit_idx], y[fit_idx])
        ref.classes_ = enc.classes_  # all classes are present in each fit part here
        np.testing.assert_allclose(oof[enc_idx], ref.transform(X.iloc[enc_idx]))


def test_in_sample_transform_matches_original_cell_52_formula():
    rng = np.random.default_rng(3)
    train_df = pd.DataFrame({"Gene": rng.integers(0, 8, 90).astype(str), "Class": _labels(90, 3)})
    alpha = 1
    # original get_gv_fea_dict / get_gv_feature logic (notebook cell 52)
    value_count = train_df["Gene"].value_counts()
    gv_dict = {}
    for i, denominator in value_count.items():
        gv_dict[i] = [
            (train_df.loc[(train_df["Class"] == k) & (train_df["Gene"] == i)].shape[0] + alpha * 10)
            / (denominator + 90 * alpha)
            for k in range(1, 10)
        ]
    new = pd.DataFrame({"Gene": ["0", "3", "unseen"]})
    expected = [gv_dict["0"], gv_dict["3"], [1 / 9] * 9]
    enc = OutOfFoldTargetEncoder(alpha=alpha).fit(train_df[["Gene"]], train_df["Class"])
    np.testing.assert_allclose(enc.transform(new), expected)
    assert list(enc.get_feature_names_out())[:2] == ["Gene_rc_class1", "Gene_rc_class2"]


def test_duplicate_texts_stay_in_the_same_oof_fold():
    df = make_synthetic(200, seed=4, duplicate_frac=0.4)
    y = df["Class"].to_numpy()
    groups = text_group_ids(df["TEXT"])
    for enc in (
        OutOfFoldTargetEncoder(columns=["Gene"], group_column="TEXT"),
        OutOfFoldTextResponseEncoder(group_by_text=True),
    ):
        for fit_idx, enc_idx in enc.oof_folds(df[["Gene", "TEXT"]], y):
            assert not set(groups[fit_idx]) & set(groups[enc_idx])


# ---------------------------------------------------------------- text response encoder
def _original_text_responsecoding(train_texts, train_y, texts):
    """Notebook cells 92-97 (dict_list / total_dict / get_text_responsecoding + row normalisation)."""
    dict_list = []
    for k in range(1, 10):
        d = defaultdict(int)
        for t, c in zip(train_texts, train_y, strict=True):
            if c == k:
                for w in t.split():
                    d[w] += 1
        dict_list.append(d)
    total = defaultdict(int)
    for t in train_texts:
        for w in t.split():
            total[w] += 1
    out = np.zeros((len(texts), 9))
    for i in range(9):
        for r, t in enumerate(texts):
            s = sum(math.log((dict_list[i].get(w, 0) + 10) / (total.get(w, 0) + 90)) for w in t.split())
            out[r][i] = math.exp(s / len(t.split()))
    return (out.T / out.sum(axis=1)).T


def test_text_response_in_sample_matches_original_and_oof_hides_own_label():
    df = make_synthetic(120, seed=5, duplicate_frac=0.0)
    texts, y = df["TEXT"].str.lower().to_numpy(), df["Class"].to_numpy()
    new_texts = np.array(["cls3marker1 cls3marker2 word5", "totally unseen tokens"])
    enc = OutOfFoldTextResponseEncoder(group_by_text=False).fit(texts, y)
    np.testing.assert_allclose(enc.transform(new_texts), _original_text_responsecoding(texts, y, new_texts))
    np.testing.assert_allclose(enc.transform(new_texts)[1], 1 / 9)  # only unseen words -> uniform

    folds = enc.oof_folds(texts, y)
    enc.oof_folds = lambda X_, y_: folds
    base = enc.fit_transform(texts, y)
    for i in [0, 7, 42, 99]:
        y2 = y.copy()
        y2[i] = y[i] % K + 1
        np.testing.assert_array_equal(enc.fit_transform(texts, y2)[i], base[i])


# ---------------------------------------------------------------- train-only scaling / vocabulary
def test_column_l2_normalizer_uses_training_norms_only():
    rng = np.random.default_rng(6)
    X_train = rng.poisson(2.0, (30, 5)).astype(float)
    X_test = rng.poisson(2.0, (8, 5)).astype(float)
    scaler = ColumnL2Normalizer().fit(X_train)
    np.testing.assert_allclose(scaler.transform(X_test), X_test / np.linalg.norm(X_train, axis=0))
    # a test row is scaled the same alone or inside a batch (not true for normalize(axis=0), cell 98)
    np.testing.assert_allclose(scaler.transform(X_test[:1]), scaler.transform(X_test)[:1])
    assert not np.allclose(normalize(X_test[:1], axis=0), normalize(X_test, axis=0)[:1])


def test_onehot_features_learn_vocabulary_and_scaling_from_train_only():
    train = pd.DataFrame(
        {
            "Gene": ["A", "B", "A"],
            "Variation": ["v1", "v2", "v3"],
            "TEXT": ["kinase growth cell", "kinase cell", "growth kinase"],
        }
    )
    test = pd.DataFrame(
        {"Gene": ["C", "A"], "Variation": ["v9", "v1"], "TEXT": ["onlyintest kinase", "growth growth onlyintest"]}
    )
    feats = onehot_features(TextOptions(min_df=1)).fit(train, np.array([1, 2, 1]))
    names = list(feats.get_feature_names_out())
    assert not any("onlyintest" in n or n.endswith("_C") or n.endswith("_v9") for n in names)
    full = feats.transform(test).toarray()
    one_by_one = np.vstack([feats.transform(test.iloc[[i]]).toarray() for i in range(len(test))])
    np.testing.assert_allclose(full, one_by_one)


def test_top_k_by_sum_keeps_largest_training_columns():
    X = np.array([[0.1, 0.9, 0.0, 0.5], [0.2, 0.8, 0.1, 0.4]])
    sel = TopKBySum(k=2).fit(X)
    assert sel.get_support().tolist() == [False, True, False, True]
    assert TopKBySum(k=None).fit(X).get_support().all()


def test_supervised_encoders_require_y():
    with pytest.raises(ValueError, match="needs y"):
        OutOfFoldTargetEncoder().fit_transform(pd.DataFrame({"a": ["x", "y"]}))
