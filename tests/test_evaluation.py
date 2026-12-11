import math

import numpy as np
import pytest

from cancer_variants.data import ORIGINAL_TRAIN_CLASS_PERCENT
from cancer_variants.evaluation import (
    confusion_matrices,
    evaluate_probabilities,
    expected_calibration_error,
    prior_log_loss,
    prior_proba,
)


def test_prior_baseline_for_original_class_shares_is_1_832():
    # notebook cell 46: training-split class shares (%) for classes 1..9
    assert round(prior_log_loss(ORIGINAL_TRAIN_CLASS_PERCENT), 3) == 1.832
    counts = [363, 289, 57, 439, 155, 176, 609, 12, 24]  # same cell, absolute counts (2124 rows)
    assert round(prior_log_loss(counts), 3) == 1.832
    assert prior_log_loss([1] * 9) == pytest.approx(math.log(9))


def test_prior_log_loss_equals_log_loss_of_prior_predictions():
    y = np.repeat(np.arange(1, 10), [363, 289, 57, 439, 155, 176, 609, 12, 24])
    proba = prior_proba(y, np.arange(1, 10), len(y))
    m = evaluate_probabilities(y, proba, np.arange(1, 10))
    assert m["log_loss"] == pytest.approx(prior_log_loss(np.bincount(y)[1:]))


def test_ece_is_zero_for_perfectly_calibrated_predictions():
    classes = np.array([0, 1])
    proba = np.array([[0.7, 0.3]] * 10 + [[0.2, 0.8]] * 10)
    y = np.array([0] * 7 + [1] * 3 + [1] * 8 + [0] * 2)  # 70 % / 80 % correct at 0.7 / 0.8 confidence
    assert expected_calibration_error(y, proba, classes) == pytest.approx(0.0, abs=1e-12)


def test_ece_detects_overconfidence_and_is_small_for_sampled_calibrated_labels():
    classes = np.array([0, 1])
    proba = np.array([[1.0, 0.0]] * 10)
    y = np.array([0] * 5 + [1] * 5)
    assert expected_calibration_error(y, proba, classes) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), 50_000)
    y = np.array([rng.choice(3, p=row) for row in p])
    assert expected_calibration_error(y, p, np.arange(3), n_bins=10) < 0.01


def test_confusion_matrices_are_correctly_normalised_without_nan():
    y_true = [1, 2, 3, 3]
    y_pred = [1, 1, 1, 3]  # class 2 never predicted
    cms = confusion_matrices(y_true, y_pred, [1, 2, 3])
    assert not np.isnan(cms["precision"]).any() and not np.isnan(cms["recall"]).any()
    np.testing.assert_allclose(cms["recall"].sum(axis=1), 1.0)  # rows: true classes
    np.testing.assert_allclose(cms["precision"].sum(axis=0), [1.0, 0.0, 1.0])  # columns: predictions
    assert cms["precision"][0, 0] == pytest.approx(1 / 3)  # precision of class 1
    assert cms["recall"][2, 2] == pytest.approx(1 / 2)  # recall of class 3


def test_evaluate_probabilities_reports_all_requested_metrics():
    classes = np.arange(1, 4)
    y = np.array([1, 2, 3, 1, 2, 3])
    proba = np.eye(3)[y - 1] * 0.9 + 0.1 / 3
    m = evaluate_probabilities(y, proba, classes)
    for key in (
        "log_loss",
        "roc_auc_ovr_macro",
        "pr_auc_macro",
        "balanced_accuracy",
        "macro_f1",
        "brier",
        "ece_top_label",
        "reliability",
        "per_class",
        "confusion_matrix",
    ):
        assert key in m
    assert m["roc_auc_ovr_macro"] == 1.0 and m["pr_auc_macro"] == 1.0 and m["balanced_accuracy"] == 1.0
    assert set(m["per_class"][1]) == {"precision", "recall", "f1", "support", "roc_auc_ovr", "pr_auc"}


def test_auc_is_undefined_not_crashing_for_absent_classes():
    classes = np.arange(1, 4)
    y = np.array([1, 2, 1, 2])
    proba = np.full((4, 3), 1 / 3)
    m = evaluate_probabilities(y, proba, classes)
    assert m["classes_without_auc"] == [3]
    assert m["per_class"][3]["roc_auc_ovr"] is None


def test_neg_log_loss_scorer_tolerates_a_validation_fold_missing_a_class():
    # Regression: on scikit-learn 1.7 the built-in "neg_log_loss" scorer raised
    # "y_true and y_prob contain different number of classes" for such folds (CI, Python 3.10).
    from sklearn.linear_model import LogisticRegression

    from cancer_variants.evaluation import neg_log_loss_scorer

    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 4))
    y = np.repeat([1, 2, 3], 30)
    X[y == 2] += 3.0
    clf = LogisticRegression(max_iter=1000).fit(X, y)
    val = y != 3  # class 3 absent from the validation fold
    score = neg_log_loss_scorer(clf, X[val], y[val])
    assert np.isfinite(score) and score <= 0
