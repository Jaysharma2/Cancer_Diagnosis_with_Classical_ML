"""Naive-Bayes feature importance (fixes notebook cells 120/122).

The original ranked features with ``np.argsort(-1 * abs(clf.coef_))``. For ``MultinomialNB``
``coef_`` was ``feature_log_prob_`` (all values <= 0), so ``-abs(coef_) == coef_`` and the
ascending argsort lists the *least* probable features first. Raw log-probabilities would also
favour words that are frequent in every class. Here a feature's importance for class ``k`` is
its average log-probability difference against the other classes::

    score_kj = log P(w_j | k) - mean_{c != k} log P(w_j | c)

which is the average per-occurrence contribution of word ``j`` to the log-posterior ratio of
class ``k`` versus each other class.
"""

from __future__ import annotations

import numpy as np


def nb_log_prob_differences(feature_log_prob: np.ndarray) -> np.ndarray:
    """(K, F) array of ``log P(w|k) - mean_{c!=k} log P(w|c)``."""
    flp = np.asarray(feature_log_prob, dtype=float)
    n_classes = flp.shape[0]
    if n_classes < 2:
        raise ValueError("need at least two classes")
    others_mean = (flp.sum(axis=0, keepdims=True) - flp) / (n_classes - 1)
    return flp - others_mean


def top_nb_features(nb, class_label, feature_names=None, n: int = 20) -> list[tuple[str, float]]:
    """Top-``n`` (feature, score) pairs for ``class_label`` from a fitted ``MultinomialNB``."""
    classes = list(nb.classes_)
    k = classes.index(class_label)
    scores = nb_log_prob_differences(nb.feature_log_prob_)[k]
    if feature_names is None:
        feature_names = [f"f{j}" for j in range(scores.shape[0])]
    order = np.argsort(-scores, kind="stable")[:n]
    return [(str(feature_names[j]), float(scores[j])) for j in order]
