"""Metrics: baselines, log-loss, ROC-AUC / PR-AUC (one-vs-rest), per-class P/R/F1,
balanced accuracy, Brier score, expected calibration error and safe confusion matrices."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


def neg_log_loss_scorer(estimator, X, y) -> float:
    """``scoring="neg_log_loss"`` that tolerates validation folds missing a class.

    The built-in scorer lets ``log_loss`` infer the label set from ``y_true``; on scikit-learn 1.7
    that fails ("y_true and y_prob contain different number of classes") when a rare class is
    absent from a validation fold. Passing the estimator's own ``classes_`` fixes the column order
    and the label set.
    """
    return -float(log_loss(y, estimator.predict_proba(X), labels=estimator.classes_))


def class_proportions(y, classes) -> np.ndarray:
    y = np.asarray(y)
    counts = np.array([(y == c).sum() for c in classes], dtype=float)
    return counts / counts.sum()


def prior_log_loss(proportions) -> float:
    """Expected log-loss of always predicting the class proportions = their entropy (nats).

    This is the honest "no information" baseline: with the original notebook's training
    shares (cell 46) it is 1.832, versus ln 9 = 2.197 for a uniform predictor and 2.50-2.54 for
    the notebook's random-probability model (cell 50).
    """
    p = np.asarray(proportions, dtype=float)
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def prior_proba(y_train, classes, n_rows: int) -> np.ndarray:
    return np.tile(class_proportions(y_train, classes), (n_rows, 1))


def reliability_table(y_true, proba, classes, n_bins: int = 10) -> list[dict]:
    """Top-label reliability bins: mean confidence vs. accuracy of the argmax prediction."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    confidence = proba.max(axis=1)
    correct = np.asarray(classes)[proba.argmax(axis=1)] == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin b holds confidence in (edges[b], edges[b+1]]; confidence 0 goes to the first bin
    bin_ids = np.clip(np.searchsorted(edges, confidence, side="left") - 1, 0, n_bins - 1)
    table = []
    for b in range(n_bins):
        mask = bin_ids == b
        table.append(
            {
                "bin_lower": float(edges[b]),
                "bin_upper": float(edges[b + 1]),
                "count": int(mask.sum()),
                "mean_confidence": float(confidence[mask].mean()) if mask.any() else None,
                "accuracy": float(correct[mask].mean()) if mask.any() else None,
            }
        )
    return table


def expected_calibration_error(y_true, proba, classes, n_bins: int = 10) -> float:
    """Top-label ECE = sum_b |B_b|/N * |accuracy(B_b) - mean confidence(B_b)|."""
    table = reliability_table(y_true, proba, classes, n_bins)
    n = sum(row["count"] for row in table)
    return float(sum(row["count"] / n * abs(row["accuracy"] - row["mean_confidence"]) for row in table if row["count"]))


def multiclass_brier(y_true, proba, classes) -> float:
    onehot = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(((np.asarray(proba) - onehot) ** 2).sum(axis=1).mean())


def confusion_matrices(y_true, y_pred, classes) -> dict[str, np.ndarray]:
    """Counts plus the two normalised views plotted by the original ``plot_confusion_matrix``.

    * ``recall``: each row divided by its row sum (true-class count) -> diagonal = recall.
    * ``precision``: each column divided by its column sum (predicted-class count) ->
      diagonal = precision.
    (The original's inline comments had these two descriptions swapped.) Rows/columns with a
    zero sum (class absent / never predicted) are left at 0 instead of NaN.
    """
    return normalise_confusion(confusion_matrix(y_true, y_pred, labels=classes))


def normalise_confusion(counts) -> dict[str, np.ndarray]:
    """Row- (recall) and column- (precision) normalised views of a count matrix; 0 where undefined."""
    C = np.asarray(counts, dtype=float)
    row_sums = C.sum(axis=1, keepdims=True)
    col_sums = C.sum(axis=0, keepdims=True)
    recall = np.divide(C, row_sums, out=np.zeros_like(C), where=row_sums > 0)
    precision = np.divide(C, col_sums, out=np.zeros_like(C), where=col_sums > 0)
    return {"counts": C.astype(int), "recall": recall, "precision": precision}


def _one_vs_rest_scores(y_true, proba, classes):
    y_true = np.asarray(y_true)
    roc, ap = {}, {}
    for j, c in enumerate(classes):
        positives = y_true == c
        if positives.any() and (~positives).any():
            roc[c] = float(roc_auc_score(positives, proba[:, j]))
            ap[c] = float(average_precision_score(positives, proba[:, j]))
        else:
            roc[c] = ap[c] = None  # undefined without both positives and negatives
    return roc, ap


def evaluate_probabilities(y_true, proba, classes, n_bins: int = 10) -> dict:
    """All metrics for one set of predicted probabilities (columns ordered as ``classes``)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    classes = np.asarray(classes)
    y_pred = classes[proba.argmax(axis=1)]
    roc, ap = _one_vs_rest_scores(y_true, proba, classes)
    defined = [c for c in classes if roc[c] is not None]
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    onehot = (y_true[:, None] == classes[None, :]).astype(int)
    present = onehot.sum(axis=0) > 0
    cms = confusion_matrices(y_true, y_pred, classes)
    return {
        "n": int(len(y_true)),
        "log_loss": float(log_loss(y_true, proba, labels=classes)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "misclassification_rate": float(1.0 - accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": float(np.mean([roc[c] for c in defined])) if defined else None,
        "pr_auc_macro": float(np.mean([ap[c] for c in defined])) if defined else None,
        "pr_auc_micro": float(average_precision_score(onehot[:, present], proba[:, present], average="micro")),
        "classes_without_auc": [int(c) for c in classes if roc[c] is None],
        "brier": multiclass_brier(y_true, proba, classes),
        "ece_top_label": expected_calibration_error(y_true, proba, classes, n_bins),
        "reliability": reliability_table(y_true, proba, classes, n_bins),
        "per_class": {
            int(c): {
                "precision": float(precision[j]),
                "recall": float(recall[j]),
                "f1": float(f1[j]),
                "support": int(support[j]),
                "roc_auc_ovr": roc[c],
                "pr_auc": ap[c],
            }
            for j, c in enumerate(classes)
        },
        "confusion_matrix": cms["counts"].tolist(),
    }
