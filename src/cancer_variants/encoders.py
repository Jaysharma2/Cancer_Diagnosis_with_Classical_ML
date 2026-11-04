"""Leakage-free encoders.

* :class:`OutOfFoldTargetEncoder` -- multi-class response coding of categorical columns
  (Gene, Variation) with out-of-fold estimates for training rows.
* :class:`OutOfFoldTextResponseEncoder` -- the notebook's text response coding (cell 93),
  also out-of-fold.
* :class:`ColumnL2Normalizer` -- column L2 scaling learned on the training matrix only
  (replaces ``normalize(..., axis=0)`` applied separately to train/CV/test in cell 98).
* :class:`TopKBySum` -- keep the k columns with the largest training-set sum (used for the
  "top 1000 words by tf-idf" option).

Out-of-fold contract (both response encoders): ``fit_transform(X, y)`` returns, for each
training row, an encoding estimated from the *other* folds only, so a row's own label never
enters its own features. ``fit(X, y)`` + ``transform(X_new)`` use statistics from all rows
passed to ``fit`` and are meant for *new* rows. A scikit-learn ``Pipeline`` calls
``fit_transform`` during ``fit`` and ``transform`` during ``predict``, which is exactly that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.utils.validation import check_array, check_is_fitted

from .data import text_group_ids


def _smoothed_ratio(class_counts: np.ndarray, alpha: float) -> np.ndarray:
    """(n_vk + 10*alpha) / (n_v + 10*alpha*K): the notebook's smoothing (cell 52) for K = 9."""
    n_classes = class_counts.shape[-1]
    totals = class_counts.sum(axis=-1, keepdims=True)
    return (class_counts + 10.0 * alpha) / (totals + 10.0 * alpha * n_classes)


class _OutOfFoldEncoderBase(TransformerMixin, BaseEstimator):
    """Shared out-of-fold machinery. Subclasses implement _prepare/_fit_stats/_encode."""

    def _prepare(self, X):  # pragma: no cover - abstract
        raise NotImplementedError

    def _groups(self, X):  # pragma: no cover - abstract
        raise NotImplementedError

    def _fit_stats(self, prepared, class_index: np.ndarray):  # pragma: no cover - abstract
        raise NotImplementedError

    def _encode(self, stats, prepared) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    @staticmethod
    def _take(prepared, idx):
        return [p[idx] for p in prepared] if isinstance(prepared, list) else prepared[idx]

    def _class_index(self, y) -> np.ndarray:
        y = np.asarray(y)
        idx = np.searchsorted(self.classes_, y)
        if np.any(idx >= len(self.classes_)) or np.any(self.classes_[np.minimum(idx, len(self.classes_) - 1)] != y):
            raise ValueError("y contains labels not seen in fit")
        return idx

    def fit(self, X, y):
        self.classes_ = np.unique(np.asarray(y))
        prepared = self._prepare(X)
        self.stats_ = self._fit_stats(prepared, self._class_index(y))
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") and len(X.shape) == 2 else 1
        return self

    def transform(self, X):
        check_is_fitted(self, "stats_")
        return self._encode(self.stats_, self._prepare(X))

    def oof_folds(self, X, y) -> list[tuple[np.ndarray, np.ndarray]]:
        """The (fit_idx, encode_idx) folds used by ``fit_transform``."""
        y = np.asarray(y)
        groups = self._groups(X)
        if groups is not None:
            splitter = StratifiedGroupKFold(self.cv, shuffle=True, random_state=self.random_state)
            return list(splitter.split(np.zeros(len(y)), y, groups))
        splitter = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        return list(splitter.split(np.zeros(len(y)), y))

    def fit_transform(self, X, y=None, **fit_params):
        if y is None:
            raise ValueError(f"{type(self).__name__}.fit_transform needs y (it is a supervised encoder)")
        self.fit(X, y)
        prepared = self._prepare(X)
        class_index = self._class_index(y)
        out = None
        for fit_idx, enc_idx in self.oof_folds(X, y):
            stats = self._fit_stats(self._take(prepared, fit_idx), class_index[fit_idx])
            encoded = self._encode(stats, self._take(prepared, enc_idx))
            if out is None:
                out = np.empty((len(class_index), encoded.shape[1]))
            out[enc_idx] = encoded
        return out


class OutOfFoldTargetEncoder(_OutOfFoldEncoderBase):
    """Multi-class response (target) coding with out-of-fold estimates for training rows.

    For a value ``v`` of a column with ``n_v`` rows, ``n_vk`` of them in class ``k``::

        RC_k(v) = (n_vk + 10 * alpha) / (n_v + 10 * alpha * K)

    i.e. the Laplace-style smoothing of the original notebook (cell 52, ``K = 9``). Values not
    seen when the statistics were estimated get the uniform vector ``1 / K``.

    Parameters
    ----------
    columns : list of str, optional
        Columns of the input DataFrame to encode (default: all except ``group_column``).
    alpha : float
        Smoothing strength (``10 * alpha`` pseudo-counts per class).
    cv : int
        Number of out-of-fold splits used by ``fit_transform``.
    group_column : str, optional
        If given (e.g. ``"TEXT"``), rows with identical values in this column are kept in the
        same fold (``StratifiedGroupKFold``), so a duplicate article cannot carry a row's
        label into its own encoding.
    """

    def __init__(self, columns=None, alpha: float = 1.0, cv: int = 5, group_column=None, random_state=0):
        self.columns = columns
        self.alpha = alpha
        self.cv = cv
        self.group_column = group_column
        self.random_state = random_state

    def _encoded_columns(self, X) -> list[str]:
        if self.columns is not None:
            return list(self.columns)
        if isinstance(X, pd.DataFrame):
            return [c for c in X.columns if c != self.group_column]
        return [f"x{i}" for i in range(np.asarray(X).reshape(len(X), -1).shape[1])]

    def _prepare(self, X):
        cols = self._encoded_columns(X)
        if isinstance(X, pd.DataFrame):
            values = X[cols].astype(str).to_numpy()
        else:
            values = np.asarray(X).reshape(len(X), -1).astype(str)
        self.encoded_columns_ = cols
        return values

    def _groups(self, X):
        if self.group_column is None:
            return None
        return text_group_ids(X[self.group_column])

    def _fit_stats(self, values: np.ndarray, class_index: np.ndarray):
        n_classes = len(self.classes_)
        stats = []
        for j in range(values.shape[1]):
            codes, uniques = pd.factorize(values[:, j])
            counts = np.zeros((len(uniques), n_classes))
            np.add.at(counts, (codes, class_index), 1.0)
            stats.append((pd.Index(uniques), _smoothed_ratio(counts, self.alpha)))
        return stats

    def _encode(self, stats, values: np.ndarray) -> np.ndarray:
        n_classes = len(self.classes_)
        blocks = []
        for j, (uniques, table) in enumerate(stats):
            idx = uniques.get_indexer(values[:, j])
            block = np.full((len(values), n_classes), 1.0 / n_classes)
            seen = idx >= 0
            block[seen] = table[idx[seen]]
            blocks.append(block)
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "stats_")
        return np.array([f"{col}_rc_class{c}" for col in self.encoded_columns_ for c in self.classes_], dtype=object)


class OutOfFoldTextResponseEncoder(_OutOfFoldEncoderBase):
    """Text response coding of notebook cell 93, estimated out-of-fold for training rows.

    For a document ``d`` with whitespace tokens ``w_1..w_L``::

        RC_k(d) ∝ exp( (1/L) * sum_i log( (c_k(w_i) + 10*alpha) / (c(w_i) + 10*alpha*K) ) )

    where ``c_k(w)`` / ``c(w)`` are the token counts of ``w`` in class-``k`` / all documents of
    the estimation set; rows are normalised to sum to 1. With ``group_by_text=True`` identical
    texts stay in the same out-of-fold split.
    """

    def __init__(
        self, column: str = "TEXT", alpha: float = 1.0, cv: int = 5, group_by_text: bool = True, random_state=0
    ):
        self.column = column
        self.alpha = alpha
        self.cv = cv
        self.group_by_text = group_by_text
        self.random_state = random_state

    def _texts(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X = X[self.column]
        return np.asarray(X, dtype=object).reshape(-1)

    def _prepare(self, X):
        return self._texts(X)

    def _groups(self, X):
        return text_group_ids(self._texts(X)) if self.group_by_text else None

    def _fit_stats(self, texts: np.ndarray, class_index: np.ndarray):
        n_classes = len(self.classes_)
        vec = CountVectorizer(token_pattern=r"(?u)\S+", lowercase=False)
        try:
            counts = vec.fit_transform(texts)
        except ValueError:  # empty vocabulary
            return vec, None
        onehot = sp.csr_matrix(
            (np.ones(len(class_index)), (class_index, np.arange(len(class_index)))), shape=(n_classes, len(class_index))
        )
        class_counts = np.asarray((onehot @ counts).todense()).T  # V x K
        log_ratio = np.log(_smoothed_ratio(class_counts, self.alpha))  # V x K
        return vec, log_ratio

    def _encode(self, stats, texts: np.ndarray) -> np.ndarray:
        vec, log_ratio = stats
        n_classes = len(self.classes_)
        out = np.full((len(texts), n_classes), 1.0 / n_classes)
        if log_ratio is None or len(texts) == 0:
            return out
        counts = vec.transform(texts)
        lengths = np.array([len(str(t).split()) for t in texts], dtype=float)
        unseen = lengths - np.asarray(counts.sum(axis=1)).ravel()
        total = counts @ log_ratio + unseen[:, None] * np.log(1.0 / n_classes)
        has_tokens = lengths > 0
        mean_log = total[has_tokens] / lengths[has_tokens, None]
        enc = np.exp(mean_log - mean_log.max(axis=1, keepdims=True))  # same after row-normalisation
        out[has_tokens] = enc / enc.sum(axis=1, keepdims=True)
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "stats_")
        return np.array([f"{self.column}_rc_class{c}" for c in self.classes_], dtype=object)


class ColumnL2Normalizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Scale each column by its L2 norm *computed on the training matrix*.

    The original applied ``sklearn.preprocessing.normalize(X, axis=0)`` separately to the
    train, CV and test matrices, so the scale of a test feature depended on which other
    documents happened to be in the evaluation set.
    """

    def fit(self, X, y=None):
        X = check_array(X, accept_sparse="csr")
        if sp.issparse(X):
            norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
        else:
            norms = np.sqrt((X**2).sum(axis=0))
        norms[norms == 0] = 1.0
        self.scale_ = norms
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "scale_")
        X = check_array(X, accept_sparse="csr")
        if sp.issparse(X):
            return (X @ sp.diags(1.0 / self.scale_)).tocsr()
        return X / self.scale_


class TopKBySum(SelectorMixin, BaseEstimator):
    """Keep the ``k`` columns with the largest sum over the training rows (``k=None``: all).

    After a ``TfidfVectorizer`` this selects the "top k words by tf-idf value" (assignment 2 of
    the original notebook); ``TfidfVectorizer(max_features=k)`` would rank by raw term frequency.
    """

    def __init__(self, k: int | None = None):
        self.k = k

    def fit(self, X, y=None):
        X = check_array(X, accept_sparse="csr")
        self.column_sums_ = np.asarray(X.sum(axis=0)).ravel()
        self.n_features_in_ = X.shape[1]
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "column_sums_")
        mask = np.zeros(self.n_features_in_, dtype=bool)
        if self.k is None or self.k >= self.n_features_in_:
            mask[:] = True
        else:
            mask[np.argsort(-self.column_sums_, kind="stable")[: self.k]] = True
        return mask
