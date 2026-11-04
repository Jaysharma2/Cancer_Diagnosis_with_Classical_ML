"""Feature builders. Every statistic is learned inside ``fit`` on the training rows only."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .encoders import ColumnL2Normalizer, OutOfFoldTargetEncoder, OutOfFoldTextResponseEncoder, TopKBySum


@dataclass(frozen=True)
class TextOptions:
    """Text representation for the sparse ("one-hot") feature set.

    ``mode="count"`` + ``ngram_max=1`` + ``top_k=None`` reproduces the original notebook's
    choice (``CountVectorizer(min_df=3)`` + column L2 scaling, now fitted on train only).
    ``mode="tfidf"``, ``ngram_max=2`` and ``top_k=1000`` implement the original notebook's
    unattempted "Assignments" 1-3.
    """

    mode: str = "count"  # "count" | "tfidf"
    ngram_max: int = 1
    min_df: int = 3
    top_k: int | None = None

    def __post_init__(self):
        if self.mode not in {"count", "tfidf"}:
            raise ValueError(f"text mode must be 'count' or 'tfidf', got {self.mode!r}")
        if self.ngram_max < 1:
            raise ValueError("ngram_max must be >= 1")


def text_pipeline(options: TextOptions) -> Pipeline:
    ngram_range = (1, options.ngram_max)
    if options.mode == "tfidf":
        steps = [("vec", TfidfVectorizer(min_df=options.min_df, ngram_range=ngram_range))]
    else:
        steps = [("vec", CountVectorizer(min_df=options.min_df, ngram_range=ngram_range))]
    if options.top_k is not None:
        steps.append(("top_k", TopKBySum(options.top_k)))
    if options.mode == "count":
        steps.append(("scale", ColumnL2Normalizer()))  # tf-idf rows are already L2-normalised
    return Pipeline(steps)


def onehot_features(options: TextOptions | None = None) -> ColumnTransformer:
    """Sparse features: one-hot Gene, one-hot Variation, bag-of-words text.

    Change vs. the original: Gene/Variation use ``OneHotEncoder(handle_unknown="ignore")``
    (one column per value) instead of ``CountVectorizer`` tokenisation (which split values
    such as ``W802*`` into word tokens and produced 1,960 columns for 1,924 variations).
    """
    options = options or TextOptions()
    return ColumnTransformer(
        [
            ("gene", OneHotEncoder(handle_unknown="ignore"), ["Gene"]),
            ("variation", OneHotEncoder(handle_unknown="ignore"), ["Variation"]),
            ("text", text_pipeline(options), "TEXT"),
        ],
        sparse_threshold=1.0,
    )


def response_features(alpha: float = 1.0, inner_cv: int = 5, group_by_text: bool = True, random_state=0):
    """Dense 27-d response-coded features (9 Gene + 9 Variation + 9 Text), out-of-fold on train."""
    return ColumnTransformer(
        [
            (
                "gene_variation",
                OutOfFoldTargetEncoder(
                    columns=["Gene", "Variation"],
                    alpha=alpha,
                    cv=inner_cv,
                    group_column="TEXT" if group_by_text else None,
                    random_state=random_state,
                ),
                ["Gene", "Variation", "TEXT"],
            ),
            (
                "text",
                OutOfFoldTextResponseEncoder(
                    alpha=alpha, cv=inner_cv, group_by_text=group_by_text, random_state=random_state
                ),
                ["TEXT"],
            ),
        ]
    )
