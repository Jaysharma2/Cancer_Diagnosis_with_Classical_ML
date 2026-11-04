"""Text cleaning (notebook cell 34, rewritten without chained assignment).

Change vs. the original: the stop-word list is scikit-learn's built-in ``ENGLISH_STOP_WORDS``
(318 words) instead of NLTK's English list, so no corpus download is needed. The two lists
differ, so vocabularies are not identical to the original notebook's.
"""

from __future__ import annotations

import re
from collections.abc import Collection

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_NON_ALNUM = re.compile(r"[^a-zA-Z0-9\n]")
_WHITESPACE = re.compile(r"\s+")

STOP_WORD_LISTS: dict[str, frozenset[str]] = {"sklearn": frozenset(ENGLISH_STOP_WORDS), "none": frozenset()}


def clean_text(text: object, stop_words: Collection[str] = ENGLISH_STOP_WORDS) -> str:
    """Non-alphanumerics -> space, collapse whitespace, lowercase, drop stop words."""
    if not isinstance(text, str):
        return ""
    text = _WHITESPACE.sub(" ", _NON_ALNUM.sub(" ", text)).lower()
    return " ".join(word for word in text.split() if word not in stop_words)


def clean_text_column(
    df: pd.DataFrame, column: str = "TEXT", stop_words: Collection[str] = ENGLISH_STOP_WORDS
) -> pd.DataFrame:
    """Return a copy of ``df`` with ``column`` cleaned (the input frame is not modified).

    The original wrote back with ``data_text[column][index] = string`` (chained assignment),
    which silently does nothing under pandas Copy-on-Write (default from pandas 3.0).
    """
    out = df.copy()
    out[column] = [clean_text(t, stop_words) for t in out[column]]
    return out
