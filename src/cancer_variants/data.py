"""Data loading (Kaggle MSK files), duplicate-text groups and a synthetic stand-in dataset.

Expected Kaggle files (stage-1 training data of
https://www.kaggle.com/c/msk-redefining-cancer-treatment), in ``--data-dir``:

* ``training_variants`` -- CSV with header ``ID,Gene,Variation,Class``
* ``training_text``     -- header line ``ID,Text`` followed by one ``ID||text`` record per line

Each may also be given as ``<name>.csv`` or as the Kaggle ``<name>.zip`` (one file inside).
"""

from __future__ import annotations

import hashlib
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

N_CLASSES = 9
CLASSES = np.arange(1, N_CLASSES + 1)
VARIANTS_STEM = "training_variants"
TEXT_STEM = "training_text"
TEXT_SEPARATOR = "||"
# Values pandas' default ``na_values`` would have turned into NaN in the original notebook.
_MISSING_TEXT = {"", "null", "nan", "none", "na", "n/a"}


def resolve_data_file(data_dir: str | Path, stem: str) -> Path:
    """Return the path of ``stem`` in ``data_dir`` (plain, ``.csv`` or ``.zip``)."""
    data_dir = Path(data_dir)
    for name in (stem, f"{stem}.csv", f"{stem}.zip"):
        path = data_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find '{stem}' (or {stem}.csv / {stem}.zip) in {data_dir}. "
        "Download the MSK training files from Kaggle (see README, section 'Data')."
    )


def _read_bytes(path: Path) -> bytes:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = [m for m in zf.namelist() if not m.endswith("/") and not m.startswith("__MACOSX")]
            if len(members) != 1:
                raise ValueError(f"{path} must contain exactly one file, found {members}")
            return zf.read(members[0])
    return path.read_bytes()


def parse_text_records(lines: Iterable[str]) -> pd.DataFrame:
    """Parse ``ID||text`` records (first line is the ``ID,Text`` header).

    The record is split on the *first* ``||`` only, so a ``||`` inside the text is kept.
    A line without ``||`` is treated as a continuation of the previous record.
    Empty / ``null``-like texts become NaN (the original notebook found 5 such rows).
    """
    ids: list[int] = []
    texts: list[str] = []
    iterator = iter(lines)
    next(iterator, None)  # header "ID,Text"
    for lineno, line in enumerate(iterator, start=2):
        if TEXT_SEPARATOR in line:
            raw_id, text = line.split(TEXT_SEPARATOR, 1)
            try:
                ids.append(int(raw_id.strip()))
            except ValueError as exc:
                raise ValueError(f"line {lineno}: cannot parse ID from {raw_id[:30]!r}") from exc
            texts.append(text)
        elif texts:
            texts[-1] = f"{texts[-1]} {line}"
        elif line.strip():
            raise ValueError(f"line {lineno}: expected 'ID||text', got {line[:40]!r}")
    cleaned = [np.nan if t.strip().lower() in _MISSING_TEXT else t.strip() for t in texts]
    return pd.DataFrame({"ID": ids, "TEXT": pd.Series(cleaned, dtype="object")})


def read_variants(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = {"ID", "Gene", "Variation", "Class"}
    if not expected.issubset(df.columns):
        raise ValueError(f"{path}: expected columns {sorted(expected)}, got {list(df.columns)}")
    return df[["ID", "Gene", "Variation", "Class"]]


def read_text(path: str | Path) -> pd.DataFrame:
    raw = _read_bytes(Path(path)).decode("utf-8", errors="replace")
    return parse_text_records(raw.splitlines())


def merge_variants_and_text(variants: pd.DataFrame, text: pd.DataFrame) -> pd.DataFrame:
    """Left-join text onto variants by ID and fill missing text with ``Gene + ' ' + Variation``.

    Mirrors notebook cells 36-38, plus the whitespace -> '_' replacement of cell 42, without
    mutating the inputs.
    """
    if text["ID"].duplicated().any():
        raise ValueError("training_text contains duplicated IDs")
    df = variants.merge(text, on="ID", how="left", validate="one_to_one")
    df["text_missing"] = df["TEXT"].isna()
    df["TEXT"] = df["TEXT"].where(~df["text_missing"], df["Gene"].astype(str) + " " + df["Variation"].astype(str))
    df["Gene"] = df["Gene"].astype(str).str.replace(r"\s+", "_", regex=True)
    df["Variation"] = df["Variation"].astype(str).str.replace(r"\s+", "_", regex=True)
    df["Class"] = df["Class"].astype(int)
    return df.reset_index(drop=True)


def load_training_data(data_dir: str | Path) -> pd.DataFrame:
    """Load and merge ``training_variants`` + ``training_text`` from ``data_dir``."""
    variants = read_variants(resolve_data_file(data_dir, VARIANTS_STEM))
    text = read_text(resolve_data_file(data_dir, TEXT_STEM))
    return merge_variants_and_text(variants, text)


def text_group_ids(texts: Iterable[str]) -> np.ndarray:
    """Stable (process-independent) hash per text; identical texts share a group id."""
    return np.array(
        [hashlib.blake2b(str(t).encode("utf-8"), digest_size=8).hexdigest() for t in texts],
        dtype=object,
    )


def duplicate_text_summary(texts: Iterable[str], labels: Iterable[int] | None = None) -> dict:
    """How many rows share their (cleaned) article text with at least one other row."""
    groups = pd.Series(text_group_ids(texts))
    sizes = groups.map(groups.value_counts())
    summary = {
        "n_rows": int(len(groups)),
        "n_unique_texts": int(groups.nunique()),
        "n_rows_sharing_text": int((sizes > 1).sum()),
        "largest_group_size": int(sizes.max()) if len(sizes) else 0,
    }
    if labels is not None:
        lab = pd.Series(np.asarray(list(labels)))
        multi = groups[sizes > 1]
        mixed = lab[sizes > 1].groupby(multi.values).nunique()
        summary["n_duplicate_groups_with_mixed_labels"] = int((mixed > 1).sum())
    return summary


# --------------------------------------------------------------------------------------
# Synthetic stand-in (the Kaggle data is not redistributable and is not in this repo)
# --------------------------------------------------------------------------------------
# Training-split class shares printed by the original notebook (cell 46), classes 1..9, in %.
ORIGINAL_TRAIN_CLASS_PERCENT = (17.090, 13.606, 2.684, 20.669, 7.298, 8.286, 28.672, 0.565, 1.130)

_AMINO = list("ACDEFGHIKLMNPQRSTVWY")
_CATEGORY_VARIATIONS = ["Truncating Mutations", "Deletion", "Amplification", "Fusions", "Overexpression"]


def make_synthetic(
    n_rows: int = 300,
    n_classes: int = N_CLASSES,
    seed: int = 0,
    duplicate_frac: float = 0.2,
    min_per_class: int = 20,
):
    """Random Gene/Variation/Text rows in the Kaggle schema, for tests and smoke runs only.

    * Classes are imbalanced (original shares blended 50/50 with uniform) -- this is *not* the
      real distribution. Every class gets at least ``min(min_per_class, n_rows // n_classes)``
      rows: the stacking model is scored with three nested levels of cross-validation (outer CV,
      stacking CV, calibration CV), and with fewer rows a rare class can end up with a single
      example in the innermost fold,
      which scikit-learn rejects ("Requesting k-fold cross-validation but provided less than k
      examples for at least one class"). Whether that happens depended on the scikit-learn
      version's grouped splitting, so it is now prevented by construction.
    * Each class has a few marker words (``cls<k>marker<j>``) mixed into random text, and a
      preference over 30 fake genes, so models can beat the prior.
    * ``duplicate_frac`` of rows reuse the text of another row of the same class, mimicking the
      shared articles of the real data.
    """
    rng = np.random.default_rng(seed)
    base = np.asarray(ORIGINAL_TRAIN_CLASS_PERCENT[:n_classes], dtype=float)
    base = base / base.sum()
    probs = 0.5 * base + 0.5 / n_classes
    per_class = min(min_per_class, n_rows // n_classes)  # tiny frames (unit tests) get what fits
    guaranteed = np.repeat(np.arange(1, n_classes + 1), per_class)
    extra = rng.choice(np.arange(1, n_classes + 1), size=n_rows - guaranteed.size, p=probs / probs.sum())
    labels = np.concatenate([guaranteed, extra])
    rng.shuffle(labels)

    genes = [f"GENE{i}" for i in range(30)]
    gene_pref = rng.dirichlet(np.full(len(genes), 0.3), size=n_classes)
    vocab = [f"word{i}" for i in range(400)]
    markers = {k: [f"cls{k}marker{j}" for j in range(5)] for k in range(1, n_classes + 1)}

    rows = []
    for i, k in enumerate(labels):
        gene = genes[rng.choice(len(genes), p=gene_pref[k - 1])]
        if rng.random() < 0.15:
            variation = _CATEGORY_VARIATIONS[rng.integers(len(_CATEGORY_VARIATIONS))]
        else:
            variation = f"{rng.choice(_AMINO)}{rng.integers(1, 1500)}{rng.choice(_AMINO)}"
        words = list(rng.choice(vocab, size=rng.integers(40, 120)))
        words += list(rng.choice(markers[k], size=rng.integers(3, 10)))
        words += list(rng.choice(markers[rng.integers(1, n_classes + 1)], size=2))  # noise markers
        rng.shuffle(words)
        text = f"{gene} {variation}. " + " ".join(words)
        rows.append({"ID": i, "Gene": gene, "Variation": variation, "Class": int(k), "TEXT": text})
    df = pd.DataFrame(rows)

    # Shared articles: copy the text of an earlier row with the same class.
    n_dup = int(duplicate_frac * n_rows)
    for i in rng.choice(np.arange(1, n_rows), size=n_dup, replace=False):
        same = np.flatnonzero(df["Class"].to_numpy()[:i] == df.at[i, "Class"])
        if len(same):
            df.at[i, "TEXT"] = df.at[int(rng.choice(same)), "TEXT"]
    return df


def write_kaggle_format(df: pd.DataFrame, out_dir: str | Path, missing_text_ids: Iterable[int] = ()) -> Path:
    """Write ``df`` as ``training_variants`` + ``training_text`` (the Kaggle file formats)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df[["ID", "Gene", "Variation", "Class"]].to_csv(out_dir / VARIANTS_STEM, index=False)
    missing = set(missing_text_ids)
    with open(out_dir / TEXT_STEM, "w", encoding="utf-8") as fh:
        fh.write("ID,Text\n")
        for rid, text in zip(df["ID"], df["TEXT"], strict=True):
            fh.write(f"{rid}{TEXT_SEPARATOR}{'' if rid in missing else text}\n")
    return out_dir
