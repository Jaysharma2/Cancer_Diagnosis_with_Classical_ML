import zipfile

import numpy as np
import pandas as pd
import pytest

from cancer_variants.data import (
    CLASSES,
    duplicate_text_summary,
    load_training_data,
    make_synthetic,
    parse_text_records,
    text_group_ids,
    write_kaggle_format,
)


def test_parse_text_records_handles_separator_inside_text_and_missing_values():
    lines = [
        "ID,Text",
        "0||Cyclin-dependent kinases || regulate things",
        "1||",
        "2||null",
        "3||first part",
        "continued on the next line",
    ]
    df = parse_text_records(lines)
    assert df["ID"].tolist() == [0, 1, 2, 3]
    assert df.loc[0, "TEXT"] == "Cyclin-dependent kinases || regulate things"
    assert df["TEXT"].isna().tolist() == [False, True, True, False]
    assert df.loc[3, "TEXT"] == "first part continued on the next line"


def test_parse_text_records_rejects_bad_id():
    with pytest.raises(ValueError, match="cannot parse ID"):
        parse_text_records(["ID,Text", "abc||text"])


def test_load_training_data_round_trip_fills_missing_text_and_joins_whitespace(tmp_path):
    raw = pd.DataFrame(
        {
            "ID": [0, 1, 2],
            "Gene": ["FAM58A", "CBL", "CBL"],
            "Variation": ["Truncating Mutations", "W802*", "Q249E"],
            "Class": [1, 2, 2],
            "TEXT": ["paper a", "shared paper", "shared paper"],
        }
    )
    write_kaggle_format(raw, tmp_path, missing_text_ids=[0])
    df = load_training_data(tmp_path)
    assert df["Variation"].tolist() == ["Truncating_Mutations", "W802*", "Q249E"]
    # missing text -> "Gene Variation" (notebook cell 38), flagged
    assert df.loc[0, "TEXT"] == "FAM58A Truncating Mutations"
    assert df["text_missing"].tolist() == [True, False, False]
    assert df["Class"].dtype.kind == "i"


def test_load_training_data_reads_kaggle_zip_files(tmp_path):
    raw = make_synthetic(30, seed=1)
    src = write_kaggle_format(raw, tmp_path / "plain")
    zdir = tmp_path / "zipped"
    zdir.mkdir()
    for stem in ("training_variants", "training_text"):
        with zipfile.ZipFile(zdir / f"{stem}.zip", "w") as zf:
            zf.write(src / stem, arcname=stem)
    pd.testing.assert_frame_equal(load_training_data(zdir), load_training_data(src))


def test_missing_files_give_download_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        load_training_data(tmp_path)


def test_text_group_ids_are_stable_and_identify_duplicates():
    ids = text_group_ids(["a b", "a b", "c"])
    assert ids[0] == ids[1] != ids[2]
    assert list(ids) == list(text_group_ids(["a b", "a b", "c"]))  # no per-process salt
    summary = duplicate_text_summary(["a b", "a b", "c"], [1, 2, 3])
    assert summary == {
        "n_rows": 3,
        "n_unique_texts": 2,
        "n_rows_sharing_text": 2,
        "largest_group_size": 2,
        "n_duplicate_groups_with_mixed_labels": 1,
    }


def test_make_synthetic_has_all_classes_and_duplicates():
    df = make_synthetic(300, seed=0)
    assert set(df["Class"]) == set(CLASSES)
    assert df["TEXT"].duplicated().sum() > 0
    assert list(df.columns) == ["ID", "Gene", "Variation", "Class", "TEXT"]
    assert np.array_equal(df["ID"].to_numpy(), np.arange(300))


def test_make_synthetic_guarantees_rows_per_class():
    # Regression: the stacking smoke run failed on scikit-learn 1.7 (CI, Python 3.10) because a rare
    # class reached the innermost calibration fold with a single example.
    df = make_synthetic(300, seed=0)
    counts = df["Class"].value_counts()
    assert len(counts) == 9 and counts.min() >= 20
    assert make_synthetic(200, seed=7)["Class"].value_counts().min() >= 20
    assert make_synthetic(30, seed=1)["Class"].value_counts().min() >= 3  # capped at n_rows // n_classes
