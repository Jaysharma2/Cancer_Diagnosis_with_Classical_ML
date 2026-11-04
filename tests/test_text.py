import re

import pandas as pd
import pytest

from cancer_variants.text import clean_text, clean_text_column


def test_clean_text_matches_original_rules():
    stop = {"the", "of"}
    assert clean_text("The Cell-cycle OF  kinases! V600E", stop) == "cell cycle kinases v600e"
    assert clean_text(float("nan"), stop) == ""


def test_clean_text_column_returns_new_frame_and_does_not_mutate_input():
    df = pd.DataFrame({"TEXT": ["The Cell-cycle!", "Another   TEXT"]})
    out = clean_text_column(df, stop_words={"the"})
    assert out["TEXT"].tolist() == ["cell cycle", "another text"]
    assert df["TEXT"].tolist() == ["The Cell-cycle!", "Another   TEXT"]


@pytest.mark.skipif(int(pd.__version__.split(".")[0]) < 3, reason="Copy-on-Write is the default from pandas 3")
def test_original_chained_assignment_is_a_silent_no_op_under_copy_on_write():
    """Regression evidence for notebook cell 34: ``data_text[column][index] = string``."""
    data_text = pd.DataFrame({"TEXT": ["The Cell-cycle!"]})
    with pytest.warns(Warning):  # pandas emits ChainedAssignmentError
        data_text["TEXT"][0] = re.sub(r"[^a-zA-Z0-9\n]", " ", data_text["TEXT"][0]).lower()
    assert data_text["TEXT"][0] == "The Cell-cycle!"  # unchanged -> the original cleaning did nothing
