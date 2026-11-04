"""The v2 notebook is committed without outputs and runs end to end (synthetic fallback)."""

import json
from pathlib import Path

import matplotlib

NOTEBOOK = Path(__file__).resolve().parents[1] / "cancer_variants_v2.ipynb"


def _code_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return nb, [c for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_has_no_outputs():
    _, cells = _code_cells()
    assert cells
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in cells)


def test_notebook_code_runs_on_synthetic_fallback(tmp_path, monkeypatch):
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)  # no ./data -> synthetic stand-in
    monkeypatch.delenv("CANCER_DATA_DIR", raising=False)
    _, cells = _code_cells()
    namespace: dict = {"__name__": "__notebook__"}
    for cell in cells:
        exec(compile("".join(cell["source"]), str(NOTEBOOK), "exec"), namespace)  # noqa: S102
    assert namespace["HAVE_KAGGLE_DATA"] is False
    assert namespace["report"]["data"]["source"] == "synthetic"
    assert namespace["report"]["test"] is not None
    assert not (tmp_path / "results").exists()  # synthetic runs write to a temp dir, not the repo
