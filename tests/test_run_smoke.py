"""End-to-end smoke tests on synthetic data (the Kaggle data is not available in CI)."""

import json

import numpy as np
import pytest

from cancer_variants.data import make_synthetic, write_kaggle_format
from cancer_variants.run import main

ALL = {"nb", "knn_response", "lr_balanced", "lr", "svm_balanced", "rf_onehot", "rf_response", "stacking", "voting"}


@pytest.fixture(scope="module")
def smoke_report(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke")
    argv = ["--synthetic", "300", "--quick", "--n-splits", "3", "--calibration-splits", "2", "--plots"]
    assert main([*argv, "--out-dir", str(out)]) == 0
    return out, json.loads((out / "metrics.json").read_text())


def test_smoke_run_writes_metrics_json_with_all_models(smoke_report):
    out, report = smoke_report
    assert report["data"]["source"] == "synthetic"
    assert report["data"]["n_rows"] == 300
    assert report["data"]["n_missing_text_filled"] == 2
    assert report["data"]["text_groups_shared_by_dev_and_test"] == 0
    assert set(report["models"]) == ALL
    for name, info in report["models"].items():
        cv = info["cv"]
        assert np.isfinite(cv["log_loss"]), name
        assert 0 <= cv["ece_top_label"] <= 1 and cv["roc_auc_ovr_macro"] is not None
        assert len(cv["per_class"]) == 9
    assert (out / "test_reliability.png").exists() and (out / "test_confusion_matrices.png").exists()


def test_test_set_is_used_once_for_the_cv_selected_model(smoke_report):
    _, report = smoke_report
    selected = report["selected_model_by_cv_log_loss"]
    best_cv = min(info["cv"]["log_loss"] for info in report["models"].values())
    assert report["models"][selected]["cv"]["log_loss"] == best_cv
    assert report["test"]["model"] == selected
    assert all("test" not in info for info in report["models"].values())


def test_models_beat_the_class_prior_on_synthetic_signal(smoke_report):
    _, report = smoke_report
    prior = report["baselines"]["prior_cv"]["log_loss"]
    assert report["models"]["lr_balanced"]["cv"]["log_loss"] < prior
    assert report["test"]["log_loss"] < report["baselines"]["prior_test"]["log_loss"]


def test_nb_importance_recovers_planted_class_markers(smoke_report):
    _, report = smoke_report
    top = report["nb_top_features_log_prob_difference"]
    for cls in ("1", "4", "7"):
        names = [name for name, _ in top[cls][:10]]
        assert any(f"cls{cls}marker" in name for name in names), (cls, names)


def test_cli_with_kaggle_format_data_dir_and_assignment_options(tmp_path):
    data_dir = write_kaggle_format(make_synthetic(200, seed=7), tmp_path / "data")
    out = tmp_path / "out"
    argv = [
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(out),
        "--quick",
        "--n-splits",
        "3",
        "--models",
        "lr_balanced,nb",
        "--text-features",
        "tfidf",
        "--ngram-max",
        "2",
        "--top-k-text",
        "50",
        "--calibration",
        "none",
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    assert main(argv) == 0
    report = json.loads((out / "metrics.json").read_text())
    assert report["data"]["source"] == "kaggle"
    assert report["config"]["text_mode"] == "tfidf" and report["config"]["top_k_text"] == 50
    assert set(report["models"]) == {"lr_balanced", "nb"}
    assert any((tmp_path / "cache").iterdir())  # fitted feature transformers were cached
