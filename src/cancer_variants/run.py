"""End-to-end experiment / CLI.

    python -m cancer_variants.run --data-dir data/ --out-dir results/v2
    python -m cancer_variants.run --synthetic 300 --quick --out-dir /tmp/cv2-smoke   # no Kaggle data needed

Protocol
--------
1. Load ``training_variants`` + ``training_text``; clean text; group rows by article text.
2. Hold out a stratified, text-grouped test split (default 20 %). It is used exactly once, for
   the model selected on cross-validation (plus the class-prior baseline, which has no
   parameters to select).
3. On the remaining development split, every model's hyper-parameters are chosen by
   ``GridSearchCV`` (neg. log-loss) over stratified, text-grouped K folds; all features are
   learned inside the folds. Out-of-fold predictions of the chosen setting give the CV metrics
   (selection-biased unless ``--nested``).
4. The model with the lowest CV log-loss is refit on the development split and evaluated on test.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from . import __version__
from .data import (
    CLASSES,
    duplicate_text_summary,
    load_training_data,
    make_synthetic,
    text_group_ids,
    write_kaggle_format,
)
from .evaluation import (
    class_proportions,
    evaluate_probabilities,
    neg_log_loss_scorer,
    prior_log_loss,
    prior_proba,
)
from .features import TextOptions, onehot_features
from .interpret import top_nb_features
from .models import ALL_MODELS, ENSEMBLE_BASES, MODEL_SPECS, ModelContext, build_stacking, build_voting
from .splits import grouped_train_test_split
from .text import STOP_WORD_LISTS, clean_text_column

FEATURE_COLUMNS = ["Gene", "Variation", "TEXT"]


@dataclass
class ExperimentConfig:
    data_dir: str | None = None
    synthetic_rows: int | None = None
    out_dir: str = "results/v2"
    models: tuple[str, ...] = ALL_MODELS
    text_mode: str = "count"
    ngram_max: int = 1
    min_df: int = 3
    top_k_text: int | None = None
    stop_words: str = "sklearn"
    n_splits: int = 5
    calibration: str = "sigmoid"
    calibration_splits: int = 3
    test_size: float = 0.2
    group_by_text: bool = True
    nested: bool = False
    quick: bool = False
    seed: int = 42
    n_jobs: int | None = None
    cache_dir: str | None = None
    plots: bool = False
    n_bins: int = 10

    def __post_init__(self):
        if (self.data_dir is None) == (self.synthetic_rows is None):
            raise ValueError("give exactly one of data_dir or synthetic_rows")
        unknown = set(self.models) - set(ALL_MODELS)
        if unknown:
            raise ValueError(f"unknown models {sorted(unknown)}; choose from {list(ALL_MODELS)}")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _ordered_models(models) -> list[str]:
    """Run single models first (ensembles reuse their tuned hyper-parameters)."""
    return [m for m in ALL_MODELS if m in models]


def load_data(config: ExperimentConfig, out_dir: Path) -> tuple[pd.DataFrame, str]:
    if config.synthetic_rows is not None:
        raw = make_synthetic(config.synthetic_rows, seed=config.seed)
        # Write and re-read through the real loader so the '||' parser is exercised too.
        data_dir = write_kaggle_format(raw, out_dir / "synthetic_data", missing_text_ids=[0, 1])
        return load_training_data(data_dir), "synthetic"
    return load_training_data(config.data_dir), "kaggle"


def run_experiment(config: ExperimentConfig) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, source = load_data(config, out_dir)
    df = clean_text_column(df, "TEXT", STOP_WORD_LISTS[config.stop_words])
    y = df["Class"].to_numpy()
    classes = np.unique(y)
    if not np.array_equal(classes, CLASSES):
        print(f"warning: classes present are {classes.tolist()}, expected 1..9", file=sys.stderr)

    dev_idx, test_idx = grouped_train_test_split(
        df, y, test_size=config.test_size, group_by_text=config.group_by_text, seed=config.seed
    )
    groups = text_group_ids(df["TEXT"])
    shared_groups = set(groups[dev_idx]) & set(groups[test_idx])
    X_dev, y_dev = df.iloc[dev_idx][FEATURE_COLUMNS].reset_index(drop=True), y[dev_idx]
    X_test, y_test = df.iloc[test_idx][FEATURE_COLUMNS].reset_index(drop=True), y[test_idx]

    memory = None
    if config.cache_dir:
        from joblib import Memory

        memory = Memory(location=config.cache_dir, verbose=0)
    ctx = ModelContext(
        text=TextOptions(config.text_mode, config.ngram_max, config.min_df, config.top_k_text),
        group_by_text=config.group_by_text,
        calibration=config.calibration,
        calibration_splits=config.calibration_splits,
        inner_cv=config.n_splits,
        random_state=config.seed,
        memory=memory,
        n_jobs=config.n_jobs,
    )
    cv = ctx.splitter(config.n_splits, 0)

    # ---- baselines -------------------------------------------------------------------------
    dev_props = class_proportions(y_dev, classes)
    prior_oof = np.zeros((len(y_dev), len(classes)))
    for tr, te in cv.split(X_dev, y_dev):
        prior_oof[te] = prior_proba(y_dev[tr], classes, len(te))
    baselines = {
        "uniform_log_loss_ln_k": float(np.log(len(classes))),
        "prior_entropy_dev": prior_log_loss(dev_props),
        "prior_cv": evaluate_probabilities(y_dev, prior_oof, classes, config.n_bins),
        "prior_test": evaluate_probabilities(y_test, prior_proba(y_dev, classes, len(y_test)), classes, config.n_bins),
    }

    # ---- models ----------------------------------------------------------------------------
    results: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    base_params: dict[str, dict] = {}
    for name in _ordered_models(config.models):
        start = time.perf_counter()
        print(f"[{name}] tuning/fitting ...", flush=True)
        if name in MODEL_SPECS:
            spec = MODEL_SPECS[name]
            search = GridSearchCV(
                spec.build(ctx),
                spec.param_grid(ctx, config.quick),
                scoring=neg_log_loss_scorer,
                cv=cv,
                refit=True,
                n_jobs=config.n_jobs,
                error_score="raise",
            )
            if config.nested:
                oof = cross_val_predict(
                    search,
                    X_dev,
                    y_dev,
                    cv=ctx.splitter(config.n_splits, 10),
                    method="predict_proba",
                    n_jobs=config.n_jobs,
                )
            search.fit(X_dev, y_dev)
            best = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
            if not config.nested:
                oof = cross_val_predict(
                    clone(search.best_estimator_), X_dev, y_dev, cv=cv, method="predict_proba", n_jobs=config.n_jobs
                )
            base_params[name] = best
            fitted[name] = search.best_estimator_
            grid_table = [
                {"params": {k.split("__")[-1]: v for k, v in p.items()}, "mean_log_loss": -m, "std_log_loss": s}
                for p, m, s in zip(
                    search.cv_results_["params"],
                    search.cv_results_["mean_test_score"],
                    search.cv_results_["std_test_score"],
                    strict=True,
                )
            ]
            info = {
                "description": spec.description,
                "features": spec.features,
                "original_notebook_cells": spec.original_cells,
                "best_params": best,
                "grid": grid_table,
            }
        else:
            missing = [b for b in ENSEMBLE_BASES if b not in base_params]
            builder = (
                (lambda: build_stacking(ctx, base_params, config.quick))
                if name == "stacking"
                else (lambda: build_voting(ctx, base_params))
            )
            oof = cross_val_predict(builder(), X_dev, y_dev, cv=cv, method="predict_proba", n_jobs=config.n_jobs)
            model = builder().fit(X_dev, y_dev)
            fitted[name] = model
            info = {
                "description": "Stacking (sklearn, out-of-fold base predictions, CV-tuned LogisticRegression meta)"
                if name == "stacking"
                else "Soft voting over calibrated LR, SVM and NB",
                "features": "onehot",
                "original_notebook_cells": "184-186" if name == "stacking" else "188",
                "base_params": {b: base_params.get(b, MODEL_SPECS[b].original_best) for b in ENSEMBLE_BASES},
                "base_params_from_original_notebook": missing,
            }
            if name == "stacking":
                info["meta_C"] = float(model.final_estimator_.best_params_["C"])
        info["cv"] = evaluate_probabilities(y_dev, oof, classes, config.n_bins)
        info["cv_is_nested"] = bool(config.nested and name in MODEL_SPECS)
        info["seconds"] = round(time.perf_counter() - start, 2)
        results[name] = info
        print(f"[{name}] CV log-loss {info['cv']['log_loss']:.4f} ({info['seconds']} s)", flush=True)

    # ---- selection on CV, then the single test evaluation ----------------------------------
    selected = min(results, key=lambda m: results[m]["cv"]["log_loss"]) if results else None
    test = None
    if selected is not None:
        model = fitted[selected]
        if not np.array_equal(model.classes_, classes):
            raise RuntimeError(f"class order mismatch: {model.classes_} vs {classes}")
        test_proba = model.predict_proba(X_test)
        test = {"model": selected, **evaluate_probabilities(y_test, test_proba, classes, config.n_bins)}

    nb_features = None
    if "nb" in results:
        nb_pipe = Pipeline([("features", onehot_features(ctx.text)), ("clf", MultinomialNB(**base_params["nb"]))])
        nb_pipe.fit(X_dev, y_dev)
        names = nb_pipe.named_steps["features"].get_feature_names_out()
        nb_features = {int(c): top_nb_features(nb_pipe.named_steps["clf"], c, names, 15) for c in classes}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "config": asdict(config),
        "data": {
            "source": source,
            "n_rows": int(len(df)),
            "n_missing_text_filled": int(df["text_missing"].sum()),
            "class_counts": {int(c): int((y == c).sum()) for c in classes},
            "duplicate_texts": duplicate_text_summary(df["TEXT"], y),
            "n_dev": int(len(dev_idx)),
            "n_test": int(len(test_idx)),
            "text_groups_shared_by_dev_and_test": len(shared_groups),
        },
        "baselines": baselines,
        "models": results,
        "selected_model_by_cv_log_loss": selected,
        "test": test,
        "nb_top_features_log_prob_difference": nb_features,
        "seconds_total": round(time.perf_counter() - t0, 2),
    }
    report = _jsonable(report)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))

    if config.plots and test is not None:
        _save_plots(report, classes, out_dir)
    print(summary_table(report))
    return report


def _save_plots(report: dict, classes, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .evaluation import normalise_confusion
    from .plots import plot_confusion_matrices, plot_reliability

    test = report["test"]
    ax = plot_reliability(test["reliability"], title=f"Test reliability - {test['model']}")
    ax.figure.savefig(out_dir / "test_reliability.png", dpi=120, bbox_inches="tight")
    plt.close(ax.figure)
    cms = normalise_confusion(test["confusion_matrix"])
    fig = plot_confusion_matrices(cms, classes, title_prefix=f"{test['model']} (test): ")
    fig.savefig(out_dir / "test_confusion_matrices.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def summary_table(report: dict) -> str:
    lines = [
        f"data: {report['data']['source']}  rows={report['data']['n_rows']}  dev={report['data']['n_dev']}  "
        f"test={report['data']['n_test']}  shared text groups dev/test="
        f"{report['data']['text_groups_shared_by_dev_and_test']}",
        f"{'model':<14}{'CV log-loss':>12}{'ROC-AUC':>9}{'PR-AUC':>8}{'bal.acc':>9}{'macroF1':>9}{'ECE':>7}",
    ]
    rows = [("prior", report["baselines"]["prior_cv"])] + [(m, r["cv"]) for m, r in report["models"].items()]
    for name, m in rows:
        auc = "n/a" if m["roc_auc_ovr_macro"] is None else f"{m['roc_auc_ovr_macro']:.3f}"
        pr = "n/a" if m["pr_auc_macro"] is None else f"{m['pr_auc_macro']:.3f}"
        lines.append(
            f"{name:<14}{m['log_loss']:>12.4f}{auc:>9}{pr:>8}{m['balanced_accuracy']:>9.3f}"
            f"{m['macro_f1']:>9.3f}{m['ece_top_label']:>7.3f}"
        )
    if report["test"]:
        t = report["test"]
        lines.append(
            f"selected={t['model']}  TEST log-loss {t['log_loss']:.4f}  (prior baseline "
            f"{report['baselines']['prior_test']['log_loss']:.4f})  ROC-AUC {t['roc_auc_ovr_macro']}  "
            f"bal.acc {t['balanced_accuracy']:.3f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m cancer_variants.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="folder with Kaggle training_variants and training_text (or .zip)")
    src.add_argument("--synthetic", type=int, metavar="N", help="use N synthetic rows instead (smoke test)")
    p.add_argument("--out-dir", default="results/v2")
    p.add_argument("--models", default=",".join(ALL_MODELS), help=f"comma list from {','.join(ALL_MODELS)}")
    p.add_argument("--text-features", choices=["count", "tfidf"], default="count")
    p.add_argument("--ngram-max", type=int, default=1, help="2 = unigrams + bigrams")
    p.add_argument("--min-df", type=int, default=3)
    p.add_argument("--top-k-text", type=int, default=None, help="keep the k words with the largest train sum")
    p.add_argument("--stop-words", choices=sorted(STOP_WORD_LISTS), default="sklearn")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--calibration", choices=["sigmoid", "isotonic", "none"], default="sigmoid")
    p.add_argument("--calibration-splits", type=int, default=3)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--no-group-by-text", action="store_true", help="plain stratified splits (not recommended)")
    p.add_argument("--nested", action="store_true", help="nested CV for the single models' CV metrics")
    p.add_argument("--quick", action="store_true", help="tiny grids (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=None)
    p.add_argument("--cache-dir", default=None, help="joblib cache for fitted feature transformers")
    p.add_argument("--plots", action="store_true", help="save reliability / confusion-matrix PNGs")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ExperimentConfig(
        data_dir=args.data_dir,
        synthetic_rows=args.synthetic,
        out_dir=args.out_dir,
        models=tuple(m.strip() for m in args.models.split(",") if m.strip()),
        text_mode=args.text_features,
        ngram_max=args.ngram_max,
        min_df=args.min_df,
        top_k_text=args.top_k_text,
        stop_words=args.stop_words,
        n_splits=args.n_splits,
        calibration=args.calibration,
        calibration_splits=args.calibration_splits,
        test_size=args.test_size,
        group_by_text=not args.no_group_by_text,
        nested=args.nested,
        quick=args.quick,
        seed=args.seed,
        n_jobs=args.n_jobs,
        cache_dir=args.cache_dir,
        plots=args.plots,
    )
    run_experiment(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
