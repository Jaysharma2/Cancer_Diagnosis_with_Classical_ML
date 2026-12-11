"""Model zoo mirroring the original notebook's models (cells 116-188), rebuilt leakage-free.

Every model is a ``Pipeline(features -> classifier)``; by default it is wrapped in
``CalibratedClassifierCV(method="sigmoid")`` like the original, but with text-grouped folds and
*without* the redundant ``clf.fit`` the notebook ran before every calibration (calibration
clones and refits the estimator itself). Because the features sit inside the pipeline, every
vocabulary, scaler and response-coding table is re-learned on the training part of each fold.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .evaluation import neg_log_loss_scorer
from .features import TextOptions, onehot_features, response_features
from .splits import TextGroupKFold


@dataclass
class ModelContext:
    text: TextOptions = field(default_factory=TextOptions)
    group_by_text: bool = True
    calibration: str = "sigmoid"  # "sigmoid" | "isotonic" | "none"
    calibration_splits: int = 3
    response_alpha: float = 1.0
    inner_cv: int = 5
    random_state: int = 42
    memory: object = None  # joblib.Memory / path: caches fitted feature transformers across a grid
    n_jobs: int | None = None

    def __post_init__(self):
        if self.calibration not in {"sigmoid", "isotonic", "none"}:
            raise ValueError(f"calibration must be sigmoid|isotonic|none, got {self.calibration!r}")

    def features(self, kind: str):
        if kind == "onehot":
            return onehot_features(self.text)
        if kind == "response":
            return response_features(self.response_alpha, self.inner_cv, self.group_by_text, self.random_state)
        raise ValueError(kind)

    def splitter(self, n_splits: int, offset: int = 0) -> TextGroupKFold:
        return TextGroupKFold(n_splits, group_by_text=self.group_by_text, random_state=self.random_state + offset)

    @property
    def param_prefix(self) -> str:
        return "clf__" if self.calibration == "none" else "estimator__clf__"

    def wrap(self, kind: str, classifier):
        pipe = Pipeline([("features", self.features(kind)), ("clf", classifier)], memory=self.memory)
        if self.calibration == "none":
            return pipe
        return CalibratedClassifierCV(pipe, method=self.calibration, cv=self.splitter(self.calibration_splits, 1))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    features: str
    make_classifier: Callable[[dict], object]
    grid: dict
    quick_grid: dict
    original_cells: str
    original_best: dict

    def build(self, ctx: ModelContext, params: dict | None = None):
        return ctx.wrap(self.features, self.make_classifier(params or {}))

    def param_grid(self, ctx: ModelContext, quick: bool = False) -> dict:
        grid = self.quick_grid if quick else self.grid
        return {ctx.param_prefix + k: v for k, v in grid.items()}


def _sgd(loss: str, balanced: bool, random_state: int = 42):
    def make(params: dict):
        return SGDClassifier(
            loss=loss,
            penalty="l2",
            class_weight="balanced" if balanced else None,
            random_state=random_state,
            **params,
        )

    return make


def _rf(params: dict):
    # max_features defaults to "sqrt" (the removed "auto" meant "sqrt" for classifiers).
    return RandomForestClassifier(criterion="gini", random_state=42, n_jobs=1, **params)


# name, description, features, classifier factory, full grid (as in the notebook), quick grid,
# notebook cells, hyper-parameters the notebook selected
MODEL_SPECS: dict[str, ModelSpec] = {
    s.name: s
    for s in [
        ModelSpec("nb", "Multinomial naive Bayes", "onehot", lambda p: MultinomialNB(**p),
                  {"alpha": [1e-5, 1e-4, 1e-3, 0.1, 1, 10, 100, 1000]}, {"alpha": [0.1, 1.0]},
                  "116-122", {"alpha": 0.1}),
        ModelSpec("knn_response", "k-NN on response-coded features", "response", lambda p: KNeighborsClassifier(**p),
                  {"n_neighbors": [5, 11, 15, 21, 31, 41, 51, 99]}, {"n_neighbors": [5, 15]},
                  "125-131", {"n_neighbors": 15}),
        ModelSpec("lr_balanced", "Logistic regression (SGD, log-loss, class_weight=balanced)", "onehot",
                  _sgd("log_loss", True), {"alpha": [10.0**x for x in range(-6, 3)]}, {"alpha": [1e-4, 1e-3]},
                  "135-143", {"alpha": 1e-3}),
        ModelSpec("lr", "Logistic regression (SGD, log-loss, no class weights)", "onehot",
                  _sgd("log_loss", False), {"alpha": [10.0**x for x in range(-6, 1)]}, {"alpha": [1e-4, 1e-3]},
                  "146-152", {"alpha": 1e-3}),
        ModelSpec("svm_balanced", "Linear SVM (SGD, hinge, class_weight=balanced)", "onehot",
                  _sgd("hinge", True), {"alpha": [10.0**x for x in range(-5, 3)]}, {"alpha": [1e-3, 1e-2]},
                  "155-162", {"alpha": 1e-2}),
        ModelSpec("rf_onehot", "Random forest on one-hot features", "onehot", _rf,
                  {"n_estimators": [100, 200, 500, 1000, 2000], "max_depth": [5, 10]},
                  {"n_estimators": [20], "max_depth": [5]}, "165-172", {"n_estimators": 1000, "max_depth": 10}),
        ModelSpec("rf_response", "Random forest on response-coded features", "response", _rf,
                  {"n_estimators": [10, 50, 100, 200, 500, 1000], "max_depth": [2, 3, 5, 10]},
                  {"n_estimators": [20], "max_depth": [3, 5]}, "174-181", {"n_estimators": 100, "max_depth": 5}),
    ]
}  # fmt: skip

ENSEMBLE_BASES = ("lr_balanced", "svm_balanced", "nb")
ENSEMBLES = ("stacking", "voting")
ALL_MODELS = (*MODEL_SPECS, *ENSEMBLES)


def _ensemble_members(ctx: ModelContext, base_params: dict[str, dict]):
    """(name, estimator) pairs; names match the model ('nb' is no longer called 'rf')."""
    names = {"lr_balanced": "lr", "svm_balanced": "svm", "nb": "nb"}
    return [
        (names[b], MODEL_SPECS[b].build(ctx, base_params.get(b, MODEL_SPECS[b].original_best))) for b in ENSEMBLE_BASES
    ]


def build_stacking(ctx: ModelContext, base_params: dict[str, dict], quick: bool = False) -> StackingClassifier:
    """Stacking with out-of-fold base predictions (sklearn) and a CV-tuned meta learner.

    The meta learner is ``GridSearchCV(LogisticRegression, C)`` on the out-of-fold base
    probabilities, so tuning ``C`` does not refit the base models.

    Replaces mlxtend's ``StackingClassifier`` (cell 184), which fit the meta-learner on
    in-sample base predictions and used untuned base settings (SVM alpha=1, NB alpha=0.001).
    """
    cs = [1e-2, 1.0] if quick else [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    meta = GridSearchCV(
        LogisticRegression(max_iter=2000),
        {"C": cs},
        scoring=neg_log_loss_scorer,
        cv=StratifiedKFold(3 if quick else 5, shuffle=True, random_state=ctx.random_state),
    )
    return StackingClassifier(
        estimators=_ensemble_members(ctx, base_params),
        final_estimator=meta,
        cv=ctx.splitter(ctx.inner_cv, 2),
        stack_method="predict_proba",
        n_jobs=ctx.n_jobs,
    )


def build_voting(ctx: ModelContext, base_params: dict[str, dict]) -> VotingClassifier:
    """Soft voting over the same three calibrated base models (cell 188, with correct names)."""
    return VotingClassifier(estimators=_ensemble_members(ctx, base_params), voting="soft", n_jobs=ctx.n_jobs)
