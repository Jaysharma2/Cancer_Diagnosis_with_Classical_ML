import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.pipeline import Pipeline

from cancer_variants.models import MODEL_SPECS, ModelContext, build_stacking, build_voting
from cancer_variants.splits import TextGroupKFold


@pytest.mark.parametrize("name", sorted(MODEL_SPECS))
@pytest.mark.parametrize("calibration", ["sigmoid", "none"])
def test_param_grids_address_real_parameters(name, calibration):
    ctx = ModelContext(calibration=calibration)
    spec = MODEL_SPECS[name]
    est = spec.build(ctx)
    for key, values in spec.param_grid(ctx).items():
        est.set_params(**{key: values[0]})  # raises if the parameter path is wrong
    if calibration == "sigmoid":
        assert isinstance(est, CalibratedClassifierCV) and isinstance(est.cv, TextGroupKFold)
    else:
        assert isinstance(est, Pipeline)


def test_sgd_models_use_current_loss_names():
    ctx = ModelContext(calibration="none")
    assert MODEL_SPECS["lr"].build(ctx).named_steps["clf"].loss == "log_loss"
    assert MODEL_SPECS["svm_balanced"].build(ctx).named_steps["clf"].class_weight == "balanced"


def test_stacking_uses_out_of_fold_base_predictions_and_tuned_bases():
    ctx = ModelContext()
    tuned = {"nb": {"alpha": 0.5}, "svm_balanced": {"alpha": 0.01}, "lr_balanced": {"alpha": 1e-3}}
    stack = build_stacking(ctx, tuned)
    assert isinstance(stack, StackingClassifier)
    assert isinstance(stack.cv, TextGroupKFold)  # meta-features are cross-validated, not in-sample
    assert stack.stack_method == "predict_proba"
    members = dict(stack.estimators)
    assert members["nb"].estimator.named_steps["clf"].alpha == 0.5
    assert members["svm"].estimator.named_steps["clf"].alpha == 0.01


def test_voting_member_names_match_their_models():
    vote = build_voting(ModelContext(), {})
    names = {name: type(est.estimator.named_steps["clf"]).__name__ for name, est in vote.estimators}
    assert isinstance(vote, VotingClassifier) and vote.voting == "soft"
    assert names == {"lr": "SGDClassifier", "svm": "SGDClassifier", "nb": "MultinomialNB"}  # no NB called 'rf'


def test_invalid_calibration_rejected():
    with pytest.raises(ValueError):
        ModelContext(calibration="platt")
