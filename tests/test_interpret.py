import numpy as np
from sklearn.naive_bayes import MultinomialNB

from cancer_variants.interpret import nb_log_prob_differences, top_nb_features


def _toy_nb():
    # feature 0 "the": frequent in every class; feature 1 "kinase": class-0 specific;
    # feature 2 "rare": never in class 0
    X = np.array([[20, 6, 0], [18, 5, 0], [20, 0, 1], [19, 0, 2]])
    y = np.array([0, 0, 1, 1])
    return MultinomialNB(alpha=0.1).fit(X, y), ["the", "kinase", "rare"]


def test_top_features_are_the_highest_log_prob_differences():
    nb, names = _toy_nb()
    ranked = top_nb_features(nb, 0, names, n=3)
    assert [name for name, _ in ranked] == ["kinase", "the", "rare"]
    diffs = nb_log_prob_differences(nb.feature_log_prob_)
    assert ranked[0][1] == diffs[0, 1] == max(diffs[0])
    assert top_nb_features(nb, 1, names, n=1)[0][0] == "rare"


def test_original_ranking_returned_least_probable_feature_first():
    """Regression evidence for notebook cells 120/122: argsort(-1*abs(coef_)) on log-probabilities."""
    nb, names = _toy_nb()
    original = np.argsort(-1 * abs(nb.feature_log_prob_))[0]  # MultinomialNB.coef_ == feature_log_prob_
    assert names[original[0]] == "rare"  # the least probable class-0 feature is ranked first
    assert original[0] == np.argmin(nb.feature_log_prob_[0])


def test_log_prob_difference_formula():
    flp = np.log(np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [0.1, 0.1, 0.8]]))
    d = nb_log_prob_differences(flp)
    np.testing.assert_allclose(d[0], flp[0] - (flp[1] + flp[2]) / 2)
