"""Tests of CrossFitExplainer."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, ShuffleSplit

from fdfi import CrossFitExplainer
from fdfi.explainers import EOTExplainer, OTExplainer
from fdfi.results import ExplanationResults


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(90, 3)), columns=["a", "b", "c"],
                     index=pd.Index(np.arange(90)[::-1] * 3, name="id"))
    y = pd.Series(X.a + 0.5 * X.b + rng.normal(scale=0.5, size=90), index=X.index)
    return X, y


def test_matches_one_explainer_per_fold(data):
    """Each fold refits the model and builds the explainer on its training rows."""
    X, y = data
    cv = KFold(3, shuffle=True, random_state=1)
    cfe = CrossFitExplainer(LinearRegression(), explainer_class=OTExplainer, cv=cv,
                            random_state=4, nsamples=5)
    results = cfe(X, y)
    seeds = np.random.SeedSequence(4).spawn(3)
    expected = np.empty(X.shape)
    for (train, test), seed in zip(cv.split(X), seeds):
        model = LinearRegression().fit(X.iloc[train], y.iloc[train])
        explainer = OTExplainer(model.predict, X.iloc[train], nsamples=5,
                                random_state=int(seed.generate_state(1)[0]),
                                model_input="dataframe")
        expected[test] = explainer(X.iloc[test], y=y.values[test]).get_ueifs_X("scpi")
    np.testing.assert_array_equal(results.get_ueifs_X("scpi"), expected)
    assert results.n_folds == 3 and results.n == 90
    assert results.feature_names == ("a", "b", "c")
    assert results.evaluation_index.equals(X.index)
    # Rows held out from K folds: standard errors use sqrt(n (K - 1) / K).
    np.testing.assert_allclose(
        results.get_se_X("scpi"), expected.std(axis=0, ddof=1) / np.sqrt(90 * 2 / 3))
    ci = results.conf_int(averaging="scpi", groups={"ab": [0, 1], "c": [2]})
    assert ci.names == ["ab", "c"]
    assert "3-fold cross-fitted (SCPI)" in ci.summary().as_text()
    assert [len(t) for _, t in cfe.folds_] == [30, 30, 30]
    assert len(cfe.fold_explainers_) == 3


def test_folds_draw_independently(data):
    X, y = data
    cfe = CrossFitExplainer(LinearRegression(), cv=2, nsamples=5)
    cfe(X, y)
    keys = {e.random_state for e in cfe.fold_explainers_}
    assert len(keys) == 2


def test_eot_arrays_and_binary_loss(data):
    X, y = data
    results = CrossFitExplainer(LinearRegression(), explainer_class=EOTExplainer,
                                cv=3, nsamples=4, n_eta=3)(X.values, y.values)
    assert results.evaluation_index is None and results.n_folds == 3
    assert np.all(np.isfinite(results.get_phi_Z("scpi")))
    labels = (y > y.median()).astype(int)
    binary = CrossFitExplainer(LogisticRegression(), cv=3, nsamples=4,
                               loss="log_loss")(X, labels)
    assert np.all(np.isfinite(binary.get_phi_X()))
    with pytest.raises(TypeError, match="predict_proba"):
        CrossFitExplainer(LinearRegression(), cv=3, loss="brier")(X, labels)


def test_group_splitter(data):
    X, y = data
    groups = np.repeat(np.arange(9), 10)
    results = CrossFitExplainer(LinearRegression(), cv=GroupKFold(3), nsamples=3)(
        X, y, cv_groups=groups)
    assert results.n_folds == 3


def test_invalid_arguments(data):
    X, y = data
    with pytest.raises(TypeError, match="fit and predict"):
        CrossFitExplainer(lambda Z: Z[:, 0])
    with pytest.raises(TypeError, match="Explainer subclass"):
        CrossFitExplainer(LinearRegression(), explainer_class=dict)
    with pytest.raises(ValueError, match="cv"):
        CrossFitExplainer(LinearRegression(), cv=1)
    with pytest.raises(TypeError, match="averaging"):
        CrossFitExplainer(LinearRegression(), method="scpi")
    with pytest.raises(TypeError, match="data is not an argument"):
        CrossFitExplainer(LinearRegression(), data=X)
    cfe = CrossFitExplainer(LinearRegression(), cv=ShuffleSplit(3, random_state=0))
    with pytest.raises(ValueError, match="partition"):
        cfe(X, y)
    with pytest.raises(ValueError, match="y is required"):
        CrossFitExplainer(LinearRegression())(X, None)
    with pytest.raises(ValueError, match="cv_groups"):
        CrossFitExplainer(LinearRegression(), cv=GroupKFold(2))(X, y, cv_groups=[1, 2])


def test_from_contributions_matches_cross_fitted_scale():
    rng = np.random.default_rng(2)
    ueifs = rng.normal([1.0, 0.0], 1.0, size=(40, 2))
    results = ExplanationResults.from_contributions(ueifs, n_folds=4, name="other")
    assert results.n_folds == 4 and results.averagings == ()
    np.testing.assert_allclose(
        results.get_se_X(), ueifs.std(axis=0, ddof=1) / np.sqrt(40 * 3 / 4))
    ci = results.conf_int(margin_method="fixed", var_floor_method="none")
    np.testing.assert_allclose(ci.get_se(), results.get_se_X())
    assert ci.settings["averaging"] is None
    assert "Method: other\n" in ci.summary().as_text()
    with pytest.raises(ValueError, match="single kind"):
        results.conf_int(averaging="scpi")
    with pytest.raises(ValueError, match="Z-space"):
        results.conf_int(target="Z")
    frame = pd.DataFrame(ueifs, columns=["u", "v"])
    assert ExplanationResults.from_contributions(frame).feature_names == ("u", "v")
