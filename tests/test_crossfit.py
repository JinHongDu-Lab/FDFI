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
    with pytest.raises(TypeError, match="averaging is not an argument"):
        CrossFitExplainer(LinearRegression(), averaging="scpi")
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


def test_classifiers_are_explained_through_probabilities(data):
    X, y = data
    labels = (y > y.median()).astype(int)
    cfe = CrossFitExplainer(LogisticRegression(), cv=2, nsamples=3)
    cfe(X, labels)  # default squared error: the probability, not the label
    prediction = cfe.fold_explainers_[0].model(X.iloc[:10])
    assert np.all((prediction > 0) & (prediction < 1))
    three = np.repeat([0, 1, 2], 30)
    with pytest.raises(TypeError, match="binary classifier"):
        CrossFitExplainer(LogisticRegression(), cv=2, nsamples=3)(X, three)
    # The loss compares the probability of the second class with its
    # indicator, whatever the label coding.
    expected = cfe(X, labels).get_phi_X()
    for coded in (labels + 1, 2 * labels - 1):
        np.testing.assert_allclose(cfe(X, coded).get_phi_X(), expected)
    log_loss = CrossFitExplainer(LogisticRegression(), cv=2, nsamples=3, loss="log_loss")
    np.testing.assert_allclose(log_loss(X, labels + 1).get_phi_X(), log_loss(X, labels).get_phi_X())


def test_latent_fields_only_with_shared_coordinates(data):
    pytest.importorskip("torch")
    from fdfi.explainers import FlowExplainer

    X, y = data
    flow = dict(explainer_class=FlowExplainer, cv=2, nsamples=2, num_steps=2,
                verbose=False, compute_diagnostics=False)
    results = CrossFitExplainer(LinearRegression(), **flow)(X, y)
    assert np.all(np.isfinite(results.get_phi_X("scpi")))
    with pytest.raises(KeyError):
        results.get_phi_Z()
    with pytest.raises(ValueError, match="unrelated latent coordinates"):
        results.conf_int(target="Z")
    shared = CrossFitExplainer(
        LinearRegression(), flow_model=_fold_flow(X), **flow)(X, y)
    assert shared.get_phi_Z().shape == (3,)
    ot = CrossFitExplainer(LinearRegression(), cv=2, nsamples=2)(X, y)
    assert ot.conf_int(target="Z", groups={"ab": ["Z0", "Z1"]}).names == ["ab"]
    named = CrossFitExplainer(LinearRegression(), cv=2, nsamples=2,
                              latent_names=["u", "v", "w"])(X, y)
    assert named.conf_int(target="Z").names == ["u", "v", "w"]


def _fold_flow(X):
    from fdfi.explainers import FlowExplainer

    trainer = FlowExplainer(lambda v: v[:, 0], X.values, num_steps=2, verbose=False,
                            compute_diagnostics=False)
    return trainer.flow_model


def test_seed_per_fold(data):
    X, y = data
    cv = KFold(2, shuffle=True, random_state=3)
    cfe = CrossFitExplainer(LinearRegression(), cv=cv, random_state=[7, 11], nsamples=3)
    results = cfe(X.values, y.values)
    assert [e.random_state for e in cfe.fold_explainers_] == [7, 11]
    expected = np.empty(X.shape)
    for (train, test), seed in zip(cv.split(X), (7, 11)):
        model = LinearRegression().fit(X.values[train], y.values[train])
        expected[test] = OTExplainer(model.predict, X.values[train], nsamples=3,
                                     random_state=seed)(X.values[test], y=y.values[test]).get_ueifs_X()
    np.testing.assert_array_equal(results.get_ueifs_X(), expected)
    with pytest.raises(TypeError, match="splitter"):
        CrossFitExplainer(LinearRegression(), cv=2, random_state=[1, 2])
    with pytest.raises(ValueError, match="2 seeds for 3 folds"):
        CrossFitExplainer(LinearRegression(), cv=KFold(3), random_state=[1, 2])(X, y)
    with pytest.raises(ValueError, match="random_state"):
        CrossFitExplainer(LinearRegression(), cv=KFold(2), random_state=1.5)


def test_top_level_explainers():
    import fdfi
    from fdfi import explainers

    for name in ("OTExplainer", "EOTExplainer", "FlowExplainer", "CrossFitExplainer"):
        assert getattr(fdfi, name) is getattr(explainers, name)
        assert name in fdfi.__all__


@pytest.mark.parametrize("explainer_class", [OTExplainer, EOTExplainer])
def test_warns_when_a_training_fold_has_too_few_rows(explainer_class):
    X = np.random.default_rng(0).normal(size=(12, 6))
    cfe = CrossFitExplainer(
        LinearRegression(), explainer_class, cv=2, nsamples=2, compute_diagnostics=False
    )
    with pytest.warns(UserWarning, match="6 rows for 6 features"):
        cfe(X, X[:, 0])


def test_multiclass_response_is_refused_when_folds_hold_two_classes(data):
    X, _ = data
    y = np.repeat([0, 1, 2], 30)
    with pytest.raises(TypeError, match="y has 3 classes"):
        CrossFitExplainer(LogisticRegression(), cv=KFold(3))(X, y)
