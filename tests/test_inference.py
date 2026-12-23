"""Tests for fdfi.inference: Wald tests, margins and conf_int on contributions."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.stats import norm

from fdfi.explainers import OTExplainer
from fdfi.inference import wald_inference
from fdfi.plots import confidence_interval_plot
from fdfi.results import ExplanationResults
from ._helpers import conf_int


def _model(X):
    return 2.0 * X[:, 0] + X[:, 1]


@pytest.fixture
def ot_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = _model(X) + rng.normal(size=200)
    return X, y


# Clinical groups of the CTG case study (estimates and standard errors after the
# mixture floor): under the gap rule the margin is the estimate of the second
# group, whose interval lies above 0 but whose p-value is 0.5.
CTG_PHI = np.array([0.0788, 0.0306, 0.0295, 0.0301])
CTG_SE = np.array([0.0028, 0.0019, 0.0020, 0.0021])


@pytest.mark.parametrize("alternative", ["greater", "two-sided", "less"])
@pytest.mark.parametrize(
    "margin_kw",
    [
        {"margin_method": "fixed", "margin": 0.0},
        {"margin_method": "fixed", "margin": 0.03},
        {"margin_method": "gap"},
        {"margin_method": "mixture"},
    ],
)
def test_pvalue_agrees_with_interval(alternative, margin_kw):
    rng = np.random.default_rng(1)
    phi = np.concatenate([rng.uniform(0.2, 1.0, 5), rng.normal(0, 0.01, 15)])
    se = rng.uniform(0.01, 0.05, 20)
    ci = wald_inference(phi, se, 200, alternative=alternative,
                        var_floor_method="fixed", var_floor_c=0, **margin_kw)
    m = ci.settings["margin"]
    if alternative == "less":
        by_interval = ci.get_ci_upper() < m
    else:
        by_interval = ci.get_ci_lower() > m
    np.testing.assert_array_equal(ci.get_reject_null(), by_interval)
    np.testing.assert_array_equal(ci.get_pvalue() < 0.05, by_interval)


def test_ctg_clinical_groups_under_gap_and_auto_rules():
    common = dict(alternative="greater", var_floor_method="fixed", var_floor_c=0)
    gap = wald_inference(CTG_PHI, CTG_SE, 2126, margin_method="gap", **common)
    assert gap.settings["margin"] == pytest.approx(0.0306)
    assert "1 (m)" in gap.summary().as_text()
    assert gap.get_zscore()[1] == 0 and gap.get_pvalue()[1] == 0.5
    assert gap.get_ci_lower()[1] < gap.settings["margin"]

    # With fewer than 30 units the automatic rule is the gap rule.
    auto = wald_inference(CTG_PHI, CTG_SE, 2126, **common)
    assert auto.settings["margin_method"] == "gap"
    np.testing.assert_array_equal(auto.get_pvalue(), gap.get_pvalue())


def test_relative_margin_is_a_contrast_of_contributions():
    """H0: phi_u <= c * total is the Wald test of psi_u - c * psi_total."""
    rng = np.random.default_rng(4)
    n, c = 400, 0.05
    ueifs = rng.normal([2.0, 1.0, 0.06, 0.0, -0.02], 0.5, size=(n, 5))
    ci = conf_int(ueifs, alternative="greater", margin_fraction=c)
    total = ueifs[:, ueifs.mean(axis=0) >= 0].sum(axis=1)
    contrast = ueifs - c * total[:, None]
    se = contrast.std(axis=0, ddof=1) / np.sqrt(n)
    assert ci.settings["margin"] == pytest.approx(c * total.mean())
    np.testing.assert_allclose(ci.get_se(), se)
    np.testing.assert_allclose(ci.get_zscore(), contrast.mean(axis=0) / se)
    np.testing.assert_allclose(ci.get_score(), ueifs.mean(axis=0))
    # The decision and the interval agree, and both use the same SE.
    np.testing.assert_array_equal(ci.get_reject_null(),
                                  ci.get_ci_lower() > ci.settings["margin"])
    assert ci.significant() == [0, 1]
    # A unit with no contributions still has a standard error, from c * total.
    zero = conf_int(np.column_stack([ueifs, np.zeros(n)]), alternative="greater")
    assert zero.get_se()[-1] > 0 and not zero.get_reject_null()[-1]
    text = ci.summary().as_text()
    assert f"m = {c * total.mean():.4f} (5% of the total importance, {total.mean():.4f})" in text
    assert "Std Err and bounds include the sampling error of m." in text

    # Groups sum their features' contributions; the total stays over features.
    groups = {"ab": [0, 1], "rest": [2, 3, 4]}
    g = conf_int(ueifs, groups=groups, alternative="greater", margin_fraction=c)
    assert g.settings["margin"] == pytest.approx(ci.settings["margin"])
    th = ueifs.copy()
    th[:, th.mean(axis=0) < 0] = 0
    units = np.column_stack([th[:, :2].sum(axis=1), th[:, 2:].sum(axis=1)])
    np.testing.assert_allclose(
        g.get_se(), (units - c * total[:, None]).std(axis=0, ddof=1) / np.sqrt(n)
    )

    with pytest.raises(ValueError, match="margin_fraction"):
        conf_int(ueifs, margin_fraction=1.5)
    with pytest.raises(ValueError, match="per-observation"):
        wald_inference(CTG_PHI, CTG_SE, 2126, margin_method="relative")


def test_summary_states_null_and_marks_margin_unit(ot_data):
    X, y = ot_data
    explainer = OTExplainer(_model, X, nsamples=10, random_state=0, verbose=False)
    results = explainer(X, y=y)
    groups = {"signal": [0, 1], "x2": [2], "x3": [3], "x4": [4]}
    ci = results.conf_int(groups=groups, margin_method="gap", alternative="greater")
    text = ci.summary().as_text()
    marked = ci.names[np.flatnonzero(ci.get_score() == ci.settings["margin"])[0]]
    assert f"m = {ci.settings['margin']:.4f} (gap rule, chosen from the estimates)" in text
    assert "A unit is significant when its lower bound exceeds m." in text
    assert f"{marked} (m)" in text
    assert "(m) The estimate of this unit is m, so its z is 0." in text

    ci = results.conf_int()
    text = ci.summary().as_text()
    assert f"H0: phi <= m, m = {ci.settings['margin']:.4f} (1% of the total importance" in text
    assert "(m)" not in text
    text = results.conf_int(multitest_method="bonferroni").summary().as_text()
    assert "A unit is significant when its adjusted p-value is below 0.05." in text


def test_conf_int_matches_results_groups(ot_data):
    X, y = ot_data
    explainer = OTExplainer(_model, X, nsamples=10, random_state=0, verbose=False)
    results = explainer(X, y=y)
    groups = {"a": [0, 2], "b": [1, 3, 4]}
    expected = results.conf_int(groups=groups, alternative="greater",
                                multitest_method="holm")
    got = conf_int(results.get_ueifs_X(), groups=groups, alternative="greater",
                   multitest_method="holm")
    assert got.names == expected.names
    for field in ("score", "se", "ci", "pvalue", "pvalue_adj", "reject_null"):
        np.testing.assert_array_equal(getattr(got, f"get_{field}")(),
                                      getattr(expected, f"get_{field}")())


def test_conf_int_reproduces_benchmark_formula():
    """The variance floor of the benchmark (Appendix B) is a fixed floor."""
    rng = np.random.default_rng(2)
    n, d, K = 400, 6, 2
    y = rng.normal(0, 1.3, n)
    ueifs = rng.normal([0.3, 0.1, 0.0, -0.02, 0.05, 0.0], 0.5, size=(n, d))
    var_y = np.var(y, ddof=1)
    c = min(np.sqrt(var_y), var_y, var_y**2, var_y**4) / d**2
    # Reference: sigma = sqrt(Var(psi) + c), se = sigma / sqrt(n (K-1)/K).
    thresholded = ueifs.copy()
    thresholded[:, thresholded.mean(axis=0) < 0] = 0
    se_ref = np.sqrt(thresholded.var(axis=0, ddof=1) + c) / (
        np.sqrt(n) * np.sqrt((K - 1) / K))
    p_ref = norm.sf(thresholded.mean(axis=0) / se_ref)

    ci = conf_int(ueifs, n_folds=K, groups=np.arange(d), alternative="greater",
                  margin_method="fixed", var_floor_method="fixed",
                  var_floor_c=np.sqrt(c * K / (K - 1)))
    np.testing.assert_allclose(ci.get_se(), se_ref, rtol=1e-12)
    np.testing.assert_allclose(ci.get_pvalue(), p_ref, rtol=1e-9)
    np.testing.assert_array_equal(ci.get_reject_null(), p_ref < 0.05)


@pytest.mark.parametrize(
    "ueifs, kwargs, match",
    [
        (np.zeros(5), {}, "2D"),
        (np.zeros((1, 3)), {}, "at least two rows"),
        (np.array([[0.0, np.nan], [1.0, 2.0]]), {}, "NaN"),
        (np.zeros((5, 2)), {"n_folds": 0}, "n_folds"),
        (np.zeros((5, 2)), {"alternative": "bigger"}, "alternative"),
        (np.zeros((5, 2)), {"margin_method": "best"}, "margin_method"),
        (np.zeros((5, 2)), {"var_floor_method": "max"}, "var_floor_method"),
    ],
)
def test_conf_int_rejects_bad_input(ueifs, kwargs, match):
    with pytest.raises(ValueError, match=match):
        conf_int(ueifs, **kwargs)


def test_flow_jacobian_has_no_tensor_warning():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchdiffeq")
    from fdfi.models import FlowMatchingModel

    model = FlowMatchingModel(np.zeros((8, 3)), dim=3, hidden_dim=8,
                              time_embed_dim=4, num_blocks=1,
                              device=torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        J = model.Jacobi_N(np.ones(3), t_span=(0, 1))
    assert J.shape == (3, 3)


def test_margin_ignored_without_fixed_method_warns():
    rng = np.random.default_rng(3)
    ueifs = rng.normal(0.1, 1.0, size=(200, 4))
    with pytest.warns(UserWarning, match="margin_method='fixed'"):
        ci = conf_int(ueifs, margin=0.5, alternative="greater")
    assert ci.settings["margin_method"] == "relative" and ci.settings["margin"] != 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fixed = conf_int(ueifs, margin=0.5, margin_method="fixed", alternative="greater")
    assert fixed.settings["margin"] == 0.5


def test_inference_is_reachable_from_package():
    import fdfi

    assert callable(fdfi.inference.wald_inference)
    # Contributions computed elsewhere go through the results object.
    assert not hasattr(fdfi.inference, "conf_int")
    assert fdfi.CrossFitExplainer is fdfi.explainers.CrossFitExplainer


def test_relative_margin_without_contributions_explains_itself():
    from fdfi.results import ExplanationResults

    est = {"phi_X": np.array([1.0, 0.1, 0.0]), "se_X": np.full(3, 0.1),
           "phi_Z": np.array([1.0, 0.1, 0.0]), "se_Z": np.full(3, 0.1)}
    results = ExplanationResults(est, n=50)
    with pytest.raises(ValueError, match="margin_method='fixed'"):
        results.conf_int()
    assert results.conf_int(margin_method="fixed").settings["margin"] == 0.0


def test_relative_margin_falls_back_to_the_floor_without_a_clear_total():
    """With no clear total importance, m is near zero and the floor returns."""
    rng = np.random.default_rng(3)
    strong = rng.normal(size=(200, 4)) * 0.1 + np.array([1.0, 0.5, 0.0, 0.0])
    ci = conf_int(strong)
    assert ci.settings["var_floor_method"] == "none"
    assert "mixture variance floor" not in ci.summary().as_text()
    null = rng.normal(size=(200, 4)) * 0.1
    ci = conf_int(null)
    assert ci.settings["var_floor_method"] == "mixture"
    assert "mixture variance floor is used" in ci.summary().as_text()
    # An explicit choice is kept.
    assert conf_int(null, var_floor_method="none").settings["var_floor_method"] == "none"


def test_cross_fitted_inference_from_one_explainer_per_fold():
    """The documented recipe: fit per fold, pool held-out rows, pass n_folds."""
    from sklearn.model_selection import KFold

    rng = np.random.default_rng(5)
    n, d, K = 120, 3, 2
    X = rng.normal(size=(n, d))
    y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n)
    ueifs = np.empty((n, d))
    for k, (train, test) in enumerate(KFold(K, shuffle=True, random_state=0).split(X)):
        coef = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
        explainer = OTExplainer(lambda Z, c=coef: Z @ c, X[train], nsamples=5,
                                random_state=k)
        ueifs[test] = explainer(X[test], y=y[test]).get_ueifs_X()
    ci = conf_int(ueifs, n_folds=K, margin_method="fixed", var_floor_method="none")
    np.testing.assert_allclose(ci.get_score(), ueifs.mean(axis=0))
    np.testing.assert_allclose(
        ci.get_se(), ueifs.std(axis=0, ddof=1) / np.sqrt(n * (K - 1) / K))
    # The default relative margin scales the contrast's standard error alike.
    np.testing.assert_allclose(
        conf_int(ueifs, n_folds=K).get_se(),
        conf_int(ueifs).get_se() * np.sqrt(K / (K - 1)))


def test_zero_standard_error_gives_infinite_z():
    noise = np.random.default_rng(0).normal(size=200)
    ueifs = np.column_stack([
        np.full(200, 2.0), 0.5 + noise, np.zeros(200), np.full(200, 0.125),
    ])
    ci = ExplanationResults.from_contributions(ueifs).conf_int(
        margin_method="fixed", margin=0.125, var_floor_method="none",
        multitest_method="fdr_bh",
    )
    z = ci.get_zscore()
    assert z[0] == np.inf and z[2] == -np.inf and z[3] == 0
    assert ci.get_pvalue()[0] == 0 and ci.get_pvalue()[2] == 1
    assert ci.get_ranking().tolist() == [1, 2, 4, 3]
    summary = ci.summary()
    assert "inf" in summary.as_text() and "-inf" in summary.as_html()
    assert r"$\infty$" in summary.as_latex()
    fig, _ = confidence_interval_plot(ci, show=False)
    plt.close(fig)
