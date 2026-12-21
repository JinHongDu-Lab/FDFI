"""Tests for fdfi.inference: Wald tests, margins and conf_int on contributions."""

import warnings

import numpy as np
import pytest
from scipy.stats import norm

from fdfi.explainers import Crossfitting, OTExplainer
from fdfi.inference import conf_int, wald_inference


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

    # Fewer than 10 units: the automatic rule tests H0: phi <= 0.
    auto = wald_inference(CTG_PHI, CTG_SE, 2126, **common)
    assert auto.settings["margin"] == 0 and auto.settings["margin_method"] == "fixed"
    assert "(m)" not in auto.summary().as_text()
    assert auto.get_reject_null().all()
    assert np.all(auto.get_pvalue() < 1e-6)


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

    text = results.conf_int().summary().as_text()
    assert "H0: phi <= m, m = 0 (fixed at 0 by the automatic rule" in text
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


@pytest.mark.parametrize("kw", [
    dict(alternative="greater", margin_method="fixed",
         var_floor_method="fixed", var_floor_c=0.1),
    dict(),  # defaults: automatic margin, mixture floor
    dict(alternative="greater", multitest_method="fdr_bh"),
])
def test_conf_int_matches_crossfitting(ot_data, kw):
    X, y = ot_data
    cf = Crossfitting(_model, X, explainer_class=OTExplainer, cv=2, y=y,
                      nsamples=5, random_state=0)
    results = cf()
    expected = results.conf_int(**kw)
    # Crossfitting thresholds every feature, i.e. every feature is its own group.
    got = conf_int(results.get_ueifs_X(), n_folds=2, groups=np.arange(X.shape[1]), **kw)
    for field in ("score", "se", "pvalue", "reject_null"):
        np.testing.assert_allclose(getattr(got, f"get_{field}")(),
                                   getattr(expected, f"get_{field}")(), rtol=1e-12)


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
        (np.zeros(5), {}, "2-D"),
        (np.zeros((1, 3)), {}, "at least 2 rows"),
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
    assert ci.settings["margin"] == 0.0  # 'auto' with 4 units
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fixed = conf_int(ueifs, margin=0.5, margin_method="fixed", alternative="greater")
    assert fixed.settings["margin"] == 0.5


def test_inference_is_reachable_from_package():
    import fdfi

    assert fdfi.inference.conf_int is conf_int
