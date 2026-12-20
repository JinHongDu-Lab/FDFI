"""JSS C5. Fail at the public boundary, before calculating invalid scores."""

import numpy as np
import pandas as pd
import pytest

from fdfi import losses, plots, utils
from fdfi.explainers import Crossfitting, EOTExplainer, FlowExplainer, OTExplainer
from fdfi.inference import conf_int, wald_inference
from fdfi.results import ConfIntResults, ExplanationResults

X = np.random.default_rng(12).normal(size=(20, 5))


def model(x):
    return x[:, 0]


@pytest.fixture
def ot():
    return OTExplainer(model, X, nsamples=3, compute_diagnostics=False)


def test_wrong_number_of_features(ot):
    with pytest.raises(ValueError, match="X.*5 features.*3 features"):
        ot(X[:, :3])


def test_wrong_response_length(ot):
    with pytest.raises(ValueError, match=r"y.*20.*19"):
        ot(X, X[:-1, 0])


def test_invalid_target(ot):
    with pytest.raises(ValueError, match="target.*X.*Z"):
        ot(X).conf_int(target="W")


def test_invalid_alpha(ot):
    with pytest.raises(ValueError, match="alpha.*0.*1"):
        ot(X).conf_int(alpha=3)


def test_all_nan_matrix(ot):
    with pytest.raises(ValueError, match="X.*NaN"):
        ot(np.full_like(X, np.nan))


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 5)),
        np.zeros((5, 0)),
        X[0],
        X.astype(str),
        X.astype(complex),
        X * np.inf,
        np.full_like(X, np.nan),
    ],
)
@pytest.mark.parametrize(
    "cls", [OTExplainer, EOTExplainer, FlowExplainer, Crossfitting]
)
def test_matrix_boundaries(bad, cls):
    with pytest.raises(ValueError, match="data"):
        cls(model, bad)
    options = {"fit_flow": False} if cls is FlowExplainer else {}
    exp = cls(model, X, **options)
    with pytest.raises(ValueError, match="X"):
        exp(bad)


@pytest.mark.parametrize(
    "bad", [X[:, :1], np.zeros(21), np.full(20, np.inf), ["x"] * 20]
)
def test_response_validation_before_work(bad):
    def fail(_):
        pytest.fail("invalid response reached model")

    with pytest.raises(ValueError, match="y"):
        OTExplainer(fail, X)(X, y=bad)
    with pytest.raises(ValueError, match="y"):
        Crossfitting(fail, X, y=bad)


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (OTExplainer, {"nsamples": 0}),
        (OTExplainer, {"nsamples": True}),
        (OTExplainer, {"nsamples": 0.5}),
        (OTExplainer, {"random_state": -1}),
        (OTExplainer, {"regularize": -1}),
        (OTExplainer, {"sampling_method": "trial"}),
        (OTExplainer, {"model_input": "list"}),
        (OTExplainer, {"diagnostics_subset_max_samples": 0}),
        (EOTExplainer, {"n_jobs": 0}),
        (EOTExplainer, {"n_jobs": -2}),
        (EOTExplainer, {"n_eta": 1}),
        (EOTExplainer, {"epsilon": -1}),
        (EOTExplainer, {"epsilon": np.nan}),
        (EOTExplainer, {"auto_epsilon": "no"}),
        (FlowExplainer, {"num_steps": -1}),
        (FlowExplainer, {"jacobian_n_samples": 0}),
        (FlowExplainer, {"flow_solver_rtol": -1}),
        (FlowExplainer, {"flow_solver_method": ""}),
        (FlowExplainer, {"diagnostics_solver_atol": np.nan}),
        (FlowExplainer, {"method": None}),
        (FlowExplainer, {"flow_training_seed": -1}),
        (Crossfitting, {"cv": 1}),
        (Crossfitting, {"cv": 21}),
        (Crossfitting, {"groups": np.arange(12)}),
    ],
)
def test_settings(cls, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        cls(model, X, **kwargs)


@pytest.mark.parametrize(
    "cls", [OTExplainer, EOTExplainer, FlowExplainer, Crossfitting]
)
def test_model_interface(cls):
    with pytest.raises(TypeError, match="model"):
        cls(42, X)


@pytest.mark.parametrize(
    "bad",
    [lambda x: 1, lambda x: x, lambda x: x[:-1, 0], lambda x: np.full(len(x), np.nan)],
)
def test_model_predictions(bad):
    with pytest.raises(ValueError, match="model"):
        OTExplainer(bad, X)(X)


def test_counterfactual_validation():
    def bad(x):
        return x[:, 0] if len(x) == len(X) else x

    with pytest.raises(ValueError, match="scalar prediction"):
        OTExplainer(bad, X, nsamples=2)(X)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0},
        {"alpha": 1},
        {"alpha": np.nan},
        {"alpha": True},
        {"margin_method": "unknown"},
        {"var_floor_method": "unknown"},
        {"alternative": "larger"},
        {"margin": np.inf},
        {"var_floor_c": np.nan},
        {"margin_quantile": 0},
        {"var_floor_quantile": 1},
        {"threshold_null": "False"},
        {"multitest_method": "bad-method"},
        {"multitest_method": 3},
    ],
)
def test_inference_routes(ot, kwargs):
    for fn in (ot(X).conf_int, lambda **kw: conf_int(X, **kw)):
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            fn(**kwargs)


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, None])
def test_folds(bad):
    with pytest.raises(ValueError, match="n_folds"):
        conf_int(X, n_folds=bad)


@pytest.mark.parametrize(
    "groups",
    [
        {},
        {"a": []},
        {"a": [0, 0]},
        {"a": [-1]},
        {"a": [5]},
        {"a": [1.1]},
        {"a": [True, 1]},
        {"a": [[0]]},
        np.arange(4),
        np.array([0, 0, 1, 1, np.nan]),
        pd.DataFrame({"group": [1, 0]}),
        pd.DataFrame({"group": [1, 0, 2, 0, 1]}),
        pd.DataFrame({"group": [0] * 5}),
        pd.DataFrame({"group": [1, 0, 0, np.nan, 1]}),
        pd.DataFrame(np.ones((5, 2)), columns=["group", "group"]),
    ],
)
def test_group_validation(groups, ot):
    for fn in (ot(X).conf_int, lambda **kw: conf_int(X, **kw)):
        with pytest.raises(ValueError, match="groups"):
            fn(groups=groups)


def test_legitimate_special_values():
    data = X.copy()
    data[:, -1] = 1
    exp = EOTExplainer(model, data, n_jobs=-1, epsilon=0, nsamples=2)
    assert np.isnan(exp(data[:1]).get_se_X()).all()
    ci = exp(data).conf_int(
        groups={"a": [0, 1], "b": [1, 2]},
        alternative="less",
        var_floor_method="fixed",
        var_floor_c=0,
    )
    assert np.isneginf(ci.get_ci_lower()).all()
    assert ci.names == ["a", "b"]
    assert wald_inference([-0.2], [0.01], 10).get_score()[0] < 0


def test_invalid_shapes_and_scalar_loss():
    with pytest.raises(ValueError, match="se_X"):
        ExplanationResults({"phi_X": np.ones(2), "se_X": np.ones(3)})
    with pytest.raises(ValueError, match="ranking"):
        ConfIntResults({"score": np.ones(2), "ranking": np.arange(3)})
    with pytest.raises(ValueError, match="se_raw"):
        wald_inference([1, 2], [-1, 2], 10)
    with pytest.raises(ValueError, match="per-sample"):
        OTExplainer(model, X, loss=lambda a, b: np.mean((a - b) ** 2))(X)
    with pytest.raises(ValueError, match="binary"):
        OTExplainer(model, X, loss="log_loss")(X, y=X[:, 0])


@pytest.mark.parametrize(
    "fn,key",
    [
        (lambda: losses.huber(X, X, delta=0), "delta"),
        (lambda: losses.pinball(X, X, quantile=2), "quantile"),
        (lambda: losses.log_loss(X, X, eps=1), "eps"),
        (lambda: losses.squared_error(X, X[:, :2]), "broadcast"),
        (lambda: utils.compute_latent_independence(X, subset_size=0), "subset_size"),
        (lambda: utils.compute_mmd(X, X, sigma=np.inf), "sigma"),
        (lambda: utils.sample_background(X, -1), "n_samples"),
        (lambda: plots.summary_bar(X[0], max_display=1.5), "max_display"),
        (lambda: plots.dependence_plot(5, X, X), "feature_idx"),
        (lambda: plots.waterfall_plot(X, row=20), "row"),
        (lambda: plots.summary_plot(X, features=X[:, 1:]), "features"),
    ],
)
def test_public_helpers(fn, key):
    with pytest.raises(ValueError, match=key):
        fn()


def test_flow_training_validation():
    pytest.importorskip("torch")
    from fdfi.models import FlowMatchingModel

    with pytest.raises(ValueError, match="features"):
        FlowMatchingModel(X, dim=4)
    flow = FlowMatchingModel(X, dim=5)
    for kw in [{"batch_size": 0}, {"lr": -1}, {"dequantize_noise": -0.1}]:
        with pytest.raises(ValueError, match=next(iter(kw))):
            flow.fit(num_steps=0, **kw)
    with pytest.raises(ValueError, match="t_span"):
        flow.sample_batch(X, t_span=(1, 1))


def test_invalid_solver_fails_before_flow_training():
    pytest.importorskip("torchdiffeq")
    with pytest.raises(ValueError, match="flow_solver_method"):
        FlowExplainer(model, X, flow_solver_method="unknown", num_steps=1)


def test_invalid_call_does_not_consume_random_draw(ot):
    with pytest.raises(ValueError, match="y"):
        ot(X, y=np.zeros(1))
    same = OTExplainer(model, X, nsamples=3, compute_diagnostics=False)
    np.testing.assert_array_equal(ot(X).get_ueifs_X(), same(X).get_ueifs_X())


def test_cv_split_checks():
    class Bad:
        def split(self, data, **kwargs):
            yield [0, 1], [1, 2]

    with pytest.raises(ValueError, match="disjoint"):
        Crossfitting(model, X, cv=Bad())()
