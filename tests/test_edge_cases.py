"""Regression checks for observation identities, CV and loss boundaries."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from fdfi import losses, plots
from fdfi.explainers import EOTExplainer, FlowExplainer, OTExplainer
from fdfi.results import ExplanationResults


@pytest.fixture
def frame():
    return pd.DataFrame(
        np.random.default_rng(14).normal(size=(20, 3)),
        columns=["size", "age", "distance"],
        index=pd.Index(np.arange(20) * 7 + 3, name="sample"),
    )


def predict(x):
    return x[:, 0] - x[:, 1]


def check_plots(r, ev):
    calls = [
        lambda x: plots.summary_plot(r, features=x, show=False),
        lambda x: plots.dependence_plot("age", r, x, show=False),
        lambda x: plots.waterfall_plot(r, features=x, row=0, show=False),
    ]
    pd.testing.assert_index_equal(r.evaluation_index, ev.index)
    for call in calls:
        fig, _ = call(ev)
        plt.close(fig)
        for wrong in (ev.iloc[::-1], ev.rename(index={ev.index[0]: -999})):
            with pytest.raises(ValueError, match="evaluation index"):
                call(wrong)


@pytest.mark.parametrize("path", ["ot", "eot", "flow", "both"])
def test_evaluation_index_and_plot_pairs(frame, path):
    bg, ev = frame.iloc[:12], frame.iloc[12:].copy()
    cls, kw = OTExplainer, {}
    if path == "eot":
        cls, kw = EOTExplainer, {"n_eta": 3}
    elif path in ("flow", "both"):
        pytest.importorskip("torchdiffeq")
        cls = FlowExplainer
        kw = dict(
            num_steps=2,
            device="cpu",
            verbose=False,
        )
    exp = cls(predict, bg, nsamples=3, compute_diagnostics=False, **kw)
    r = exp(ev, y=ev["age"])
    check_plots(r, ev)
    if path == "both":
        assert r.get_ueifs_X("scpi").shape == ev.shape
        assert r.conf_int(averaging="scpi").names == list(ev)
    # A later call, a changed caller-owned index and edits to a returned
    # index must not rewrite the identity of the earlier contributions.
    labels = ev.index.copy(deep=True)
    assert exp(ev.iloc[::-1]).evaluation_index.equals(labels[::-1])
    ev.index = ev.index[::-1]
    r.evaluation_index.name = "changed"
    pd.testing.assert_index_equal(r.evaluation_index, labels)


def test_waterfall_single_series_and_multiindex(frame):
    frame.index = pd.MultiIndex.from_product([["a", "b"], range(10)])
    r = OTExplainer(predict, frame, nsamples=2)(frame)
    pd.testing.assert_index_equal(r.evaluation_index, frame.index)
    fig, _ = plots.waterfall_plot(r, frame.iloc[2], row=2, show=False)
    plt.close(fig)
    with pytest.raises(ValueError, match="row label"):
        plots.waterfall_plot(r, frame.iloc[0], row=2, show=False)


def test_array_input_does_not_inherit_background_rows(frame):
    exp = OTExplainer(predict, frame, nsamples=2)
    a = exp(frame.to_numpy())
    assert a.evaluation_index is None
    b = exp(frame)
    for values, features in ((a, frame.iloc[::-1]), (b, frame.to_numpy()[::-1])):
        fig, _ = plots.summary_plot(values, features, show=False)
        plt.close(fig)


def test_invalid_index_metadata():
    data = {"phi_X": np.ones(2)}
    with pytest.raises(ValueError, match="contributions"):
        ExplanationResults(data, evaluation_index=[1, 2])
    data["ueifs_X"] = np.ones((2, 2))
    with pytest.raises(ValueError, match="one label"):
        ExplanationResults(data, evaluation_index=[1])


@pytest.mark.parametrize("missing", [np.nan, pd.NA, None, pd.NaT, ("a", np.nan)])
def test_missing_columns(frame, missing):
    bad = frame.copy()
    bad.columns = ["size", "age", missing]
    with pytest.raises(ValueError, match="missing column"):
        OTExplainer(predict, bad)
    with pytest.raises(ValueError, match="missing column"):
        OTExplainer(predict, frame)(bad)


@pytest.mark.parametrize("names", [["a", "b", "a"], ["a", None, "c"]])
def test_invalid_display_labels(frame, names):
    r = OTExplainer(predict, frame)(frame)
    for fn in (
        r.summary_frame,
        r.conf_int().summary_frame,
        lambda **kw: plots.summary_bar(r, show=False, **kw),
    ):
        with pytest.raises(ValueError, match="feature_names"):
            fn(feature_names=names)


@pytest.mark.parametrize("arg", ["y_true", "y_pred"])
@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_direct_brier_out_of_range(arg, bad):
    args = dict(y_true=[0, 1], y_pred=[0.1, 0.9])
    args[arg] = [0, bad]
    with pytest.raises(ValueError, match=arg):
        losses.brier(**args)


@pytest.mark.parametrize("bad", [-1, 0.5, 2])
def test_direct_zero_one_requires_labels(bad):
    with pytest.raises(ValueError, match="binary"):
        losses.zero_one([bad], [0.7])
    np.testing.assert_array_equal(losses.zero_one([0, 1], [-2, 4], threshold=0), [0, 0])


@pytest.mark.parametrize("loss", [losses.brier, losses.log_loss])
def test_soft_reference_is_distinct_from_observed_labels(frame, loss):
    p = np.array([[0.25, 0.75]])
    q = np.array([[0.5, 0.2], [0.4, 0.9]])
    assert loss(p, q).shape == (2, 2)
    expected = (
        (p - q) ** 2
        if loss is losses.brier
        else -(p * np.log(q) + (1 - p) * np.log(1 - q))
    )
    np.testing.assert_allclose(loss(p, q), expected)
    exp = OTExplainer(
        lambda x: 1 / (1 + np.exp(-x[:, 0])), frame, loss=loss, nsamples=2
    )
    assert np.isfinite(exp(frame).get_phi_X()).all()
    with pytest.raises(ValueError, match="binary"):
        exp(frame, y=np.full(len(frame), 0.25))


@pytest.mark.parametrize(
    "fn, expected",
    [
        (losses.squared_error, 40000),
        (losses.absolute_error, 200),
        (losses.huber, 199.5),
        (losses.pinball, 100),
    ],
)
def test_integer_arithmetic(fn, expected):
    assert (
        fn(np.array([100], dtype=np.int8), np.array([-100], dtype=np.int8))[0]
        == expected
    )
    for dtype in (np.int8, np.int16, np.uint16, np.int32, np.int64, np.uint64):
        bounds = np.iinfo(dtype)
        values = np.array([bounds.max, bounds.min], dtype=dtype)
        np.testing.assert_allclose(
            fn(values, values[::-1]),
            fn(values.astype(float), values[::-1].astype(float)),
        )
        assert (
            fn(values[:1], values[:1] - 1)[0] == fn(np.array([1.0]), np.array([0.0]))[0]
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_residual_path(dtype):
    a = np.array([-0.42, 1.1, 10.2], dtype=dtype)
    b = np.array([0.1, 0.2, -0.5], dtype=dtype)
    for fn, expected in (
        (losses.squared_error, (a - b) ** 2),
        (losses.absolute_error, abs(a - b)),
    ):
        got = fn(a, b)
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)


def test_diagnose_on_a_subset_of_another_size():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(100, 3))
    explainer = OTExplainer(lambda x: x[:, 0], X, nsamples=3)
    diag = explainer.diagnose(X_orig=X[:40])
    assert np.isfinite(diag["distribution_fidelity_mmd"])
    with pytest.raises(ValueError):
        explainer.diagnose(X_orig=X[:40, :2])


def test_plots_accept_unlabelled_pandas_contributions(frame):
    values = np.random.default_rng(0).normal(size=frame.shape)
    unlabelled = pd.DataFrame(values)
    fig, ax = plots.summary_plot(unlabelled, features=frame, show=False)
    assert {t.get_text() for t in ax.get_yticklabels()} == set(frame)
    plt.close(fig)
    fig, _ = plots.waterfall_plot(
        pd.Series(values[2]), features=frame.iloc[2], show=False
    )
    plt.close(fig)
    named = frame.set_axis([f"r{i}" for i in range(len(frame))], axis=0)
    fig, _ = plots.waterfall_plot(unlabelled, features=named, row="r2", show=False)
    plt.close(fig)
    # Integer names in another order are names, not default labels.
    with pytest.raises(ValueError, match="names and order"):
        plots.summary_plot(unlabelled, features=frame.set_axis([2, 1, 0], axis=1), show=False)
    with pytest.raises(ValueError, match="same order"):
        plots.summary_plot(
            unlabelled, features=frame.set_axis(range(19, -1, -1), axis=0), show=False
        )


@pytest.mark.parametrize("nullable", [False, True])
def test_row_plots_accept_mixed_numeric_columns(nullable):
    X = pd.DataFrame({
        "size": [0.5, 1.5, 2.5], "smoker": [True, False, True], "count": [3, 1, 2]
    })
    if nullable:
        X = X.astype({"smoker": "boolean", "count": "Int64"})
        X.loc[0, "count"] = pd.NA
    values = np.arange(9.0).reshape(3, 3)
    results = ExplanationResults.from_contributions(values, feature_names=list(X))
    for call in (
        lambda: plots.waterfall_plot(results, X, row=0, show=False),
        lambda: plots.waterfall_plot(values[0], X.iloc[0], show=False),
        lambda: plots.force_plot(0.0, results, X, row=0, show=False),
        lambda: plots.force_plot(0.0, values[0], X.iloc[0], show=False),
    ):
        fig, ax = call()
        text = " ".join(t.get_text() for t in fig.findobj(plt.Text))
        assert "smoker" in text
        plt.close(fig)
    with pytest.raises(ValueError, match="features must contain real numeric"):
        plots.waterfall_plot(
            values[0], pd.Series([0.5, "yes", 3], index=X.columns), show=False
        )
