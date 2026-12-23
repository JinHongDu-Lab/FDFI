"""Named inputs, independent samples and result metadata."""

from io import StringIO
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fdfi import plots
from fdfi.explainers import EOTExplainer, FlowExplainer, OTExplainer
from ._helpers import conf_int
from fdfi.utils import get_feature_names, sample_background


@pytest.fixture
def data():
    frame = pd.DataFrame(
        np.random.default_rng(9).normal(size=(96, 3)),
        columns=["size", "age", "weight"],
        index=np.arange(96) + 100,
    )
    return frame, frame["age"] - 2 * frame["size"]


def predict(x):
    return x[:, 1] - 2 * x[:, 0]


def pipeline():
    return make_pipeline(
        ColumnTransformer([("features", StandardScaler(), ["size", "age"])]),
        LinearRegression(),
    )


def test_dataframe_call_and_exports(data):
    Xd, y = data
    rf = RandomForestRegressor(n_estimators=4, random_state=0).fit(Xd, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = OTExplainer(rf.predict, Xd, nsamples=20, random_state=0)(Xd, y=y)
    ci = r.conf_int()
    summary = ci.summary()
    names = list(Xd)
    assert list(r.feature_names) == ci.names == names
    for table in (
        r.summary_frame(),
        ci.summary_frame(),
        summary.table,
        pd.read_csv(StringIO(summary.table.to_csv()), index_col=0),
    ):
        assert table.index.tolist() == names
    for render in (
        summary.as_text,
        summary.as_html,
        summary.as_latex,
        lambda: str(summary),
    ):
        assert all(name in render() for name in names)
    assert set(ci.significant()) <= set(names)
    assert r.conf_int(groups={"pair": [0, 1]}).names == ["pair"]
    assert r.conf_int(target="Z").names == ["Z0", "Z1", "Z2"]
    assert r.summary_frame(target="Z").index.tolist() == ["Z0", "Z1", "Z2"]
    assert r.summary_frame(feature_names=list("ABC")).index.tolist() == list("ABC")
    assert get_feature_names(Xd) == names
    assert list(sample_background(Xd, 5, random_state=1)) == names


def explainer(cls, model, bg, method):
    options = dict(
        nsamples=3, sampling_method=method, random_state=5, compute_diagnostics=False
    )
    if cls is FlowExplainer:
        pytest.importorskip("torch")
        options.update(num_steps=3, verbose=False, device="cpu")
    if cls is EOTExplainer:
        options.update(n_jobs=2, n_eta=3)
    return cls(model, bg, **options)


@pytest.mark.parametrize(
    "cls,method",
    [
        (cls, method)
        for cls in (OTExplainer, EOTExplainer, FlowExplainer)
        for method in ("resample", "permutation", "normal")
    ]
    + [(FlowExplainer, "condperm")],
)
def test_three_disjoint_samples(data, cls, method):
    X, y = data
    train, bg, ev = X.iloc[:48], X.iloc[48:80], X.iloc[80:]
    named = pipeline().fit(train, y.loc[train.index])
    plain = make_pipeline(StandardScaler(), LinearRegression()).fit(
        train.values[:, :2], y.values[:48]
    )
    exp = explainer(cls, named.predict, bg, method)
    arr = explainer(cls, lambda a: plain.predict(a[:, :2]), bg.values, method)
    assert exp.feature_names == tuple(bg)
    original = exp.Z_full.copy()
    transform = exp.flow_model if cls is FlowExplainer else exp.L.copy()
    for response in (None, y.loc[ev.index]):
        a = exp(ev, y=response)
        b = arr(ev.values, y=None if response is None else response.values)
        assert a.n == 16 and a.get_ueifs_X().shape == (16, 3)
        assert a.feature_names == tuple(bg)
        np.testing.assert_array_equal(exp.Z_full, original)
        assert a.conf_int(averaging="scpi").names == list(X)
        np.testing.assert_allclose(
            a.get_phi_X("scpi"), b.get_phi_X("scpi"), atol=1e-12
        )
        if cls is FlowExplainer:
            assert exp.flow_model is transform
        else:
            np.testing.assert_array_equal(exp.L, transform)
        for field in ("phi_X", "phi_Z", "se_X", "se_Z", "ueifs_X"):
            np.testing.assert_allclose(
                getattr(a, "get_" + field)(), getattr(b, "get_" + field)(), atol=1e-12
            )
        np.testing.assert_allclose(
            a.conf_int().get_ci(), b.conf_int().get_ci(), atol=1e-12
        )
        np.testing.assert_array_equal(
            a.conf_int().get_reject_null(), b.conf_int().get_reject_null()
        )


@pytest.mark.parametrize("cls", [OTExplainer, EOTExplainer, FlowExplainer])
def test_schema_rejected_before_prediction(data, cls):
    X, y = data
    exp = explainer(cls, predict, X, "resample")
    for bad in (
        X.iloc[:, ::-1],
        X.drop(columns="age"),
        X.assign(extra=0),
        X.rename(columns={"age": "year"}),
        X.rename(columns={"age": "size"}),
    ):
        with pytest.raises(ValueError, match="columns|features"):
            exp(bad)
    with pytest.raises(ValueError, match="index"):
        exp(X, y=y.iloc[::-1])
    with pytest.raises(ValueError, match="duplicate"):
        explainer(cls, predict, X.rename(columns={"age": "size"}), "normal")


def test_mixed_data_and_snapshots(data):
    X, y = data
    names = tuple(X)
    e = OTExplainer(predict, X.values, nsamples=3)
    r = e(X, y)
    before = r.conf_int().summary().as_text()
    X.columns = list("abc")
    assert e(X).feature_names == tuple(X)
    assert e(X.values).feature_names is None
    assert r.feature_names == names
    assert r.conf_int().summary().as_text() == before
    named = OTExplainer(predict, X, nsamples=3)
    X.columns = list(names)
    assert named(X.values).feature_names == tuple("abc")
    with pytest.raises(ValueError, match="columns"):
        named(X)


def test_dataframe_wrapper_and_model_schema(data):
    X, y = data

    def wrapped(frame):
        return frame["size"]

    assert OTExplainer(wrapped, X, model_input="dataframe")(X).n == len(X)
    clf = pipeline().fit(X, y)
    with pytest.raises(ValueError, match="order"):
        OTExplainer(clf.predict, X.iloc[:, ::-1])
    assert OTExplainer(clf.predict, X.values)(X).feature_names == tuple(X)
    with pytest.raises(ValueError, match="columns"):
        OTExplainer(clf.predict, X.values)(X.iloc[:, ::-1])


def test_named_groups(data):
    X, y = data
    r = OTExplainer(predict, X)(X, y)
    groups = pd.DataFrame({"first": [1, 1, 0], "second": [0, 1, 1]}, index=X.columns)
    for fn in (r.conf_int, lambda **kw: conf_int(X, **kw)):
        assert fn().names == list(X)
        assert fn(groups=groups).names == list(groups)
        # A membership frame is aligned by feature name, in any row order.
        np.testing.assert_array_equal(
            fn(groups=groups.iloc[::-1]).get_score(), fn(groups=groups).get_score())
        with pytest.raises(ValueError, match="missing \\['weight'\\], unknown \\['height'\\]"):
            fn(groups=groups.set_axis(["size", "age", "height"]))
    # Group members by feature name, the same groups as by position.
    by_name = {"first": ["size", "age"], "second": ["age", "weight"]}
    by_index = {"first": [0, 1], "second": [1, 2]}
    expected = r.conf_int(groups=by_index).get_score()
    np.testing.assert_array_equal(r.conf_int(groups=by_name).get_score(), expected)
    np.testing.assert_array_equal(r.conf_int(groups=groups).get_score(), expected)
    # Latent coordinates are not paired one to one with features: latent groups
    # use the latent labels Z0, Z1, ... or positions, not feature names.
    latent = groups.set_axis(["Z0", "Z1", "Z2"])
    by_label = {"first": ["Z0", "Z1"], "second": ["Z1", "Z2"]}
    expected_Z = r.conf_int(target="Z", groups=by_index).get_score()
    for g in (latent, latent.iloc[::-1], by_label, {"first": ["Z0", 1], "second": [1, "Z2"]},
              groups.reset_index(drop=True)):
        np.testing.assert_array_equal(r.conf_int(target="Z", groups=g).get_score(), expected_Z)
    with pytest.raises(ValueError, match=r"unknown names \['size', 'age'\]; the units are named Z0"):
        r.conf_int(target="Z", groups=by_name)
    with pytest.raises(ValueError, match="index must list the units"):
        r.conf_int(target="Z", groups=groups)
    # Results without feature names take only the default (positional) index.
    unnamed = OTExplainer(predict, X.values)(X.values, y.values)
    with pytest.raises(ValueError, match="no feature names; give it the default index"):
        unnamed.conf_int(groups=pd.Series(["g2", "g1", "g1"], index=["weight", "size", "age"]))
    with pytest.raises(ValueError, match="no feature names"):
        unnamed.conf_int(groups=groups)
    np.testing.assert_array_equal(
        unnamed.conf_int(groups=groups.reset_index(drop=True)).get_score(),
        unnamed.conf_int(groups=by_index).get_score())
    # Names of the latent coordinates supplied with the explainer.
    rl = OTExplainer(predict, X, latent_names=["u", "v", "w"])(X, y)
    assert rl.conf_int(target="Z").names == ["u", "v", "w"]
    assert list(rl.summary_frame(target="Z").index) == ["u", "v", "w"]
    assert OTExplainer(predict, X, latent_names=["u", "v", "w"]).diagnostics["latent_names"] == ("u", "v", "w")
    np.testing.assert_array_equal(
        rl.conf_int(target="Z", groups={"first": ["u", "v"], "second": ["v", "w"]}).get_score(),
        rl.conf_int(target="Z", groups=by_index).get_score())
    with pytest.raises(ValueError, match="unknown names"):
        rl.conf_int(target="Z", groups=by_label)
    with pytest.raises(ValueError, match="latent_names must have one entry"):
        OTExplainer(predict, X, latent_names=["u", "v"])
    with pytest.raises(ValueError, match="latent_names must be unique"):
        OTExplainer(predict, X, latent_names=["u", "u", "w"])
    # Label vectors: an array or a list in feature order, or a Series by name.
    labels = ["p", "p", "q"]
    expected = r.conf_int(groups=np.array(labels)).get_score()
    for vector in (labels, tuple(labels), pd.Series(labels, index=X.columns),
                   pd.Series(labels[::-1], index=X.columns[::-1]), pd.Series(labels)):
        assert r.conf_int(groups=vector).names == ["p", "q"]
        np.testing.assert_array_equal(r.conf_int(groups=vector).get_score(), expected)
    # Names and indices may be mixed within a group.
    np.testing.assert_array_equal(
        r.conf_int(groups={"a": ["size", 1]}).get_score(),
        r.conf_int(groups={"a": [0, 1]}).get_score())
    assert r.conf_int(groups={"a": "age"}).names == ["a"]
    with pytest.raises(ValueError, match="one label per feature"):
        r.conf_int(groups=["p", "q"])
    with pytest.raises(ValueError, match=r"unknown names \['height'\]; the units are named size, age, weight"):
        r.conf_int(groups={"a": ["size", "height"]})
    with pytest.raises(ValueError, match="duplicate"):
        r.conf_int(groups={"a": ["size", "size"]})
    with pytest.raises(ValueError, match="no feature names"):
        OTExplainer(predict, X.values)(X.values).conf_int(groups={"a": ["size"]})


def test_all_plots_have_labels(data):
    X, y = data
    e = OTExplainer(predict, X, nsamples=3)
    r = e(X, y)
    try:
        assert set(plots.correlation_heatmap(X, show=False)[2]) == set(X)
        assert set(plots.summary_bar(r, show=False)[2].feature) == set(X)
        assert set(
            plots.summary_bar(r, feature_names=list("ABC"), show=False)[2].feature
        ) == set("ABC")
        for fig, ax in (
            plots.summary_plot(r, X, show=False),
            plots.confidence_interval_plot(r.conf_int(), show=False),
            plots.waterfall_plot(r, X, row=0, show=False),
            plots.force_plot(0, r, show=False),
        ):
            labels = [
                t.get_text()
                for t in ax.get_yticklabels() + ax.get_xticklabels() + list(ax.texts)
            ]
            assert all(any(name in text for text in labels) for name in X)
        _, ax = plots.dependence_plot("size", r, X, show=False)
        assert "size" in ax.get_xlabel()
        _, axes = plots.diagnostics_plot(e.diagnostics, show=False)
        assert [t.get_text() for t in axes[1].get_xticklabels()] == ["Z0", "Z1", "Z2"]
        with pytest.raises(ValueError, match="order"):
            plots.summary_plot(r, X.iloc[:, ::-1], show=False)
    finally:
        plt.close("all")


def test_named_background_is_independent_of_frame_edits(data):
    X, _ = data
    e = OTExplainer(predict, X, nsamples=2)
    old = e.data.copy()
    X.iloc[0, 0] = 1e6
    np.testing.assert_array_equal(e.data, old)


def test_external_flow_without_diagnostics(data):
    pytest.importorskip("torch")
    X, y = data
    supplied = explainer(FlowExplainer, predict, X, "normal").flow_model
    e = FlowExplainer(
        predict,
        X,
        flow_model=supplied,
        nsamples=2,
        compute_diagnostics=False,
    )
    r = e(X.iloc[:5], y.iloc[:5])
    assert e.Z_full.shape == X.shape
    assert r.conf_int(averaging="scpi").names == list(X)


def test_nullable_and_integer_columns():
    X = pd.DataFrame({10: pd.Series([1, 3, 5], dtype="Int64"), 20: [True, False, True]})
    r = OTExplainer(predict, X, nsamples=3)(X)
    assert r.conf_int().names == [10, 20]
    X.iloc[1, 0] = pd.NA
    with pytest.raises(ValueError, match="NaN"):
        OTExplainer(predict, X)


def test_waterfall_row_by_position_or_label(data):
    X, y = data
    r = OTExplainer(predict, X, nsamples=3)(X, y)
    try:
        plots.waterfall_plot(r, X, row=2, show=False)
        # Integers are positions, as with iloc; the integer labels 100, ... are not.
        with pytest.raises(ValueError, match="integer position"):
            plots.waterfall_plot(r, X, row=int(X.index[2]), show=False)
        named = X.set_axis([f"id{i}" for i in range(len(X))])
        rn = OTExplainer(predict, named, nsamples=3)(named, y.set_axis(named.index))
        by_position = plots.waterfall_plot(rn, named, row=2, show=False)[1]
        by_label = plots.waterfall_plot(rn, named, row="id2", show=False)[1]
        assert [t.get_text() for t in by_position.get_yticklabels()] == [
            t.get_text() for t in by_label.get_yticklabels()]
        with pytest.raises(ValueError, match="label of the evaluation index"):
            plots.waterfall_plot(rn, named, row="nobody", show=False)
        with pytest.raises(ValueError, match="row must be an integer"):
            plots.waterfall_plot(np.asarray(r.get_ueifs_X()), row="id2", show=False)
        with pytest.raises(ValueError, match="row is required"):
            plots.waterfall_plot(rn, named, show=False)
    finally:
        plt.close("all")


def test_summary_bar_of_inference_results(data):
    X, y = data
    r = OTExplainer(predict, X, nsamples=3)(X, y)
    ci = r.conf_int()
    try:
        frame = plots.summary_bar(ci, show=False)[2]
        expected = plots.summary_bar(ci.get_score(), ci.get_se(), list(X), show=False)[2]
        assert frame.equals(expected)
        groups = r.conf_int(groups={"body": ["size", "weight"], "age": ["age"]})
        assert set(plots.summary_bar(groups, show=False)[2].feature) == {"body", "age"}
        unnamed = OTExplainer(predict, X.values, nsamples=3)(X.values).conf_int()
        assert plots.summary_bar(unnamed, show=False)[2].feature.str.startswith("Feature").all()
    finally:
        plt.close("all")


def test_integer_feature_names_in_groups():
    from fdfi.inference import normalize_groups

    names = (2, 0, 1)
    labels = ["big", "small", "mid"]
    # A named index in another order is aligned by name.
    g = pd.Series(labels, index=list(names))
    assert {k: list(v) for k, v in normalize_groups(g, 3, names).items()} == {
        "big": [0], "mid": [2], "small": [1]}
    # The index 0..d-1 could mean positions or these names: refused.
    with pytest.raises(ValueError, match="positions or names"):
        normalize_groups(g.sort_index(), 3, names)
    frame = pd.DataFrame({"a": [1, 0, 0], "b": [0, 1, 1]})
    with pytest.raises(ValueError, match="positions or names"):
        normalize_groups(frame, 3, names)
    # With names 0..d-1 in order, positions and names agree.
    assert list(normalize_groups(g.sort_index(), 3, (0, 1, 2))["small"]) == [0]
    # Dict integers are positions, as with DataFrame.iloc.
    assert list(normalize_groups({"g": [2]}, 3, names)["g"]) == [2]


def test_plots_keep_missing_feature_values():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(20, 3))
    features = pd.DataFrame(rng.normal(size=(20, 3)), columns=["a", "b", "c"])
    features.iloc[3, 1] = np.nan
    fig, _ = plots.summary_plot(values, features=features, show=False)
    plt.close(fig)
    fig, _ = plots.dependence_plot("b", values, features, show=False)
    plt.close(fig)
    features = pd.concat([features] * 3, ignore_index=True)  # 60 rows
    plt.close(plots.correlation_heatmap(features, show=False)[0])
    features = features.iloc[:20]
    values[0, 0] = np.nan
    fig, _ = plots.summary_plot(values, features=features, show=False)
    plt.close(fig)
    fig, _ = plots.waterfall_plot(values, features=features, row=1, show=False)
    plt.close(fig)
    with pytest.raises(ValueError, match="real numeric"):
        plots.summary_plot(values, features=features.astype(str), show=False)


def test_summary_of_constructed_results_with_minimal_settings():
    from fdfi.results import ConfIntResults

    data = {k: np.array([0.3, 0.0]) for k in ("score", "se", "ci_lower", "ci_upper",
                                              "pvalue", "zscore")}
    data["reject_null"] = np.array([True, False])
    settings = {"alpha": 0.05, "alternative": "greater", "multitest_method": None,
                "margin": 0.0, "margin_method": "fixed"}
    text = str(ConfIntResults(data, settings).summary())
    assert "Method:" not in text and "Significant units: 1 / 2" in text
    with pytest.raises(ValueError, match="margin_fraction"):
        ConfIntResults(data, {**settings, "margin_method": "relative"}).summary()


def test_zero_one_without_labels_is_refused():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))

    def proba(Z):
        return 1 / (1 + np.exp(-Z[:, 0]))

    explainer = OTExplainer(proba, X, nsamples=5, loss="zero_one")
    with pytest.raises(ValueError, match="needs the observed labels y"):
        explainer(X[:20])
    y = (X[:20, 0] > 0).astype(int)
    assert explainer(X[:20], y=y).get_phi_X().shape == (3,)


def test_force_plot_selects_a_row():
    rng = np.random.default_rng(0)
    values = pd.DataFrame(rng.normal(size=(10, 3)), columns=["a", "b", "c"],
                          index=[f"r{i}" for i in range(10)])
    features = pd.DataFrame(rng.normal(size=(10, 3)), columns=["a", "b", "c"],
                            index=values.index)

    def widths(ax):
        return sorted(round(abs(p.get_width()), 6) for p in ax.patches)

    fig, ax = plots.force_plot(0.0, values, features=features, row="r5", show=False)
    assert widths(ax) == sorted(np.round(np.abs(values.loc["r5"].to_numpy()), 6))
    plt.close(fig)
    fig, ax = plots.force_plot(0.0, values, features=features.iloc[5], row=5, show=False)
    assert widths(ax) == sorted(np.round(np.abs(values.iloc[5].to_numpy()), 6))
    plt.close(fig)
    # Without row and features, the contributions are averaged.
    fig, ax = plots.force_plot(0.0, values, show=False)
    assert widths(ax) == sorted(np.round(np.abs(values.mean().to_numpy()), 6))
    plt.close(fig)
    with pytest.raises(ValueError, match="row is required"):
        plots.force_plot(0.0, values, features=features.iloc[5], show=False)
    with pytest.raises(ValueError, match="row selects"):
        plots.force_plot(0.0, values.iloc[0], row=0, show=False)
    with pytest.raises(ValueError, match="row selects"):
        plots.waterfall_plot(values.iloc[0], row=0, show=False)


@pytest.mark.parametrize("as_frame", [False, True])
def test_background_is_a_copy(data, as_frame):
    X, _ = data
    background = X.copy() if as_frame else X.to_numpy(copy=True)
    explainer = OTExplainer(predict, background, compute_diagnostics=False)
    background *= 10
    np.testing.assert_array_equal(explainer.data, X.to_numpy())


def test_refit_flow_keeps_the_features(data):
    pytest.importorskip("torchdiffeq")
    X, _ = data
    explainer = FlowExplainer(
        predict, X, fit_flow=False, compute_diagnostics=False, nsamples=2,
        device="cpu", verbose=False, latent_names=["u", "v", "w"],
    )
    explainer.fit_flow(X.to_numpy(), num_steps=1)
    assert explainer.feature_names == tuple(X)
    with pytest.raises(ValueError, match="names and order"):
        explainer(X.iloc[:, ::-1])
    flow = explainer.flow_model
    with pytest.raises(ValueError, match="names and order"):
        explainer.fit_flow(X.iloc[:, ::-1], num_steps=1)
    with pytest.raises(ValueError, match="3 features"):
        explainer.fit_flow(X.to_numpy()[:, :2], num_steps=1)
    # A refused refit leaves the explainer as it was.
    assert explainer.flow_model is flow and explainer.data.shape == X.shape


def test_missing_label_among_strings():
    from fdfi.inference import normalize_groups

    for missing in (np.nan, None, pd.NA):
        with pytest.raises(ValueError, match="missing labels"):
            normalize_groups(["a", "a", missing, "b"], 4)


def test_diagnose_checks_columns(data):
    X, _ = data
    explainer = OTExplainer(predict, X)
    expected = explainer.diagnose(X_orig=X)["distribution_fidelity_mmd"]
    assert explainer.diagnostics["distribution_fidelity_mmd"] == expected
    with pytest.raises(ValueError, match="X_orig columns must match"):
        explainer.diagnose(X_orig=X.iloc[:, ::-1])


@pytest.mark.parametrize("cls", [OTExplainer, EOTExplainer])
def test_permutation_needs_two_rows(data, cls):
    X, _ = data
    explainer = cls(predict, X, nsamples=2, sampling_method="permutation")
    with pytest.raises(ValueError, match="at least 2"):
        explainer(X.iloc[:1])
    assert explainer(X.iloc[:2]).get_ueifs_X().shape == (2, 3)


def test_condperm_needs_more_rows_than_features(data):
    pytest.importorskip("torchdiffeq")
    from sklearn.linear_model import Ridge

    X, _ = data
    kw = dict(num_steps=1, nsamples=2, sampling_method="condperm", device="cpu",
              compute_diagnostics=False, verbose=False)
    explainer = FlowExplainer(predict, X, **kw)
    with pytest.raises(ValueError, match="3 rows for 3 features"):
        explainer(X.iloc[:3])
    assert np.abs(explainer(X.iloc[:4]).get_ueifs_Z()).sum() > 0
    ridge = FlowExplainer(predict, X, flow_model=explainer.flow_model,
                          permuter=Ridge(), **kw)
    assert np.abs(ridge(X.iloc[:3]).get_ueifs_Z()).sum() > 0
    with pytest.raises(ValueError, match="1 rows for 3 features"):
        ridge(X.iloc[:1])


def test_failed_flow_training_leaves_no_untrained_flow(data):
    pytest.importorskip("torchdiffeq")
    X, _ = data
    explainer = FlowExplainer(
        predict, X, fit_flow=False, compute_diagnostics=False, nsamples=2,
        device="cpu", verbose=False,
    )
    with pytest.raises(ValueError, match="batch_size"):
        explainer.fit_flow(num_steps=1, batch_size=0)
    assert explainer.flow_model is None and "not fitted" in repr(explainer)
    with pytest.raises(ValueError, match="fit_flow"):
        explainer(X)
    explainer.fit_flow(num_steps=1)
    trained = explainer.flow_model
    with pytest.raises(ValueError, match="batch_size"):
        explainer.fit_flow(num_steps=1, batch_size=0)
    assert explainer.flow_model is trained
