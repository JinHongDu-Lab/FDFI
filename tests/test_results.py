"""Tests for result classes, printing methods and summary() output."""

import numpy as np
import pytest

from fdfi.explainers import EOTExplainer, Explainer, OTExplainer
from fdfi.results import ConfIntResults, ExplanationResults


def _model(X):
    return X[:, 0] + 2.0 * X[:, 1]


@pytest.fixture
def fitted_ot():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((150, 5))
    explainer = OTExplainer(_model, data=X[:100], nsamples=10)
    results = explainer(X[100:])
    return explainer, results


class TestExplanationResults:
    def test_plain_class_and_getters(self, fitted_ot):
        _, results = fitted_ot
        assert isinstance(results, ExplanationResults)
        assert not isinstance(results, dict)
        with pytest.raises(TypeError):
            results["phi_X"]
        with pytest.raises(AttributeError):
            results.phi_X

    def test_methods(self, fitted_ot):
        _, results = fitted_ot
        assert results.n == 50
        assert results.n_features == 5

    def test_summary_frame(self, fitted_ot):
        pytest.importorskip("pandas")
        _, results = fitted_ot
        df = results.summary_frame(feature_names=list("abcde"), sort=True)
        assert list(df.columns) == ["estimate", "se", "std"]
        assert df.shape == (5, 3)
        assert df.index[0] == "b"

    def test_repr(self, fitted_ot):
        _, results = fitted_ot
        text = repr(results)
        assert "ExplanationResults" in text and "OTExplainer" in text
        assert "Getters:" in text
        assert "Fields:" not in text
        for field in ("phi_X", "phi_Z", "se_X", "se_Z", "std_X", "std_Z"):
            assert f"get_{field}()" in text
        assert "get_phi_X_scpi()" not in text
        assert str(results) == text

    def test_missing_attribute(self, fitted_ot):
        _, results = fitted_ot
        with pytest.raises(AttributeError):
            results.not_a_key

    def test_all_explainers_return_results_class(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((120, 4))
        eot = EOTExplainer(_model, data=X[:80], nsamples=10)
        assert isinstance(eot(X[80:]), ExplanationResults)


class TestConfIntResults:
    def test_plain_class_and_getters(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int(alpha=0.05)
        assert isinstance(ci, ConfIntResults)
        assert not isinstance(ci, dict)
        with pytest.raises(TypeError):
            ci["score"]
        with pytest.raises(AttributeError):
            ci.score

    def test_getters_match_inference_table(self, fitted_ot):
        pytest.importorskip("pandas")
        _, results = fitted_ot
        ci = results.conf_int(multitest_method="bonferroni")
        frame = ci.summary_frame()
        for field in ("score", "se", "zscore", "pvalue", "pvalue_adj",
                      "reject_null", "ranking"):
            column = "estimate" if field == "score" else field
            np.testing.assert_array_equal(getattr(ci, f"get_{field}")(), frame[column])
        lower, upper = ci.get_ci()
        assert lower is ci.get_ci_lower()
        assert upper is ci.get_ci_upper()
        np.testing.assert_array_equal(lower, frame["ci_lower"])
        np.testing.assert_array_equal(upper, frame["ci_upper"])

    def test_settings(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int()
        assert ci.get_pvalue_adj() is None
        phi = results.get_phi_X()
        # The default margin is 1% of the total importance, without a floor.
        assert ci.settings == {
            "explainer": "OTExplainer", "averaging": "cpi", "target": "X",
            "alpha": 0.05, "alternative": "two-sided", "multitest_method": None,
            "margin": pytest.approx(0.01 * phi[phi >= 0].sum()),
            "margin_method": "relative", "margin_quantile": 0.95,
            "margin_fraction": 0.01, "var_floor_method": "none",
            "var_floor_c": 0.1, "var_floor_quantile": 0.95, "threshold_null": None,
        }
        assert results.conf_int(margin_fraction=0.05).settings["margin_fraction"] == 0.05
        kwargs = dict(alpha=0.1, target="Z", alternative="greater",
                      multitest_method="holm", margin=0.01, margin_method="fixed",
                      margin_quantile=0.9, var_floor_method="fixed",
                      var_floor_c=0.2, var_floor_quantile=0.8)
        ci = results.conf_int(**kwargs)
        for key, value in kwargs.items():
            assert ci.settings[key] == value
        assert ci.settings["margin_fraction"] is None

    def test_settings_record_threshold_null_for_groups(self, fitted_ot):
        from ._helpers import conf_int

        _, results = fitted_ot
        groups = {"a": [0, 1], "b": [2]}
        for call in (results.conf_int,
                     lambda **kw: conf_int(results.get_ueifs_X(), **kw)):
            assert call(groups=groups).settings["threshold_null"] is True
            ci = call(groups=groups, threshold_null=False)
            assert ci.settings["threshold_null"] is False
            assert call(threshold_null=False).settings["threshold_null"] is None

    def test_significant_and_frame(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int(alpha=0.05)
        expected = list(np.flatnonzero(ci.get_reject_null()))
        assert ci.significant() == expected
        pytest.importorskip("pandas")
        df = ci.summary_frame()
        assert df.shape[0] == 5
        assert "ci_lower" in df.columns and "pvalue" in df.columns

    def test_groups_and_multitest(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int(groups={"signal": [0, 1], "noise": [2, 3, 4]},
                              multitest_method="bonferroni")
        assert ci.names == ["signal", "noise"]
        assert "bonferroni" in repr(ci)
        assert "get_pvalue_adj()" in repr(ci)

    def test_repr(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int(alpha=0.05)
        text = repr(ci)
        assert text.startswith("ConfIntResults")
        for field in ("score", "se", "ci", "pvalue", "zscore", "ranking",
                      "reject_null"):
            assert f"get_{field}()" in text
        assert "get_pvalue_adj()" not in text
        assert str(ci) == repr(ci)


class TestExplainerRepr:
    def test_repr_informative(self, fitted_ot):
        explainer, _ = fitted_ot
        text = repr(explainer)
        assert "object at 0x" not in text
        assert text.startswith("OTExplainer")
        assert "100 samples x 5 features" in text
        assert "computed on 50 samples" in text
        assert str(explainer) == text

    def test_repr_before_call_and_without_data(self):
        rng = np.random.default_rng(2)
        explainer = OTExplainer(_model, data=rng.standard_normal((60, 3)), nsamples=5)
        assert "not yet applied" in repr(explainer)
        bare = Explainer(_model)
        assert "Background data: none" in repr(bare)

class TestInferenceOnResults:
    """Inference is a method of the results of each call."""

    def test_earlier_results_unchanged_by_later_call(self):
        rng = np.random.default_rng(7)
        X = rng.standard_normal((150, 5))
        explainer = OTExplainer(_model, data=X, nsamples=10, random_state=0)
        r1 = explainer(X[:80])
        before = r1.conf_int(alpha=0.1, alternative="greater")
        groups_before = r1.conf_int(groups={"signal": [0, 1], "noise": [2, 3, 4]})
        summary_before = r1.conf_int().summary().as_text()
        r2 = explainer(2 * X[80:])
        after = r1.conf_int(alpha=0.1, alternative="greater")
        for field in ("score", "se", "ci", "pvalue", "reject_null"):
            np.testing.assert_array_equal(getattr(after, f"get_{field}")(),
                                          getattr(before, f"get_{field}")())
        np.testing.assert_array_equal(
            r1.conf_int(groups={"signal": [0, 1], "noise": [2, 3, 4]}).get_score(),
            groups_before.get_score(),
        )
        assert r1.conf_int().summary().as_text() == summary_before
        assert not np.array_equal(r2.conf_int().get_score(), after.get_score())

    def test_settings_can_change_between_calls(self, fitted_ot):
        _, results = fitted_ot
        ci_05 = results.conf_int(alpha=0.05)
        ci_01 = results.conf_int(alpha=0.01)
        np.testing.assert_array_equal(ci_05.get_score(), ci_01.get_score())
        assert np.all(ci_01.get_ci_lower() < ci_05.get_ci_lower())
        assert ci_05.settings["alpha"] == 0.05 and ci_01.settings["alpha"] == 0.01
        z = results.conf_int(target="Z", margin_method="fixed", margin=0.1)
        np.testing.assert_array_equal(z.get_score(), results.get_phi_Z())
        assert z.settings["margin"] == 0.1

    def test_results_hold_pseudo_outcomes(self, fitted_ot):
        explainer, results = fitted_ot
        ueifs = results.get_ueifs_X()
        assert ueifs.shape == (results.n, results.n_features)
        assert not ueifs.flags.writeable
        np.testing.assert_allclose(ueifs.mean(axis=0), results.get_phi_X())
        np.testing.assert_allclose(results.get_ueifs_Z().mean(axis=0),
                                   results.get_phi_Z())
        assert "get_ueifs_X()" in repr(results)
        assert ".conf_int() for inference" in repr(results)

    def test_averaging_of_results(self, fitted_ot):
        _, results = fitted_ot
        assert results.averagings == ("cpi", "scpi")
        assert results.conf_int().settings["averaging"] == "cpi"
        ci = results.conf_int(averaging="scpi", margin_method="fixed",
                              var_floor_method="none")
        assert ci.settings["averaging"] == "scpi"
        np.testing.assert_array_equal(ci.get_score(), results.get_phi_X("scpi"))
        np.testing.assert_array_equal(ci.get_se(), results.get_se_X("scpi"))
        with pytest.raises(ValueError, match="averaging"):
            results.conf_int(averaging="both")

    def test_explainer_keeps_no_inference_or_results(self, fitted_ot):
        explainer, _ = fitted_ot
        for name in ("conf_int", "summary", "group_importance", "ueifs_X",
                     "ueifs_Z", "_last_results"):
            assert not hasattr(explainer, name)


class TestSummaryOutput:
    """ci.summary() displays the inference results, as statsmodels does."""

    def test_summary_returns_object_and_prints_nothing(self, fitted_ot, capsys):
        from fdfi import FeatureImportanceSummary

        _, results = fitted_ot
        s = results.conf_int(alpha=0.05).summary()
        assert s is not None
        assert isinstance(s, FeatureImportanceSummary)
        assert capsys.readouterr().out == ""

    def test_print_shows_table_once(self, fitted_ot, capsys):
        _, results = fitted_ot
        s = results.conf_int(alpha=0.05).summary()
        print(s)
        printed = capsys.readouterr().out
        assert printed.count("Feature Importance Results") == 1
        assert str(s) == s.as_text()
        text = repr(s)
        assert text.startswith("<class 'fdfi.results.FeatureImportanceSummary'>")
        assert s.as_text() in text

    def test_table_shows_the_results(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int(alpha=0.1, alternative="greater",
                              multitest_method="holm")
        text = ci.summary().as_text()
        for line in ("Method: OTExplainer (CPI)", "Number of units: 5",
                     "Significance level: 0.1", "Alternative: greater",
                     "Multiple testing: holm", "H0: phi <= m, m = 0",
                     f"Significant units: {len(ci.significant())} / 5"):
            assert line in text
        for values in (ci.get_score(), ci.get_se(), ci.get_ci_lower(),
                       ci.get_pvalue_adj()):
            for value in values:
                assert f"{value:.4f}" in text

    def test_summary_gives_settings_and_table(self, fitted_ot):
        pd = pytest.importorskip("pandas")
        _, results = fitted_ot
        for kwargs in ({}, {"target": "Z", "multitest_method": "holm"},
                       {"groups": {"a": [0, 1], "b": [2]}}):
            ci = results.conf_int(alternative="greater", **kwargs)
            s = ci.summary()
            assert s.settings == ci.settings
            pd.testing.assert_frame_equal(s.table, ci.summary_frame())
            s.settings["alpha"] = 0.5           # a copy
            assert ci.settings["alpha"] == 0.05

    def test_summary_of_contributions_from_outside_an_explainer(self, fitted_ot):
        from ._helpers import conf_int

        _, results = fitted_ot
        text = conf_int(results.get_ueifs_X()).summary().as_text()
        assert "Method:" not in text and "Number of units: 5" in text

    def test_exports(self, fitted_ot):
        _, results = fitted_ot
        s = results.conf_int(
            alternative="greater", groups={"a_b": [0, 1], "c": [2]}).summary()
        latex = s.as_latex()
        assert latex.startswith("\\begin{table}") and "\\toprule" in latex
        assert "a\\_b" in latex and "$\\infty$" in latex
        from fdfi.results import _latex_escape
        assert _latex_escape("a\\b{c}~") == r"a\textbackslash{}b\{c\}\textasciitilde{}"
        assert _latex_escape("[0, 1)|<2>*") == (
            r"{[}0, 1)\textbar{}\textless{}2\textgreater{}{*}")
        assert "phi <= m" not in results.conf_int().summary().as_latex()
        html = s.as_html()
        assert "<table>" in html and s._repr_html_() == html

    def test_exports_show_nan_as_nan(self):
        from fdfi.inference import wald_inference

        finite = wald_inference(np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.1, 0.1]),
                                n=100, margin_method="fixed", var_floor_method="fixed")
        data = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                for k, v in finite._data.items()}
        for key in ("score", "se", "ci_lower", "ci_upper"):
            data[key] = data[key].astype(float)
            data[key][1] = np.nan
        s = ConfIntResults(data, dict(finite.settings)).summary()
        assert "nan" in s.as_text()
        assert "NaN" in s.as_latex() and "infty" not in s.as_latex().split("\\midrule")[2]
        row = [line for line in s.as_html().splitlines() if "<th>1</th>" in line]
        assert row and "-inf" not in row[0] and "nan" in row[0]

    def test_text_works_without_pandas(self, fitted_ot, monkeypatch):
        import sys

        _, results = fitted_ot
        s = results.conf_int().summary()
        monkeypatch.setitem(sys.modules, "pandas", None)
        assert "Feature Importance Results" in s.as_text()
        s.as_latex(), s.as_html()


class TestResultEdgeCases:
    def test_lazy_pandas_error(self, fitted_ot, monkeypatch):
        import sys

        explainer, results = fitted_ot
        ci = results.conf_int()
        monkeypatch.setitem(sys.modules, "pandas", None)
        for result in (results, ci):
            with pytest.raises(ImportError, match="pip install pandas"):
                result.summary_frame()
        assert isinstance(ci.significant(), list)

    def test_frames_validate_names_and_target(self, fitted_ot):
        pytest.importorskip("pandas")
        explainer, results = fitted_ot
        ci = results.conf_int(target="Z")
        for result in (results, ci):
            with pytest.raises(ValueError, match="feature_names"):
                result.summary_frame(feature_names=["only_one"])
        with pytest.raises(ValueError, match="target"):
            results.summary_frame(target="W")
        frame = results.summary_frame(target="Z")
        np.testing.assert_array_equal(frame["estimate"], results.get_phi_Z())
        np.testing.assert_array_equal(frame["se"], results.get_se_Z())
        assert frame.index.name == "feature"

    def test_group_names_and_adjusted_pvalues_in_frame(self, fitted_ot):
        pytest.importorskip("pandas")
        _, results = fitted_ot
        ci = results.conf_int(
            groups={"signal": [0, 1], "noise": [2, 3, 4]},
            multitest_method="bonferroni",
        )
        frame = ci.summary_frame()
        assert frame.index.name == "group"
        assert list(frame.index) == ["signal", "noise"]
        assert ci.significant() == list(frame.index[frame["reject_null"]])
        np.testing.assert_array_equal(frame["pvalue_adj"], ci.get_pvalue_adj())
        assert list(ci.summary_frame(feature_names=["A", "B"]).index) == ["A", "B"]

    def test_getters_return_read_only_arrays(self, fitted_ot):
        _, results = fitted_ot
        for key in ("phi_X", "se_X", "std_X", "phi_Z", "se_Z", "std_Z",
                    "ueifs_X", "ueifs_Z"):
            got = getattr(results, f"get_{key}")()
            assert isinstance(got, np.ndarray) and not got.flags.writeable
            with pytest.raises(AttributeError):
                getattr(results, key)
        assert "get_phi_X" in dir(results)
        assert "phi_X" not in dir(results)

    def test_constructor_copies_mapping_and_arrays(self):
        values = np.array([1.0, 2.0])
        for cls, field in ((ExplanationResults, "phi_X"), (ConfIntResults, "score")):
            data = {field: values}
            result = cls(data)
            data.clear()
            got = getattr(result, f"get_{field}")()
            np.testing.assert_array_equal(got, values)
            assert got is not values and not got.flags.writeable
            with pytest.raises(AttributeError):
                result.keys()
            with pytest.raises(TypeError):
                iter(result)

    def test_missing_explanation_field(self, fitted_ot):
        with pytest.raises(KeyError, match="se_X"):
            ExplanationResults({"phi_X": np.ones(2)}).get_se_X()

    @pytest.mark.parametrize("cls", [ExplanationResults, ConfIntResults])
    def test_repr_survives_missing_and_malformed_fields(self, cls):
        for result in (cls({}), cls.__new__(cls), cls({"phi_X": None})):
            assert repr(result).startswith(cls.__name__)
            assert str(result) == repr(result)

    @pytest.mark.parametrize("cls, field", [
        (ExplanationResults, "phi_X"), (ConfIntResults, "score"),
    ])
    def test_partial_result_repr_lists_available_getters(self, cls, field):
        result = cls({field: None, "unknown": None})
        assert f"get_{field}()" in repr(result)
        assert "get_unknown()" not in repr(result)

    def test_str_dispatches_to_subclass_repr(self):
        class CustomExplainer(Explainer):
            def __repr__(self):
                return "custom explainer"

        class CustomResults(ExplanationResults):
            def __repr__(self):
                return "custom results"

        assert str(CustomExplainer(_model)) == "custom explainer"
        assert str(CustomResults({})) == "custom results"

    @pytest.mark.parametrize("cls", [Explainer, OTExplainer, EOTExplainer])
    def test_explainer_repr_before_initialization(self, cls):
        obj = cls.__new__(cls)
        assert repr(obj).startswith(cls.__name__)
        assert str(obj) == repr(obj)

    def test_flow_result_preserves_extra_fields(self):
        pytest.importorskip("torch")
        from fdfi.explainers import FlowExplainer

        rng = np.random.default_rng(4)
        explainer = FlowExplainer(
            _model, rng.standard_normal((30, 3)),
            nsamples=3, num_steps=5, compute_diagnostics=False,
        )
        X_test = rng.standard_normal((5, 3))
        results = explainer(X_test)
        assert isinstance(results, ExplanationResults)
        assert results.n == 5 and results.explainer_name == "FlowExplainer"
        assert "Flow model: fitted" in repr(explainer)
        assert results.averagings == ("cpi", "scpi")
        text = repr(results)
        assert "CPI and SCPI" in text and "get_phi_X()" in text
        assert "averaging='scpi'" in text
        for field in ("phi", "se", "std", "ueifs"):
            for space in ("X", "Z"):
                getter = getattr(results, f"get_{field}_{space}")
                cpi, scpi = getter(), getter(averaging="scpi")
                assert cpi.shape == scpi.shape and not cpi.flags.writeable
                np.testing.assert_array_equal(cpi, getter("cpi"))
        assert not np.array_equal(results.get_phi_X(), results.get_phi_X("scpi"))
        for averaging in ("cpi", "scpi"):
            for kwargs in ({"alpha": 0.1, "target": "Z"},
                           {"groups": {"a": [0, 1], "b": [2]}}):
                ci = results.conf_int(averaging=averaging, **kwargs)
                expected = ExplanationResults.from_contributions(
                    results.get_ueifs_Z(averaging) if "target" in kwargs
                    else results.get_ueifs_X(averaging)
                ).conf_int(**{k: v for k, v in kwargs.items() if k != "target"})
                assert ci.settings["averaging"] == averaging
                assert averaging.upper() in repr(ci)
                np.testing.assert_allclose(ci.get_score(), expected.get_score())
                np.testing.assert_allclose(ci.get_pvalue(), expected.get_pvalue())
                assert (f"Method: FlowExplainer ({averaging.upper()})"
                        in ci.summary().as_text())
        unfitted = FlowExplainer(_model, explainer.data, fit_flow=False)
        assert "not fitted (call fit_flow())" in repr(unfitted)
        assert repr(FlowExplainer.__new__(FlowExplainer)).startswith("FlowExplainer")


class TestFlowMatchingModelRepr:
    def test_configuration_and_training_status(self):
        torch = pytest.importorskip("torch")
        pytest.importorskip("torchdiffeq")
        from fdfi.models import FlowMatchingModel

        model = FlowMatchingModel(
            np.zeros((8, 3)), dim=3, hidden_dim=8, time_embed_dim=4,
            num_blocks=2, sigma_min=0.02, device=torch.device("cpu"),
        )
        text = repr(model)
        for setting in ("FlowMatchingModel", "dim=3", "hidden_dim=8",
                        "time_embed_dim=4", "num_blocks=2", "sigma_min=0.02",
                        "device=cpu", "trained=False"):
            assert setting in text
        assert str(model) == text

        # Evaluation mode and a fit with no optimizer steps do not train a model.
        model.model.eval()
        model.fit(num_steps=0, verbose=False)
        assert "trained=False" in repr(model)
        model.fit(num_steps=1, batch_size=4, verbose=False)
        assert "trained=True" in repr(model)
        model.model.eval()
        assert "trained=True" in str(model)


def test_summary_of_hand_built_conf_int_results():
    """A ConfIntResults built directly from the public fields still prints."""
    from ._helpers import conf_int

    ci = conf_int(np.random.default_rng(0).normal(1.0, 0.5, size=(50, 3)))
    own = ConfIntResults(
        {k: v for k, v in ci._data.items() if k != "margin_units"},
        settings=ci.settings,
    )
    assert "Std Err" in own.summary().as_text()
    # Without the settings of conf_int(), summary() and the plot explain why.
    bare = ConfIntResults(dict(ci._data))
    assert repr(bare).startswith("ConfIntResults")
    with pytest.raises(ValueError, match="alpha, alternative, multitest_method, margin, margin_method are missing"):
        bare.summary()
    from fdfi.plots import confidence_interval_plot
    with pytest.raises(ValueError, match="alternative, margin are missing"):
        confidence_interval_plot(bare, show=False)
