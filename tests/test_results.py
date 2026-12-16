"""Tests for result classes, printing methods and summary() output (JSS revision)."""

import numpy as np
import pytest

from fdfi.explainers import Crossfitting, EOTExplainer, Explainer, OTExplainer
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
        np.testing.assert_array_equal(results.importance("Z"), results.get_phi_Z())
        top = results.top_features(2)
        assert set(top) == {0, 1}
        with pytest.raises(ValueError):
            results.importance("W")

    def test_to_frame(self, fitted_ot):
        pytest.importorskip("pandas")
        _, results = fitted_ot
        df = results.to_frame(feature_names=list("abcde"), sort=True)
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
        cf = Crossfitting(_model, X, explainer_class=OTExplainer, cv=3,
                          nsamples=10, random_state=0)
        assert isinstance(cf(), ExplanationResults)
        assert isinstance(cf(X[:20]), ExplanationResults)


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
        frame = ci.to_frame()
        for field in ("score", "se", "ci_lower", "ci_upper", "zscore",
                      "pvalue", "pvalue_adj", "reject_null", "ranking"):
            column = "estimate" if field == "score" else field
            np.testing.assert_array_equal(getattr(ci, f"get_{field}")(), frame[column])
        lower, upper = ci.get_ci()
        assert lower is ci.get_ci_lower()
        assert upper is ci.get_ci_upper()
        assert ci.get_multitest_method() == "bonferroni"
        assert ci.get_alternative() == "two-sided"
        assert isinstance(ci.get_margin(), float)
        # Five features: the automatic rule fixes the margin at 0.
        assert ci.get_margin_method() == "fixed"
        np.testing.assert_array_equal(frame["margin"], ci.get_margin())

    def test_optional_fields(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int()
        assert ci.get_groups() is None
        assert ci.get_pvalue_adj() is None
        assert ci.get_multitest_method() is None

    def test_significant_and_frame(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int(alpha=0.05)
        expected = list(np.flatnonzero(ci.get_reject_null()))
        assert ci.significant() == expected
        pytest.importorskip("pandas")
        df = ci.to_frame()
        assert df.shape[0] == 5
        assert "ci_lower" in df.columns and "pvalue" in df.columns

    def test_groups_and_multitest(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int(groups={"signal": [0, 1], "noise": [2, 3, 4]},
                              multitest_method="bonferroni")
        assert ci.names == ["signal", "noise"]
        assert "bonferroni" in repr(ci)
        assert "get_groups()" in repr(ci)
        assert "get_pvalue_adj()" in repr(ci)
        assert "get_multitest_method()" in repr(ci)

    def test_repr(self, fitted_ot):
        _, results = fitted_ot
        ci = results.conf_int(alpha=0.05)
        text = repr(ci)
        assert text.startswith("ConfIntResults")
        for field in ("score", "se", "ci", "ci_lower", "ci_upper", "pvalue",
                      "zscore", "ranking", "reject_null", "margin",
                      "margin_method", "alternative"):
            assert f"get_{field}()" in text
        assert "get_groups()" not in text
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

    def test_crossfitting_repr(self):
        rng = np.random.default_rng(3)
        cf = Crossfitting(_model, rng.standard_normal((60, 4)),
                          explainer_class=OTExplainer, cv=3, nsamples=5)
        text = repr(cf)
        assert text.startswith("Crossfitting")
        assert "OTExplainer on 3 folds" in text


class TestInferenceOnResults:
    """Inference is a method of the results of each call (editor's comment)."""

    def test_earlier_results_unchanged_by_later_call(self):
        rng = np.random.default_rng(7)
        X = rng.standard_normal((150, 5))
        explainer = OTExplainer(_model, data=X, nsamples=10, random_state=0)
        r1 = explainer(X[:80])
        before = r1.conf_int(alpha=0.1, alternative="greater")
        groups_before = r1.conf_int(groups={"signal": [0, 1], "noise": [2, 3, 4]})
        summary_before = r1.summary().as_text()
        r2 = explainer(2 * X[80:])
        after = r1.conf_int(alpha=0.1, alternative="greater")
        for field in ("score", "se", "ci_lower", "pvalue", "reject_null"):
            np.testing.assert_array_equal(getattr(after, f"get_{field}")(),
                                          getattr(before, f"get_{field}")())
        np.testing.assert_array_equal(
            r1.conf_int(groups={"signal": [0, 1], "noise": [2, 3, 4]}).get_score(),
            groups_before.get_score(),
        )
        assert r1.summary().as_text() == summary_before
        assert not np.array_equal(r2.conf_int().get_score(), after.get_score())

    def test_settings_can_change_between_calls(self, fitted_ot):
        _, results = fitted_ot
        ci_05 = results.conf_int(alpha=0.05)
        ci_01 = results.conf_int(alpha=0.01)
        np.testing.assert_array_equal(ci_05.get_score(), ci_01.get_score())
        assert np.all(ci_01.get_ci_lower() < ci_05.get_ci_lower())
        assert ci_05.alpha == 0.05 and ci_01.alpha == 0.01
        z = results.conf_int(target="Z", margin_method="fixed", margin=0.1)
        np.testing.assert_array_equal(z.get_score(), results.get_phi_Z())
        assert z.get_margin() == 0.1
        assert results.summary(alpha=0.01).settings["alpha"] == 0.01

    def test_results_hold_pseudo_outcomes(self, fitted_ot):
        explainer, results = fitted_ot
        ueifs = results.get_ueifs_X()
        assert ueifs.shape == (results.n, results.n_features)
        assert not ueifs.flags.writeable
        np.testing.assert_allclose(ueifs.mean(axis=0), results.get_phi_X())
        np.testing.assert_allclose(results.get_ueifs_Z().mean(axis=0),
                                   results.get_phi_Z())
        assert "get_ueifs_X()" in repr(results)
        assert ".conf_int() or .summary() for inference" in repr(results)

    def test_method_of_single_method_results(self, fitted_ot):
        _, results = fitted_ot
        assert results.method == "cpi"
        np.testing.assert_array_equal(results.conf_int(method="cpi").get_score(),
                                      results.conf_int().get_score())
        with pytest.raises(ValueError, match="hold CPI only, not SCPI"):
            results.conf_int(method="scpi")
        with pytest.raises(ValueError, match="method must be 'cpi' or 'scpi'"):
            results.conf_int(method="loco")
        rng = np.random.default_rng(3)
        scpi = OTExplainer(_model, data=rng.standard_normal((60, 5)),
                           method="scpi", nsamples=5)
        r = scpi(rng.standard_normal((30, 5)))
        assert r.method == "scpi" and r.conf_int().method == "scpi"
        with pytest.raises(ValueError, match="hold SCPI only, not CPI"):
            r.conf_int(method="cpi")

    def test_explainer_keeps_no_inference_or_results(self, fitted_ot):
        explainer, _ = fitted_ot
        for name in ("conf_int", "summary", "group_importance", "ueifs_X",
                     "ueifs_Z", "_last_results"):
            assert not hasattr(explainer, name)


class TestSummaryOutput:
    """summary() returns a FeatureImportanceSummary, as statsmodels does."""

    def test_summary_returns_object_and_prints_nothing(self, fitted_ot, capsys):
        from fdfi import FeatureImportanceSummary

        _, results = fitted_ot
        s = results.summary(alpha=0.05)
        assert s is not None
        assert isinstance(s, FeatureImportanceSummary)
        assert capsys.readouterr().out == ""

    def test_print_shows_table_once(self, fitted_ot, capsys):
        _, results = fitted_ot
        s = results.summary(alpha=0.05)
        print(s)
        printed = capsys.readouterr().out
        assert printed.count("Feature Importance Results") == 1
        assert str(s) == s.as_text()
        text = repr(s)
        assert text.startswith("<class 'fdfi.results.FeatureImportanceSummary'>")
        assert s.as_text() in text

    def test_settings_match_conf_int(self, fitted_ot):
        _, results = fitted_ot
        kwargs = dict(alpha=0.1, alternative="greater", margin_method="fixed",
                      margin=0.01, var_floor_method="fixed", var_floor_c=0.2,
                      multitest_method="holm")
        s = results.summary(**kwargs)
        ci = results.conf_int(**kwargs)
        for key, expected in kwargs.items():
            assert s.settings[key] == expected
        assert s.settings["margin_rule"] == "fixed"
        assert s.settings["explainer"] == "OTExplainer"
        assert s.settings["method"] == "cpi"
        assert "Method: OTExplainer (CPI)" in s.as_text()
        assert s.settings["n_units"] == len(ci.get_score())
        assert s.settings["n_significant"] == int(ci.get_reject_null().sum())
        assert s.settings["threshold_null"] is None
        assert s.settings["null_hypothesis"] == s.extra_txt[0]
        assert isinstance(s.conf_int_results, type(ci))
        for getter in ("get_score", "get_se", "get_ci_lower", "get_pvalue_adj"):
            np.testing.assert_array_equal(
                getattr(s.conf_int_results, getter)(), getattr(ci, getter)()
            )
        settings, table = s.tables
        assert dict(settings["value"]) == s.settings
        np.testing.assert_array_equal(table["pvalue_adj"].to_numpy(), ci.get_pvalue_adj())

    def test_tables_hold_settings_and_results(self, fitted_ot):
        _, results = fitted_ot
        s = results.summary(multitest_method="fdr_bh")
        settings, table = s.tables
        ci = results.conf_int(multitest_method="fdr_bh")
        assert settings.loc["multitest_method", "value"] == "fdr_bh"
        assert settings.loc["margin", "value"] == ci.get_margin()
        assert s.extra_txt[0].startswith("H0: phi <= m")
        assert list(table.columns) == [
            "estimate", "se", "ci_lower", "ci_upper", "zscore", "pvalue_adj",
            "reject_null", "signif",
        ]
        np.testing.assert_array_equal(table["estimate"].to_numpy(), ci.get_score())
        np.testing.assert_array_equal(table["pvalue_adj"].to_numpy(), ci.get_pvalue_adj())
        assert table.index.name == "feature"

    def test_group_summary(self, fitted_ot):
        _, results = fitted_ot
        groups = {"a_b": [0, 1], "c": [2]}
        s = results.summary(groups=groups, threshold_null=False)
        assert s.settings["unit"] == "group"
        assert s.settings["threshold_null"] is False
        assert s.conf_int_results.get_groups() == ["a_b", "c"]
        assert list(s.tables[1].index) == ["a_b", "c"]
        assert s.tables[1].index.name == "group"

    def test_exports(self, fitted_ot):
        _, results = fitted_ot
        s = results.summary(alternative="greater", groups={"a_b": [0, 1], "c": [2]})
        latex = s.as_latex()
        assert latex.startswith("\\begin{table}") and "\\toprule" in latex
        assert "a\\_b" in latex and "$\\infty$" in latex
        html = s.as_html()
        assert "<table>" in html and s._repr_html_() == html
        csv = s.as_csv().splitlines()
        assert csv[0] == "group,estimate,se,ci_lower,ci_upper,zscore,pvalue,reject_null"
        assert len(csv) == 3

    def test_text_works_without_pandas(self, fitted_ot, monkeypatch):
        import sys

        _, results = fitted_ot
        s = results.summary()
        monkeypatch.setitem(sys.modules, "pandas", None)
        assert "Feature Importance Results" in s.as_text()
        assert s.settings["alternative"] == "two-sided"
        s.conf_int_results.get_pvalue()
        s.as_latex(), s.as_html(), s.as_csv()
        with pytest.raises(ImportError, match="pip install pandas"):
            s.tables


class TestResultEdgeCases:
    def test_lazy_pandas_error(self, fitted_ot, monkeypatch):
        import sys

        explainer, results = fitted_ot
        ci = results.conf_int()
        monkeypatch.setitem(sys.modules, "pandas", None)
        for result in (results, ci):
            with pytest.raises(ImportError, match="pip install pandas"):
                result.to_frame()
        assert results.top_features(1) == [1]
        assert isinstance(ci.significant(), list)

    def test_frames_validate_names_and_target(self, fitted_ot):
        pytest.importorskip("pandas")
        explainer, results = fitted_ot
        ci = results.conf_int(target="Z")
        for result in (results, ci):
            with pytest.raises(ValueError, match="feature_names"):
                result.to_frame(feature_names=["only_one"])
        with pytest.raises(ValueError, match="target"):
            results.to_frame(target="W")
        frame = results.to_frame(target="Z")
        np.testing.assert_array_equal(frame["estimate"], results.get_phi_Z())
        np.testing.assert_array_equal(frame["se"], results.get_se_Z())
        assert frame.index.name == "feature"
        assert ci.target == "Z" and ci.alpha == 0.05

    def test_group_names_and_adjusted_pvalues_in_frame(self, fitted_ot):
        pytest.importorskip("pandas")
        _, results = fitted_ot
        ci = results.conf_int(
            groups={"signal": [0, 1], "noise": [2, 3, 4]},
            multitest_method="bonferroni",
        )
        frame = ci.to_frame()
        assert frame.index.name == "group"
        assert list(frame.index) == ["signal", "noise"]
        assert ci.significant() == list(frame.index[frame["reject_null"]])
        np.testing.assert_array_equal(frame["pvalue_adj"], ci.get_pvalue_adj())
        assert list(ci.to_frame(feature_names=["A", "B"]).index) == ["A", "B"]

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
        _, results = fitted_ot
        with pytest.raises(KeyError, match="phi_X_scpi"):
            results.get_phi_X_scpi()

    def test_top_features_stable_ties(self):
        results = ExplanationResults({"phi_X": np.array([1., 2., 2., 0.])})
        assert results.top_features(2) == [1, 2]
        assert results.top_features(0) == []
        assert results.top_features(10) == [1, 2, 0, 3]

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

    @pytest.mark.parametrize("cls", [Explainer, OTExplainer, EOTExplainer,
                                      Crossfitting])
    def test_explainer_repr_before_initialization(self, cls):
        obj = cls.__new__(cls)
        assert repr(obj).startswith(cls.__name__)
        assert str(obj) == repr(obj)

    def test_flow_result_preserves_extra_fields(self):
        pytest.importorskip("torch")
        from fdfi.explainers import FlowExplainer

        rng = np.random.default_rng(4)
        explainer = FlowExplainer(
            _model, rng.standard_normal((30, 3)), method="both",
            nsamples=3, num_steps=5, compute_diagnostics=False,
        )
        results = explainer(rng.standard_normal((5, 3)))
        assert isinstance(results, ExplanationResults)
        assert results.n == 5 and results.explainer_name == "FlowExplainer"
        assert "Flow model: fitted" in repr(explainer)
        assert results.method == "both"
        text = repr(results)
        assert "CPI and SCPI" in text and "get_phi_X_cpi()" in text
        assert "get_phi_X_scpi()" in text and "get_phi_X()" not in text
        for field in ("phi", "se", "std", "ueifs"):
            for space in ("X", "Z"):
                cpi = getattr(results, f"get_{field}_{space}_cpi")()
                scpi = getattr(results, f"get_{field}_{space}_scpi")()
                assert cpi.shape == scpi.shape and not cpi.flags.writeable
                # Unsuffixed getters name the two methods.
                with pytest.raises(ValueError, match=f"get_{field}_{space}_cpi"):
                    getattr(results, f"get_{field}_{space}")()
        for method in ("cpi", "scpi"):
            np.testing.assert_allclose(
                getattr(results, f"get_ueifs_X_{method}")().mean(axis=0),
                getattr(results, f"get_phi_X_{method}")(),
            )
            ci = results.conf_int(method=method, margin_method="fixed")
            np.testing.assert_array_equal(
                ci.get_score(), getattr(results, f"get_phi_X_{method}")()
            )
            assert ci.method == method and method.upper() in repr(ci)
            groups = results.conf_int(method=method, groups={"a": [0, 1], "b": [2]})
            assert groups.get_groups() == ["a", "b"]
            s = results.summary(method=method)
            assert s.settings["method"] == method
            assert f"Method: FlowExplainer ({method.upper()})" in s.as_text()
            np.testing.assert_array_equal(
                results.importance("Z", method=method),
                getattr(results, f"get_phi_Z_{method}")(),
            )
        for call in (results.conf_int, results.summary, results.importance):
            with pytest.raises(ValueError, match="pass method='cpi' or method='scpi'"):
                call()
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
