"""
Result containers returned by fdfi explainers.

Values are read through explicit ``get_*()`` methods. The containers also
provide convenience methods and an informative printed summary.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "to_frame() returns a pandas DataFrame. Install pandas to use it "
            "(pip install pandas)."
        ) from exc
    return pd


def _frozen_copy(data: Dict[str, Any]) -> Dict[str, Any]:
    """Copy array fields and make them read-only.

    The explainer keeps its own arrays for later ``conf_int()`` calls, so the
    result object must not share them: an in-place change by the user would
    otherwise alter every later inference.
    """
    out = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            value = value.copy()
            value.setflags(write=False)
        out[key] = value
    return out


class _ResultBase:
    """Result container with a readable printed form."""

    def _repr_getters(self) -> str:
        methods = [
            f"get_{field}()" for field in self._data
            if isinstance(field, str) and callable(getattr(self, f"get_{field}", None))
        ]
        if {"ci_lower", "ci_upper"}.issubset(self._data) and callable(
            getattr(self, "get_ci", None)
        ):
            methods.append("get_ci()")
        return "  Getters: " + ", ".join(methods)

    def __str__(self) -> str:
        return self.__repr__()

    def _repr_pretty_(self, p, cycle):  # IPython / Jupyter display
        p.text(self.__repr__())


class ExplanationResults(_ResultBase):
    """
    Feature importance estimates returned by calling an explainer,
    e.g. ``results = explainer(X_test)``.

    Read importance, standard error and per-sample standard deviation with
    ``get_phi_X()``, ``get_se_X()`` and ``get_std_X()`` in X-space, or the
    corresponding ``*_Z()`` methods in latent space. For FlowExplainer with
    ``method='both'``, ``get_*_scpi()`` returns the additional SCPI fields.
    The arrays are copied from the explainer when the object is created and
    are read-only, so changing them cannot affect later inference; use
    ``np.array(results.get_phi_X())`` for a writable copy. A getter for an
    unavailable field raises ``KeyError``.
    """

    def __init__(
        self,
        data: Dict[str, Any],
        explainer_name: str = "",
        n: Optional[int] = None,
    ):
        self._data = _frozen_copy(data)
        self.explainer_name = explainer_name
        self.n = n

    def get_phi_X(self) -> np.ndarray:
        """Return original-space importance estimates."""
        return self._data["phi_X"]

    def get_phi_Z(self) -> np.ndarray:
        """Return latent-space importance estimates."""
        return self._data["phi_Z"]

    def get_se_X(self) -> np.ndarray:
        """Return original-space standard errors."""
        return self._data["se_X"]

    def get_se_Z(self) -> np.ndarray:
        """Return latent-space standard errors."""
        return self._data["se_Z"]

    def get_std_X(self) -> np.ndarray:
        """Return original-space per-sample standard deviations."""
        return self._data["std_X"]

    def get_std_Z(self) -> np.ndarray:
        """Return latent-space per-sample standard deviations."""
        return self._data["std_Z"]

    def get_phi_X_scpi(self) -> np.ndarray:
        """Return original-space SCPI importance for method='both'."""
        return self._data["phi_X_scpi"]

    def get_phi_Z_scpi(self) -> np.ndarray:
        """Return latent-space SCPI importance for method='both'."""
        return self._data["phi_Z_scpi"]

    def get_se_X_scpi(self) -> np.ndarray:
        """Return original-space SCPI standard errors for method='both'."""
        return self._data["se_X_scpi"]

    def get_se_Z_scpi(self) -> np.ndarray:
        """Return latent-space SCPI standard errors for method='both'."""
        return self._data["se_Z_scpi"]

    def get_std_X_scpi(self) -> np.ndarray:
        """Return original-space SCPI standard deviations for method='both'."""
        return self._data["std_X_scpi"]

    def get_std_Z_scpi(self) -> np.ndarray:
        """Return latent-space SCPI standard deviations for method='both'."""
        return self._data["std_Z_scpi"]

    @property
    def n_features(self) -> int:
        return len(self.get_phi_X())

    def _check_target(self, target: str) -> str:
        if target not in ("X", "Z"):
            raise ValueError("target must be 'X' or 'Z'")
        return target

    def importance(self, target: str = "X") -> np.ndarray:
        """Return the importance vector in X-space (default) or Z-space."""
        return self.get_phi_X() if self._check_target(target) == "X" else self.get_phi_Z()

    def top_features(self, k: int = 5, target: str = "X") -> List[int]:
        """Indices of the ``k`` features with the largest estimated importance."""
        phi = self.importance(target)
        return [int(j) for j in np.argsort(-phi, kind="stable")[:k]]

    def to_frame(
        self,
        target: str = "X",
        feature_names: Optional[Sequence[str]] = None,
        sort: bool = False,
    ):
        """
        Return importance estimates as a :class:`pandas.DataFrame` with
        columns ``estimate``, ``se`` and ``std``, one row per feature.
        """
        pd = _require_pandas()
        t = self._check_target(target)
        phi = self.importance(t)
        se = self.get_se_X() if t == "X" else self.get_se_Z()
        std = self.get_std_X() if t == "X" else self.get_std_Z()
        if feature_names is None:
            feature_names = list(range(len(phi)))
        elif len(feature_names) != len(phi):
            raise ValueError("feature_names must have one entry per feature")
        df = pd.DataFrame(
            {"estimate": phi, "se": se, "std": std},
            index=pd.Index(list(feature_names), name="feature"),
        )
        if sort:
            df = df.sort_values("estimate", ascending=False)
        return df

    def __repr__(self) -> str:
        try:
            head = "ExplanationResults"
            meta = []
            if getattr(self, "explainer_name", ""):
                meta.append(self.explainer_name)
            if getattr(self, "n", None) is not None:
                meta.append(f"n = {self.n} samples")
            if "phi_X" in self._data:
                meta.append(f"d = {self.n_features} features")
            lines = [head + (f" ({', '.join(meta)})" if meta else "")]
            lines.append(self._repr_getters())
            if "phi_X" in self._data and "se_X" in self._data:
                k = min(5, self.n_features)
                lines.append(f"  Top {k} features (X-space):")
                for j in self.top_features(k):
                    lines.append(
                        f"    feature {j}: {self.get_phi_X()[j]:.4f} "
                        f"(se {self.get_se_X()[j]:.4f})"
                    )
            lines.append(
                "  Use .to_frame() for the full table; explainer.conf_int() or "
                "explainer.summary() for inference."
            )
            return "\n".join(lines)
        except Exception:
            text = f"{type(self).__name__} ({len(getattr(self, '_data', {}))} fields)"
            if hasattr(self, "_data"):
                text += "\n" + self._repr_getters()
            return text


class ConfIntResults(_ResultBase):
    """
    Inference results returned by :meth:`Explainer.conf_int`.

    Read each field through its ``get_*()`` method. ``get_ci()`` returns the
    ``(lower, upper)`` arrays. Arrays have one entry per feature, or per group
    when ``groups`` was given. ``get_groups()``, ``get_pvalue_adj()`` and
    ``get_multitest_method()`` return ``None`` when not applicable. Other
    getters raise ``KeyError`` for unavailable fields. The arrays are copied
    when the object is created and are read-only.
    """

    def __init__(
        self,
        data: Dict[str, Any],
        alpha: Optional[float] = None,
        target: Optional[str] = None,
    ):
        self._data = _frozen_copy(data)
        self.alpha = alpha
        self.target = target

    def get_score(self) -> np.ndarray:
        """Return estimated importance per feature or group."""
        return self._data["score"]

    def get_se(self) -> np.ndarray:
        """Return standard errors after variance-floor adjustment."""
        return self._data["se"]

    def get_ci(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return confidence interval bounds as ``(lower, upper)``."""
        return self.get_ci_lower(), self.get_ci_upper()

    def get_ci_lower(self) -> np.ndarray:
        """Return lower confidence interval bounds."""
        return self._data["ci_lower"]

    def get_ci_upper(self) -> np.ndarray:
        """Return upper confidence interval bounds."""
        return self._data["ci_upper"]

    def get_pvalue(self) -> np.ndarray:
        """Return unadjusted p-values."""
        return self._data["pvalue"]

    def get_ranking(self) -> np.ndarray:
        """Return ranks by descending z-score (1 is most important)."""
        return self._data["ranking"]

    def get_zscore(self) -> np.ndarray:
        """Return signed z-statistics."""
        return self._data["zscore"]

    def get_pvalue_adj(self) -> Optional[np.ndarray]:
        """Return adjusted p-values, or None without multiple testing."""
        return self._data.get("pvalue_adj")

    def get_reject_null(self) -> np.ndarray:
        """Return the boolean null-rejection decisions."""
        return self._data["reject_null"]

    def get_groups(self) -> Optional[list]:
        """Return group names, or None for feature-level inference."""
        return self._data.get("groups")

    def get_margin(self) -> float:
        """Return the null-hypothesis margin."""
        return self._data["margin"]

    def get_margin_method(self) -> str:
        """Return the rule that set the margin ('fixed', 'gap' or 'mixture')."""
        return self._data["margin_method"]

    def get_margin_units(self) -> np.ndarray:
        """Return indices of the units whose estimate equals the margin.

        Under the gap rule the margin is the estimate of one unit, whose
        z-statistic is therefore 0; the array is empty for other rules.
        """
        return self._data["margin_units"]

    def _null_hypothesis(self) -> Tuple[str, str]:
        """Return the null hypothesis line and the decision rule line."""
        margin = float(self.get_margin())
        method = self.get_margin_method()
        if method != "fixed":
            how = f"{method} rule, chosen from the estimates"
        elif self._data.get("margin_auto"):
            how = "fixed at 0 by the automatic rule with fewer than 10 units"
        else:
            how = "fixed"
        m_str = "0" if margin == 0 else f"{margin:.4f}"
        h0 = "phi >= m" if self.get_alternative() == "less" else "phi <= m"
        if self.get_multitest_method():
            rule = (
                "A unit is significant when its adjusted p-value is below "
                f"{self.alpha}."
            )
        elif self.get_alternative() == "less":
            rule = "A unit is significant when its upper bound is below m."
        else:
            rule = "A unit is significant when its lower bound exceeds m."
        return f"H0: {h0}, m = {m_str} ({how})", rule

    def get_alternative(self) -> str:
        """Return the alternative hypothesis."""
        return self._data["alternative"]

    def get_multitest_method(self) -> Optional[str]:
        """Return the multiple-testing method, or None if not requested."""
        return self._data.get("multitest_method")

    @property
    def names(self) -> list:
        """Feature indices, or group names for group-level results."""
        if self.get_groups() is not None:
            return list(self.get_groups())
        return list(range(len(self.get_score())))

    def significant(self) -> list:
        """Names (feature indices or group names) of units with ``reject_null``."""
        names = self.names
        return [names[i] for i in np.flatnonzero(np.asarray(self.get_reject_null()))]

    def to_frame(self, feature_names: Optional[Sequence[str]] = None):
        """Return the inference table as a :class:`pandas.DataFrame`.

        The ``margin`` column repeats the margin ``m`` that every p-value
        and ``reject_null`` decision is tested against.
        """
        pd = _require_pandas()
        names = self.names if feature_names is None else list(feature_names)
        if len(names) != len(self.get_score()):
            raise ValueError("feature_names must have one entry per unit")
        cols = {
            "estimate": self.get_score(),
            "se": self.get_se(),
            "ci_lower": self.get_ci_lower(),
            "ci_upper": self.get_ci_upper(),
            "margin": np.full(len(self.get_score()), float(self.get_margin())),
            "zscore": self.get_zscore(),
            "pvalue": self.get_pvalue(),
        }
        if self.get_pvalue_adj() is not None:
            cols["pvalue_adj"] = self.get_pvalue_adj()
        cols["reject_null"] = self.get_reject_null()
        cols["ranking"] = self.get_ranking()
        label = "group" if self.get_groups() is not None else "feature"
        return pd.DataFrame(cols, index=pd.Index(names, name=label))

    def __repr__(self) -> str:
        try:
            n_units = len(self.get_score())
            unit = "groups" if self.get_groups() is not None else "features"
            n_sig = int(np.sum(np.asarray(self.get_reject_null())))
            meta = []
            if self.target is not None:
                meta.append(f"target {self.target}")
            if self.alpha is not None:
                meta.append(f"alpha = {self.alpha}")
            meta.append(str(self.get_alternative()))
            lines = [f"ConfIntResults ({', '.join(m for m in meta if m)})"]
            lines.append(self._repr_getters())
            lines.append(f"  Units: {n_units} {unit} | significant: {n_sig}")
            null, rule = self._null_hypothesis()
            lines.append(
                f"  {null} | multiple testing: "
                f"{self.get_multitest_method() or 'none'}"
            )
            lines.append(f"  {rule}")
            lines.append(
                "  Use .to_frame() for the full table, .significant() for the "
                "significant units, or explainer.summary() for a formatted report."
            )
            return "\n".join(lines)
        except Exception:
            text = f"{type(self).__name__} ({len(getattr(self, '_data', {}))} fields)"
            if hasattr(self, "_data"):
                text += "\n" + self._repr_getters()
            return text


def _latex_escape(text: str) -> str:
    for char, repl in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                       ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
                       ("}", r"\}"), ("~", r"\textasciitilde{}"),
                       ("^", r"\textasciicircum{}")):
        text = text.replace(char, repl)
    return text


def _html_escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


class FeatureImportanceSummary:
    """
    Summary of feature importance inference returned by
    :meth:`Explainer.summary <fdfi.explainers.Explainer.summary>`.

    The object follows the summary classes of statsmodels. ``print(s)`` shows
    the formatted table, ``tables`` holds the settings (``tables[0]``) and
    the results table (``tables[1]``) as pandas data frames, ``extra_txt``
    holds the notes printed below the table, and ``as_text()``,
    ``as_latex()``, ``as_html()`` and ``as_csv()`` export it.

    The statistical inference behind the table is also available without
    pandas: ``settings`` is a dictionary of its settings (the explainer,
    target, significance level, alternative, multiple-testing method, null
    hypothesis ``H0: phi <= m`` and decision rule, margin ``m`` and the rule
    that chose it, variance floor, ``threshold_null`` and the number of
    significant units), and ``conf_int_results`` is the
    :class:`ConfIntResults` that holds the estimates, standard errors,
    intervals, z-statistics, p-values and decisions.

    Attributes
    ----------
    settings : dict
        Settings of the inference, with the values used; for example
        ``settings["margin"]`` is the margin ``m``.
    conf_int_results : ConfIntResults
        Results of :meth:`Explainer.conf_int` with the same arguments.
    tables : list of pandas.DataFrame
        ``tables[0]`` the settings and ``tables[1]`` the results table.
    extra_txt : list of str
        Null hypothesis, decision rule and notes printed below the table.

    Examples
    --------
    >>> s = explainer.summary(alternative="greater")
    >>> print(s)
    >>> s.settings["margin"]
    >>> s.conf_int_results.get_pvalue()
    >>> s.tables[1].loc[0, "pvalue"]
    >>> s.as_latex()
    """

    #: Signs printed next to p-values, as in R and statsmodels.
    SIGNIF_CODES = "Signif. codes:  0 '***' 0.01 '**' 0.05 '*' 0.1 ' ' 1"

    def __init__(
        self,
        conf_int_results: ConfIntResults,
        settings: Dict[str, Any],
        title: str = "Feature Importance Results",
    ):
        self.conf_int_results = conf_int_results
        self.settings = dict(settings)
        self.title = title
        null, rule = conf_int_results._null_hypothesis()
        self.extra_txt = [null, rule]
        if len(conf_int_results.get_margin_units()):
            self.extra_txt.append("(m) The estimate of this unit is m, so its z is 0.")

    # ------------------------------------------------------------------
    # Table contents
    # ------------------------------------------------------------------
    def _pvalues(self) -> np.ndarray:
        ci = self.conf_int_results
        return ci.get_pvalue_adj() if ci.get_multitest_method() else ci.get_pvalue()

    def _pvalue_label(self) -> Tuple[str, str]:
        if self.conf_int_results.get_multitest_method():
            return "pvalue_adj", "Adj P-val"
        return "pvalue", "P-value"

    def _stars(self) -> List[str]:
        return [
            "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
            for p in self._pvalues()
        ]

    def _unit_names(self, mark: bool = True) -> List[str]:
        ci = self.conf_int_results
        marked = set(np.asarray(ci.get_margin_units()).tolist()) if mark else set()
        return [
            f"{name} (m)" if i in marked else str(name)
            for i, name in enumerate(ci.names)
        ]

    def _unit_label(self) -> str:
        return "Group" if self.conf_int_results.get_groups() is not None else "Feature"

    def _columns(self) -> List[Tuple[str, str, np.ndarray]]:
        """(key, printed label, values) of the numeric columns."""
        ci = self.conf_int_results
        key, label = self._pvalue_label()
        return [
            ("estimate", "Estimate", ci.get_score()),
            ("se", "Std Err", ci.get_se()),
            ("ci_lower", "CI Lower", ci.get_ci_lower()),
            ("ci_upper", "CI Upper", ci.get_ci_upper()),
            ("zscore", "z", ci.get_zscore()),
            (key, label, self._pvalues()),
        ]

    def _settings_lines(self) -> List[str]:
        s = self.settings
        lines = [
            f"Method: {s['method']}",
            f"Number of units: {s['n_units']}",
            f"Significance level: {s['alpha']}",
            f"Alternative: {s['alternative']}",
        ]
        if s.get("multitest_method"):
            lines.append(f"Multiple testing: {s['multitest_method']}")
        return lines

    @property
    def tables(self) -> list:
        """``[settings, results]`` as pandas data frames, as in
        ``statsmodels`` ``summary2()``. Requires pandas."""
        pd = _require_pandas()
        settings = pd.DataFrame(
            {"value": list(self.settings.values())},
            index=pd.Index(list(self.settings), name="setting"),
            dtype=object,
        )
        cols = {key: values for key, _, values in self._columns()}
        cols["reject_null"] = self.conf_int_results.get_reject_null()
        cols["signif"] = self._stars()
        results = pd.DataFrame(
            cols,
            index=pd.Index(self.conf_int_results.names, name=self._unit_label().lower()),
        )
        return [settings, results]

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def as_text(self) -> str:
        """Return the summary as plain text."""
        names = self._unit_names()
        unit_label = self._unit_label()
        w = max([len(unit_label)] + [len(name) for name in names])
        cols = self._columns()
        header = f"{unit_label:<{w}} " + " ".join(
            f"{label:>{7 if key == 'zscore' else 9}}" for key, label, _ in cols
        ) + f" {'Sig':>4}"
        width = max(len(header), 60)

        def cell(key: str, value: float) -> str:
            if key == "zscore":
                return f"{value:>7.2f}"
            return f"{value:>9.4f}" if np.isfinite(value) else f"{value:>9}"

        lines = ["=" * width, self.title, "=" * width]
        lines += self._settings_lines()
        lines += self.extra_txt[:2]
        lines += ["-" * width, header, "-" * width]
        stars = self._stars()
        for i, name in enumerate(names):
            row = " ".join(cell(key, values[i]) for key, _, values in cols)
            lines.append(f"{name:<{w}} {row} {stars[i]:>4}")
        lines.append("=" * width)
        lines.append(
            f"Significant units: {self.settings['n_significant']} / "
            f"{self.settings['n_units']}"
        )
        lines += self.extra_txt[2:]
        lines += ["---", self.SIGNIF_CODES, "=" * width]
        return "\n".join(lines)

    def as_latex(self) -> str:
        """Return the summary as a LaTeX table (uses ``booktabs``)."""

        def cell(key: str, value: float) -> str:
            if not np.isfinite(value):
                return r"$\infty$" if value > 0 else r"$-\infty$"
            return f"{value:.2f}" if key == "zscore" else f"{value:.4f}"

        cols = self._columns()
        lines = [
            r"\begin{table}",
            r"\centering",
            r"\caption{" + _latex_escape(self.title) + "}",
            r"\begin{tabular}{l" + "r" * len(cols) + "l}",
            r"\toprule",
        ]
        for text in self._settings_lines():
            lines.append(r"\multicolumn{" + str(len(cols) + 2) + "}{l}{"
                         + _latex_escape(text) + r"} \\")
        lines.append(r"\midrule")
        lines.append(" & ".join([self._unit_label()] + [label for _, label, _ in cols]
                                + ["Sig"]) + r" \\")
        lines.append(r"\midrule")
        stars = self._stars()
        for i, name in enumerate(self._unit_names()):
            row = [_latex_escape(name)] + [cell(key, v[i]) for key, _, v in cols]
            lines.append(" & ".join(row + [stars[i]]) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        notes = [f"Significant units: {self.settings['n_significant']} / "
                 f"{self.settings['n_units']}."] + self.extra_txt
        lines.append(r"\par\smallskip{\footnotesize "
                     + r" \\ ".join(_latex_escape(t) for t in notes) + "}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def as_html(self) -> str:
        """Return the summary as an HTML table."""

        def cell(key: str, value: float) -> str:
            if not np.isfinite(value):
                return "inf" if value > 0 else "-inf"
            return f"{value:.2f}" if key == "zscore" else f"{value:.4f}"

        cols = self._columns()
        out = [f"<h4>{_html_escape(self.title)}</h4>", "<table>"]
        for text in self._settings_lines():
            label, value = text.split(": ", 1)
            out.append(f"<tr><th>{_html_escape(label)}</th>"
                       f"<td>{_html_escape(value)}</td></tr>")
        out += ["</table>", "<table>", "<tr><th>" + self._unit_label() + "</th>"
                + "".join(f"<th>{label}</th>" for _, label, _ in cols)
                + "<th>Sig</th></tr>"]
        stars = self._stars()
        for i, name in enumerate(self._unit_names()):
            out.append(
                f"<tr><th>{_html_escape(name)}</th>"
                + "".join(f"<td>{cell(key, v[i])}</td>" for key, _, v in cols)
                + f"<td>{stars[i]}</td></tr>"
            )
        out.append("</table>")
        notes = [f"Significant units: {self.settings['n_significant']} / "
                 f"{self.settings['n_units']}"] + self.extra_txt + [self.SIGNIF_CODES]
        out += [f"<p>{_html_escape(t)}</p>" for t in notes]
        return "\n".join(out)

    def as_csv(self) -> str:
        """Return the results table as comma-separated text."""
        cols = self._columns()
        lines = [",".join([self._unit_label().lower()] + [k for k, _, _ in cols]
                          + ["reject_null"])]
        reject = self.conf_int_results.get_reject_null()
        for i, name in enumerate(self.conf_int_results.names):
            name = str(name)
            if any(c in name for c in ',"\n'):
                name = '"' + name.replace('"', '""') + '"'
            lines.append(",".join([name] + [repr(float(v[i])) for _, _, v in cols]
                                  + [str(bool(reject[i]))]))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Printing
    # ------------------------------------------------------------------
    def __str__(self) -> str:
        return self.as_text()

    def __repr__(self) -> str:
        # As statsmodels' Summary: the class, then the text in triple quotes.
        return str(type(self)) + '\n"""\n' + self.as_text() + '\n"""'

    def _repr_html_(self) -> str:  # Jupyter
        return self.as_html()
