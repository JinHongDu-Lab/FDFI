"""
Result containers returned by fdfi explainers.

Values are read through explicit ``get_*()`` methods. The containers also
provide convenience methods and an informative printed summary.
"""

import inspect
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

    Inference on a result object uses only the arrays it holds, so they must
    not be shared with the explainer or changed in place: otherwise a later
    call of the explainer, or an edit by the user, would alter the inference.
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
    corresponding ``*_Z()`` methods in latent space, and the observation-level
    pseudo outcomes (uncentered UEIFs, one row per explained observation)
    with ``get_ueifs_X()`` and ``get_ueifs_Z()``. ``method`` records whether
    they are CPI or SCPI.

    For FlowExplainer with ``method='both'`` the results hold both, and every
    field is named with its method: ``get_phi_X_cpi()`` and
    ``get_phi_X_scpi()``, ``get_ueifs_X_cpi()`` and ``get_ueifs_X_scpi()``,
    and so on. The getters without a suffix then raise ``ValueError``, and
    ``conf_int()``, ``summary()``, ``importance()``, ``top_features()`` and
    ``to_frame()`` need ``method='cpi'`` or ``method='scpi'``.

    Inference is computed from the object itself: :meth:`conf_int` gives
    confidence intervals and tests and :meth:`summary` a formatted table.
    Both can be called any number of times with different settings (for
    example significance levels, groups or margins), and calling the
    explainer again on other data returns a new object without changing
    this one. The arrays are copied when the object is created and are
    read-only; use ``np.array(results.get_phi_X())`` for a writable copy. A
    getter for an unavailable field raises ``KeyError``.

    Examples
    --------
    >>> r1 = explainer(X1, y=y1)
    >>> r2 = explainer(X2, y=y2)           # r1 is unchanged
    >>> r1.conf_int().get_score()
    >>> r1.conf_int(alpha=0.1, alternative="greater")
    >>> r1.conf_int(groups={"x0x1": [0, 1], "x2": [2]})
    >>> print(r2.summary(multitest_method="fdr_bh"))

    With ``method='both'``:

    >>> rb = FlowExplainer(model, X_train, method="both")(X_test)
    >>> rb.get_phi_X_cpi(), rb.get_phi_X_scpi()
    >>> rb.conf_int(method="scpi", alternative="greater")
    """

    _METHODS = ("cpi", "scpi")

    def __init__(
        self,
        data: Dict[str, Any],
        explainer_name: str = "",
        n: Optional[int] = None,
        n_folds: int = 1,
        no_ueifs_reason: Optional[str] = None,
        method: Optional[str] = None,
    ):
        self._data = _frozen_copy(data)
        self.explainer_name = explainer_name
        self.n = n
        #: Importance method of the fields: 'cpi', 'scpi', 'both' (fields
        #: named ``*_cpi`` and ``*_scpi``) or None when not recorded.
        self.method = method
        #: Number of cross-fitting folds the results come from (1 when not
        #: cross-fitted); standard errors use sqrt(n (K-1)/K) when K > 1.
        self.n_folds = n_folds
        # Why the results hold no pseudo outcomes of each observation, if so.
        self._no_ueifs_reason = no_ueifs_reason

    def _get(self, key: str) -> np.ndarray:
        """Return field ``key``; with both methods, an unsuffixed field
        raises an error that names the ``_cpi`` and ``_scpi`` getters."""
        if key not in self._data and self.method == "both" and not key.endswith(
            ("_cpi", "_scpi")
        ):
            raise ValueError(
                "These results hold CPI and SCPI (FlowExplainer method='both'); "
                f"use get_{key}_cpi() or get_{key}_scpi()."
            )
        return self._data[key]

    def _ueifs(self, key: str) -> np.ndarray:
        """Return the pseudo outcomes ``key``, explaining why when missing."""
        if key not in self._data and self._no_ueifs_reason:
            raise ValueError(self._no_ueifs_reason)
        return self._get(key)

    def _suffix(self, method: Optional[str]) -> str:
        """Field suffix of ``method``: '_cpi'/'_scpi' with both methods, ''
        otherwise; checks that the results hold ``method``."""
        if method is not None and method not in self._METHODS:
            raise ValueError(f"method must be 'cpi' or 'scpi', got {method!r}")
        if self.method == "both":
            if method is None:
                raise ValueError(
                    "These results hold CPI and SCPI (FlowExplainer "
                    "method='both'); pass method='cpi' or method='scpi'."
                )
            return f"_{method}"
        if method is not None and method != self.method:
            held = self.method.upper() if self.method else "an unrecorded method"
            raise ValueError(
                f"These results hold {held} only, not {method.upper()}; "
                "explain with FlowExplainer(method='both') or with the "
                f"explainer's method='{method}' to obtain it."
            )
        return ""

    def get_phi_X(self) -> np.ndarray:
        """Return original-space importance estimates."""
        return self._get("phi_X")

    def get_phi_Z(self) -> np.ndarray:
        """Return latent-space importance estimates."""
        return self._get("phi_Z")

    def get_se_X(self) -> np.ndarray:
        """Return original-space standard errors."""
        return self._get("se_X")

    def get_se_Z(self) -> np.ndarray:
        """Return latent-space standard errors."""
        return self._get("se_Z")

    def get_std_X(self) -> np.ndarray:
        """Return original-space per-sample standard deviations."""
        return self._get("std_X")

    def get_std_Z(self) -> np.ndarray:
        """Return latent-space per-sample standard deviations."""
        return self._get("std_Z")

    def get_ueifs_X(self) -> np.ndarray:
        """Return original-space pseudo outcomes, shape (n, d).

        .. warning::
           For the results of ``Crossfitting`` (``cf()``), these are held-out
           pseudo outcomes pooled over ``K = results.n_folds`` folds. Their
           standard error uses ``sqrt(n (K - 1) / K)`` rather than
           ``sqrt(n)``, and ``get_phi_X()`` sets the estimate of a feature
           with a negative mean to 0, so their mean and standard error differ
           from ``get_phi_X()`` and ``get_se_X()``. Do not compute inference
           from them directly: use ``results.conf_int()``, or
           ``fdfi.inference.conf_int(ueifs, n_folds=results.n_folds)``.
        """
        return self._ueifs("ueifs_X")

    def get_ueifs_Z(self) -> np.ndarray:
        """Return latent-space pseudo outcomes, shape (n, d).

        .. warning::
           For the results of ``Crossfitting`` (``cf()``), these are held-out
           pseudo outcomes pooled over ``K = results.n_folds`` folds. Their
           standard error uses ``sqrt(n (K - 1) / K)`` rather than
           ``sqrt(n)``, and ``get_phi_Z()`` sets the estimate of a feature
           with a negative mean to 0, so their mean and standard error differ
           from ``get_phi_Z()`` and ``get_se_Z()``. Do not compute inference
           from them directly: use ``results.conf_int()``, or
           ``fdfi.inference.conf_int(ueifs, n_folds=results.n_folds)``.
        """
        return self._ueifs("ueifs_Z")

    def get_phi_X_cpi(self) -> np.ndarray:
        """Return original-space CPI importance estimates for method='both'."""
        return self._get("phi_X_cpi")

    def get_phi_Z_cpi(self) -> np.ndarray:
        """Return latent-space CPI importance estimates for method='both'."""
        return self._get("phi_Z_cpi")

    def get_se_X_cpi(self) -> np.ndarray:
        """Return original-space CPI standard errors for method='both'."""
        return self._get("se_X_cpi")

    def get_se_Z_cpi(self) -> np.ndarray:
        """Return latent-space CPI standard errors for method='both'."""
        return self._get("se_Z_cpi")

    def get_std_X_cpi(self) -> np.ndarray:
        """Return original-space CPI per-sample standard deviations for method='both'."""
        return self._get("std_X_cpi")

    def get_std_Z_cpi(self) -> np.ndarray:
        """Return latent-space CPI per-sample standard deviations for method='both'."""
        return self._get("std_Z_cpi")

    def get_ueifs_X_cpi(self) -> np.ndarray:
        """Return original-space CPI pseudo outcomes, shape (n, d) for method='both'."""
        return self._ueifs("ueifs_X_cpi")

    def get_ueifs_Z_cpi(self) -> np.ndarray:
        """Return latent-space CPI pseudo outcomes, shape (n, d) for method='both'."""
        return self._ueifs("ueifs_Z_cpi")

    def get_phi_X_scpi(self) -> np.ndarray:
        """Return original-space SCPI importance estimates for method='both'."""
        return self._get("phi_X_scpi")

    def get_phi_Z_scpi(self) -> np.ndarray:
        """Return latent-space SCPI importance estimates for method='both'."""
        return self._get("phi_Z_scpi")

    def get_se_X_scpi(self) -> np.ndarray:
        """Return original-space SCPI standard errors for method='both'."""
        return self._get("se_X_scpi")

    def get_se_Z_scpi(self) -> np.ndarray:
        """Return latent-space SCPI standard errors for method='both'."""
        return self._get("se_Z_scpi")

    def get_std_X_scpi(self) -> np.ndarray:
        """Return original-space SCPI per-sample standard deviations for method='both'."""
        return self._get("std_X_scpi")

    def get_std_Z_scpi(self) -> np.ndarray:
        """Return latent-space SCPI per-sample standard deviations for method='both'."""
        return self._get("std_Z_scpi")

    def get_ueifs_X_scpi(self) -> np.ndarray:
        """Return original-space SCPI pseudo outcomes, shape (n, d) for method='both'."""
        return self._ueifs("ueifs_X_scpi")

    def get_ueifs_Z_scpi(self) -> np.ndarray:
        """Return latent-space SCPI pseudo outcomes, shape (n, d) for method='both'."""
        return self._ueifs("ueifs_Z_scpi")

    @property
    def n_features(self) -> int:
        key = "phi_X_cpi" if self.method == "both" else "phi_X"
        return len(self._data[key])

    def _check_target(self, target: str) -> str:
        if target not in ("X", "Z"):
            raise ValueError("target must be 'X' or 'Z'")
        return target

    def importance(self, target: str = "X", method: Optional[str] = None) -> np.ndarray:
        """Return the importance vector in X-space (default) or Z-space;
        ``method`` ('cpi' or 'scpi') is needed for ``method='both'``."""
        return self._data[f"phi_{self._check_target(target)}{self._suffix(method)}"]

    def top_features(
        self, k: int = 5, target: str = "X", method: Optional[str] = None
    ) -> List[int]:
        """Indices of the ``k`` features with the largest estimated importance."""
        phi = self.importance(target, method)
        return [int(j) for j in np.argsort(-phi, kind="stable")[:k]]

    def to_frame(
        self,
        target: str = "X",
        feature_names: Optional[Sequence[str]] = None,
        sort: bool = False,
        method: Optional[str] = None,
    ):
        """
        Return importance estimates as a :class:`pandas.DataFrame` with
        columns ``estimate``, ``se`` and ``std``, one row per feature;
        ``method`` ('cpi' or 'scpi') is needed for ``method='both'``.
        """
        pd = _require_pandas()
        t = self._check_target(target)
        sfx = self._suffix(method)
        phi = self._data[f"phi_{t}{sfx}"]
        se = self._data[f"se_{t}{sfx}"]
        std = self._data[f"std_{t}{sfx}"]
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

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def conf_int(
        self,
        alpha: float = 0.05,
        target: str = "X",
        groups: Optional[Any] = None,
        threshold_null: bool = True,
        multitest_method: Optional[str] = None,
        var_floor_c: float = 0.1,
        var_floor_method: str = "mixture",
        var_floor_quantile: float = 0.95,
        margin: float = 0.0,
        margin_method: str = "auto",
        margin_quantile: float = 0.95,
        alternative: str = "two-sided",
        verbose: bool = False,
        method: Optional[str] = None,
    ) -> "ConfIntResults":
        """
        Compute confidence intervals and significance statistics for feature importance.

        Uses only the estimates and pseudo outcomes held by this object, so
        it can be called repeatedly with different settings and is not
        affected by later calls of the explainer. If ``groups`` is provided,
        computes importance and uncertainty at the group level.

        Parameters
        ----------
        alpha : float, default=0.05
            Significance level.
        target : str, default='X'
            Which space to use: 'X' (original) or 'Z' (latent).
        groups : dict, numpy.ndarray, or pandas.DataFrame, optional
            Group assignment for features. Accepts:
            - ``dict``: ``{group_name: [feature_indices]}``
            - ``numpy.ndarray``: 1-D array of length *d* with group labels.
            - ``pandas.DataFrame``: binary indicator matrix (features x groups).
        threshold_null : bool, default=True
            Zero out per-feature uncentered UEIFs with negative mean before summing.
        multitest_method : str, optional
            Multiple testing correction method. Supports methods from
            ``statsmodels.stats.multitest.multipletests``, e.g., 'bonferroni',
            'holm', 'fdr_bh' (Benjamini-Hochberg), 'fdr_by'.
        var_floor_c : float, default=0.1
            Constant for the variance floor.
        var_floor_method : str, default='mixture'
            Method for variance floor calculation ('mixture' or 'fixed').
        var_floor_quantile : float, default=0.95
            Quantile for the 'mixture' variance floor method.
        margin : float, default=0.0
            Margin ``m`` of the null hypothesis ``H0: phi <= m`` when
            ``margin_method='fixed'``.
        margin_method : str, default='auto'
            How ``m`` is set: 'fixed' uses ``margin``; 'gap' and 'mixture'
            choose it from the estimates (the top of the cluster of small
            estimates, by the largest log-scale gap or a two-component
            mixture); 'auto' uses ``m = 0`` with fewer than 10 units, 'gap'
            with fewer than 30 and 'mixture' otherwise. Importance is a
            quadratic functional, so Wald inference is not valid near zero;
            testing a practical null ``phi <= m`` makes it conservative there.
            A margin chosen from the estimates is exploratory: the intervals
            and p-values do not account for its selection, and under the gap
            rule the unit whose estimate equals ``m`` has z-statistic 0
            (``get_margin_units()``). Prespecify ``m`` for confirmatory use.
        margin_quantile : float, default=0.95
            Quantile for the 'mixture' margin method.
        alternative : str, default='two-sided'
            Interval type ('two-sided', 'greater', or 'less'). With
            'two-sided' and 'greater', a unit is significant when its interval
            lies above ``m``, testing ``H0: phi <= m``; the two-sided p-value
            is ``min(1, 2 * P(Z > zscore))``, which is below ``alpha`` exactly
            when the two-sided interval lies above ``m``. With 'less', it is
            significant when its interval lies below ``m``. The intervals are
            for ``phi``; compare them with ``m``, not with 0.
        verbose : bool, default=False
            Whether to print debug information.
        method : {'cpi', 'scpi'}, optional
            Importance method to test. Required for the results of
            FlowExplainer with ``method='both'``, which hold both; otherwise
            the method of the results, which ``method`` may repeat.

        Returns
        -------
        ConfIntResults
            Inference results with ``get_*()`` accessors,
            ``to_frame()`` and ``significant()``. Fields include (arrays of
            length *d* or *G*):

            - ``'score'``: estimated feature importance (mean UEIF).
            - ``'se'``: standard error of the mean UEIF (after variance floor).
            - ``'zscore'``: signed z-statistic ``(score - margin) / se``.
            - ``'ranking'``: integer rank by descending z-score (1 = most important).
            - ``'ci_lower'``: lower confidence interval bound.
            - ``'ci_upper'``: upper confidence interval bound.
            - ``'reject_null'``: boolean array, True where null is rejected.
            - ``'pvalue'``: p-value for the test described under ``alternative``.
            - ``'margin'``: null hypothesis margin ``m`` used.
            - ``'margin_method'``: rule that set it ('fixed', 'gap' or
              'mixture').
            - ``'margin_units'``: indices of the units whose estimate equals
              ``m`` under the gap rule (empty otherwise).
            - ``'alternative'``: alternative hypothesis string.

            Additional fields available when applicable:

            - ``'groups'``: list of group names (when ``groups`` is provided).
            - ``'pvalue_adj'``: multiple-testing-adjusted p-values (when
              ``multitest_method`` is provided).

        Examples
        --------
        >>> results = explainer(X_test, y=y_test)
        >>> ci = results.conf_int(alpha=0.05, alternative="greater")
        >>> ci.get_score(), ci.get_pvalue()
        >>> results.conf_int(alpha=0.1)            # another level, same data
        >>> results.conf_int(groups={"a": [0, 1], "b": [2]}, target="Z")
        """
        # Imported here: fdfi.inference imports this module.
        from .inference import group_scores, wald_inference

        target = self._check_target(target)
        sfx = self._suffix(method)
        n = self.n or 0
        if n < 2:
            raise ValueError("conf_int() needs at least two explained observations.")
        if groups is not None:
            # Group standard errors need the pseudo outcomes of each observation.
            ueifs = self._ueifs(f"ueifs_{target}{sfx}")
            root_n = np.sqrt(ueifs.shape[0])
            if self.n_folds > 1:
                root_n *= np.sqrt((self.n_folds - 1) / self.n_folds)
            names, phi_hat, se_raw = group_scores(ueifs, groups, threshold_null, root_n)
        else:
            names = None
            phi_hat = self._data[f"phi_{target}{sfx}"]
            se_raw = self._data[f"se_{target}{sfx}"]

        ci = wald_inference(
            phi_hat,
            se_raw,
            n,
            alpha=alpha,
            groups=names,
            multitest_method=multitest_method,
            var_floor_c=var_floor_c,
            var_floor_method=var_floor_method,
            var_floor_quantile=var_floor_quantile,
            margin=margin,
            margin_method=margin_method,
            margin_quantile=margin_quantile,
            alternative=alternative,
            target=target,
            verbose=verbose,
        )
        ci.method = method if self.method == "both" else self.method
        return ci

    def summary(self, alpha: float = 0.05, **kwargs) -> "FeatureImportanceSummary":
        """
        Summarize the inference on these results.

        Computes confidence intervals and tests with :meth:`conf_int` and
        returns them in a :class:`FeatureImportanceSummary`, as the summary
        classes of statsmodels do. ``print()`` shows the formatted table;
        ``.settings`` holds the settings of the inference and
        ``.conf_int_results`` its results, ``.tables`` holds both as pandas
        data frames (``tables[0]`` and ``tables[1]``), and the table can be
        exported with ``as_text()``, ``as_latex()``, ``as_html()`` and
        ``as_csv()``.

        Parameters
        ----------
        alpha : float, default=0.05
            Significance level passed to :meth:`conf_int`.
        **kwargs
            All keyword arguments are forwarded to :meth:`conf_int`, e.g.
            ``target``, ``groups``, ``threshold_null``, ``multitest_method``,
            ``var_floor_method``, ``var_floor_c``, ``var_floor_quantile``,
            ``margin``, ``margin_method``, ``margin_quantile``,
            ``alternative``, ``verbose`` and ``method`` (required for
            FlowExplainer with ``method='both'``).

        Returns
        -------
        FeatureImportanceSummary
            The settings and results of the inference, with a printed form.

        Examples
        --------
        >>> results = explainer(X_test, y=y_test)
        >>> s = results.summary(alpha=0.05, target="X")
        >>> print(s)
        >>> s.settings["margin"]          # the margin m of H0: phi <= m
        >>> s.conf_int_results            # ConfIntResults behind the table
        >>> s.tables[1]                   # results table as a DataFrame
        >>> print(results.summary(groups=df_groups, multitest_method="bonferroni"))
        """
        bound = inspect.signature(self.conf_int).bind(alpha=alpha, **kwargs)
        bound.apply_defaults()
        args = bound.arguments
        ci = self.conf_int(**args)
        null, rule = ci._null_hypothesis()
        settings = {
            "explainer": self.explainer_name,
            "method": ci.method,
            "target": args["target"],
            "unit": "group" if ci.get_groups() is not None else "feature",
            "n_units": len(ci.get_score()),
            "alpha": args["alpha"],
            "alternative": args["alternative"],
            "multitest_method": args["multitest_method"],
            "null_hypothesis": null,
            "decision_rule": rule,
            "margin": float(ci.get_margin()),
            "margin_rule": ci.get_margin_method(),
            "margin_method": args["margin_method"],
            "margin_quantile": args["margin_quantile"],
            "var_floor_method": args["var_floor_method"],
            "var_floor_c": args["var_floor_c"],
            "var_floor_quantile": args["var_floor_quantile"],
            "threshold_null": (
                args["threshold_null"] if ci.get_groups() is not None else None
            ),
            "n_significant": int(np.sum(ci.get_reject_null())),
        }
        return FeatureImportanceSummary(ci, settings)

    def __repr__(self) -> str:
        try:
            head = "ExplanationResults"
            meta = []
            if getattr(self, "explainer_name", ""):
                meta.append(self.explainer_name)
            method = getattr(self, "method", None)
            if method == "both":
                meta.append("CPI and SCPI")
            elif method:
                meta.append(method.upper())
            if getattr(self, "n", None) is not None:
                meta.append(f"n = {self.n} samples")
            # CPI is shown when the results hold both methods.
            sfx = "_cpi" if method == "both" else ""
            if f"phi_X{sfx}" in self._data:
                meta.append(f"d = {self.n_features} features")
            lines = [head + (f" ({', '.join(meta)})" if meta else "")]
            lines.append(self._repr_getters())
            if f"phi_X{sfx}" in self._data and f"se_X{sfx}" in self._data:
                k = min(5, self.n_features)
                label = ", CPI" if sfx else ""
                lines.append(f"  Top {k} features (X-space{label}):")
                phi, se = self._data[f"phi_X{sfx}"], self._data[f"se_X{sfx}"]
                for j in np.argsort(-phi, kind="stable")[:k]:
                    lines.append(
                        f"    feature {j}: {phi[j]:.4f} (se {se[j]:.4f})"
                    )
            if method == "both":
                lines.append(
                    "  Use .to_frame(method=...) for the full table; "
                    ".conf_int(method=...) or .summary(method=...) for "
                    "inference, with method='cpi' or 'scpi'."
                )
            else:
                lines.append(
                    "  Use .to_frame() for the full table; .conf_int() or "
                    ".summary() for inference."
                )
            return "\n".join(lines)
        except Exception:
            text = f"{type(self).__name__} ({len(getattr(self, '_data', {}))} fields)"
            if hasattr(self, "_data"):
                text += "\n" + self._repr_getters()
            return text


class ConfIntResults(_ResultBase):
    """
    Inference results returned by :meth:`ExplanationResults.conf_int`.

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
        #: Importance method tested ('cpi' or 'scpi'), when recorded.
        self.method = None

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
            if getattr(self, "method", None):
                meta.append(self.method.upper())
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
                "significant units, or results.summary() for a formatted report."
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
    :meth:`ExplanationResults.summary`.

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
        Results of :meth:`ExplanationResults.conf_int` with the same arguments.
    tables : list of pandas.DataFrame
        ``tables[0]`` the settings and ``tables[1]`` the results table.
    extra_txt : list of str
        Null hypothesis, decision rule and notes printed below the table.

    Examples
    --------
    >>> s = results.summary(alternative="greater")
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
        method = s.get("explainer", "")
        if s.get("method"):
            method += f" ({s['method'].upper()})"
        lines = [
            f"Method: {method}",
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
