"""
Result containers returned by fdfi explainers.

Values are read through explicit ``get_*()`` methods. The containers also
provide convenience methods and an informative printed summary.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import _validation as check

#: The two averagings of the counterfactual losses over the replacement
#: draws: 'cpi' applies the loss to each draw and averages (normalized CPI),
#: 'scpi' averages the counterfactual predictions and applies the loss
#: (Sobol-CPI).
AVERAGINGS = ("cpi", "scpi")


def _suffix(averaging: str) -> str:
    """Field-name suffix of an averaging: none for 'cpi', '_scpi' for 'scpi'."""
    return "" if averaging == "cpi" else "_scpi"


def contribution_fields(contributions: Dict[str, Tuple], n_folds: int = 1) -> Dict[str, Any]:
    """Estimates, standard deviations, standard errors and contributions.

    ``contributions`` maps an averaging to ``(ueifs_X, ueifs_Z)``, either of
    which may be None. The estimate is the mean of each column; the standard
    error divides its standard deviation by ``sqrt(n)``, or by
    ``sqrt(n (K - 1) / K)`` for rows held out from ``K = n_folds`` folds.
    """
    out = {}
    for averaging, spaces in contributions.items():
        for space, ueifs in zip("XZ", spaces):
            if ueifs is None:
                continue
            ueifs = np.asarray(ueifs, dtype=float)
            n = ueifs.shape[0]
            root_n = np.sqrt(n)
            if n_folds > 1:
                root_n *= np.sqrt((n_folds - 1) / n_folds)
            key = f"{space}{_suffix(averaging)}"
            out[f"phi_{key}"] = np.mean(ueifs, axis=0)
            out[f"std_{key}"] = np.std(ueifs, axis=0)
            # A standard error needs at least two observations.
            out[f"se_{key}"] = (
                np.std(ueifs, axis=0, ddof=1) / root_n
                if n >= 2 else np.full(ueifs.shape[1], np.nan)
            )
            out[f"ueifs_{key}"] = ueifs
    return out


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "summary_frame() returns a pandas DataFrame. Install pandas to use it "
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
        if key == "groups" and value is not None:
            value = tuple(value)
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
    with ``get_ueifs_X()`` and ``get_ueifs_Z()``.

    The results of an explainer hold both averagings of the counterfactual
    losses over the replacement draws, computed from the same draws:
    ``'cpi'`` (normalized CPI, the default) and ``'scpi'`` (Sobol-CPI). The
    getters, :meth:`summary_frame` and :meth:`conf_int` take
    ``averaging='cpi'`` or ``'scpi'``; ``averagings`` lists those available.
    ``n_folds`` is the number of cross-fitting folds the rows were held out
    from (1 when not cross-fitted, see :class:`~fdfi.explainers.CrossFitExplainer`).

    Inference is computed from the object itself: :meth:`conf_int` gives
    confidence intervals and tests, and its ``summary()`` a formatted table.
    It can be called any number of times with different settings (for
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
    >>> print(r2.conf_int(multitest_method="fdr_bh").summary())

    Both averagings:

    >>> r1.get_phi_X(), r1.get_phi_X(averaging="scpi")
    >>> r1.conf_int(), r1.conf_int(averaging="scpi")
    """

    def __init__(
        self,
        data: Dict[str, Any],
        explainer_name: str = "",
        n: Optional[int] = None,
        averagings: Sequence[str] = (),
        feature_names: Optional[Sequence] = None,
        evaluation_index=None,
        n_folds: int = 1,
        latent_names: Optional[Sequence] = None,
    ):
        if n is not None:
            check.integer(n, "n")
        check.integer(n_folds, "n_folds")
        averagings = tuple(averagings)
        for averaging in averagings:
            check.choice(averaging, "averaging", AVERAGINGS)
        # Incomplete records remain printable for diagnostics.
        values = data.get("phi_X")
        if values is not None and (np.ndim(values) != 1 or not len(values)):
            raise ValueError("phi_X must be a nonempty vector")
        d = len(values) if values is not None else 0
        for key, value in data.items():
            if value is not None and key.startswith(("phi_", "std_", "se_", "ueifs_")):
                shape = np.shape(value)
                expected = (d,)
                if key.startswith("ueifs_"):
                    expected = (n if n is not None else (shape[0] if shape else 0), d)
                if shape != expected:
                    raise ValueError(f"{key} must have shape {expected}, got {shape}")
        self.feature_names = check.labels(feature_names, d)
        #: Labels of the latent coordinates, or None for Z0, Z1, ...
        self.latent_names = check.labels(latent_names, d)
        self._data = _frozen_copy(data)
        self._evaluation_index = None
        if evaluation_index is not None:
            contributions = data.get("ueifs_X")
            if contributions is None:
                raise ValueError("evaluation_index requires per-observation contributions")
            pd = _require_pandas()
            index = (
                evaluation_index.copy(deep=True)
                if isinstance(evaluation_index, pd.Index)
                else pd.Index(evaluation_index, copy=True, tupleize_cols=False)
            )
            if len(index) != len(contributions):
                raise ValueError("evaluation_index must have one label per contribution row")
            self._evaluation_index = index
        self.explainer_name = explainer_name
        self.n = n
        #: Averagings held: ('cpi', 'scpi') for the results of an explainer,
        #: () for contributions of a single kind (see from_contributions).
        self.averagings = averagings
        #: Number of cross-fitting folds the rows were held out from (1 when
        #: not cross-fitted); standard errors use sqrt(n (K-1)/K) when K > 1.
        self.n_folds = n_folds

    @property
    def evaluation_index(self):
        """Row labels in contribution order, or None for arrays."""
        if self._evaluation_index is not None:
            return self._evaluation_index.copy(deep=True)
        return None

    def _averaging(self, averaging: str) -> str:
        """Check ``averaging`` against the averagings these results hold."""
        check.choice(averaging, "averaging", AVERAGINGS)
        if averaging != "cpi" and averaging not in self.averagings:
            raise ValueError(
                f"These results hold no averaging={averaging!r} contributions"
                + (
                    "; they hold contributions of a single kind (from_contributions)."
                    if not self.averagings else "."
                )
            )
        return averaging

    def _field(self, name: str, averaging: str = "cpi"):
        """The field ``name`` of ``averaging``; a missing field raises KeyError."""
        return self._data[name + _suffix(self._averaging(averaging))]

    def get_phi_X(self, averaging: str = "cpi") -> np.ndarray:
        """Return original-space importance estimates, for ``averaging`` 'cpi' or 'scpi'."""
        return self._field("phi_X", averaging)

    def get_phi_Z(self, averaging: str = "cpi") -> np.ndarray:
        """Return latent-space importance estimates, for ``averaging`` 'cpi' or 'scpi'."""
        return self._field("phi_Z", averaging)

    def get_se_X(self, averaging: str = "cpi") -> np.ndarray:
        """Return original-space standard errors, for ``averaging`` 'cpi' or 'scpi'."""
        return self._field("se_X", averaging)

    def get_se_Z(self, averaging: str = "cpi") -> np.ndarray:
        """Return latent-space standard errors, for ``averaging`` 'cpi' or 'scpi'."""
        return self._field("se_Z", averaging)

    def get_std_X(self, averaging: str = "cpi") -> np.ndarray:
        """Return original-space per-sample standard deviations, for ``averaging`` 'cpi' or 'scpi'."""
        return self._field("std_X", averaging)

    def get_std_Z(self, averaging: str = "cpi") -> np.ndarray:
        """Return latent-space per-sample standard deviations, for ``averaging`` 'cpi' or 'scpi'."""
        return self._field("std_Z", averaging)

    def get_ueifs_X(self, averaging: str = "cpi") -> np.ndarray:
        """Return original-space pseudo outcomes, shape (n, d), for ``averaging`` 'cpi' or 'scpi'."""
        return self._field("ueifs_X", averaging)

    def get_ueifs_Z(self, averaging: str = "cpi") -> np.ndarray:
        """Return latent-space pseudo outcomes, shape (n, d), for ``averaging`` 'cpi' or 'scpi'."""
        return self._field("ueifs_Z", averaging)

    @property
    def n_features(self) -> int:
        return len(self._data["phi_X"])

    def _names(self, target):
        if target == "Z":
            return self.latent_names or tuple(f"Z{i}" for i in range(self.n_features))
        return self.feature_names

    def _check_target(self, target: str) -> str:
        check.choice(target, "target", ("X", "Z"))
        return target

    def summary_frame(
        self,
        target: str = "X",
        feature_names: Optional[Sequence[str]] = None,
        sort: bool = False,
        averaging: str = "cpi",
    ):
        """
        Return importance estimates as a :class:`pandas.DataFrame` with
        columns ``estimate``, ``se`` and ``std``, one row per feature, for
        ``averaging`` 'cpi' (default) or 'scpi'.
        """
        pd = _require_pandas()
        t = self._check_target(target)
        phi = self._field(f"phi_{t}", averaging)
        se = self._field(f"se_{t}", averaging)
        std = self._field(f"std_{t}", averaging)
        check.boolean(sort, "sort")
        feature_names = (
            check.labels(feature_names, len(phi)) or self._names(t) or range(len(phi))
        )
        df = pd.DataFrame(
            {"estimate": phi, "se": se, "std": std},
            index=pd.Index(list(feature_names), name="feature", tupleize_cols=False),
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
        var_floor_method: str = "auto",
        var_floor_quantile: float = 0.95,
        margin: float = 0.0,
        margin_method: str = "relative",
        margin_quantile: float = 0.95,
        margin_fraction: float = 0.01,
        alternative: str = "two-sided",
        verbose: bool = False,
        averaging: str = "cpi",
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

            - ``dict``: ``{group_name: features}``, with integer column
              indices (always positions) or feature names, e.g.
              ``{"vitals": ["LB", "AC"]}``.
            - a vector of *d* group labels: a NumPy array or a list in feature
              order, or a pandas Series indexed by the feature names.
            - ``pandas.DataFrame``: binary indicator matrix (features x
              groups), indexed by the feature names (aligned by name, in any
              order) or by positions.

            With ``target='Z'``, groups name latent coordinates by their
            labels, ``Z0``, ``Z1``, ... or the ``latent_names`` given to the
            explainer, or by position; latent coordinates are not paired one
            to one with features.
        threshold_null : bool, default=True
            Zero out per-feature uncentered UEIFs with negative mean before summing.
        multitest_method : str, optional
            Multiple testing correction method. Supports methods from
            ``statsmodels.stats.multitest.multipletests``, e.g., 'bonferroni',
            'holm', 'fdr_bh' (Benjamini-Hochberg), 'fdr_by'.
        var_floor_c : float, default=0.1
            Constant of the fixed variance floor ``var_floor_c / sqrt(n)``.
        var_floor_method : str, default='auto'
            Floor added to the squared standard errors: 'none', 'mixture' (a
            quantile of a two-component mixture fitted to the standard errors)
            or 'fixed'. 'auto' uses no floor with the relative margin when the
            total importance is significantly positive at level ``alpha``, and
            'mixture' otherwise. The floor guards tests whose
            margin can be at or near zero, where the influence function of a
            quadratic functional degenerates and Wald inference is not valid.
        var_floor_quantile : float, default=0.95
            Quantile for the 'mixture' variance floor method.
        margin : float, default=0.0
            Margin ``m`` of the null hypothesis ``H0: phi <= m`` when
            ``margin_method='fixed'``.
        margin_method : str, default='relative'
            How ``m`` is set. 'relative' tests whether a unit carries more
            than the fraction ``margin_fraction`` of the total importance:
            ``m = c * total``, where the total is the sum of the estimates of
            all features, with negative estimates set to zero. The standard
            error, interval and z-statistic of each unit are those of
            ``phi_u - m``, computed from the pseudo outcomes of each
            observation, so they include the sampling error of ``m``. When the
            total is clearly positive, Wald inference is regular at the null
            boundary ``phi_u = m > 0`` and no variance floor is needed; when it
            is not, ``m`` is near zero and 'auto' adds the mixture floor. 'fixed' uses ``margin``, prespecified
            on the scale of the importance. 'gap' and 'mixture' choose ``m``
            from the estimates (the top of the cluster of small estimates, by
            the largest log-scale gap or a two-component mixture); 'auto'
            uses 'gap' with fewer than 30 units and 'mixture' otherwise. A
            margin chosen from the estimates is exploratory: the intervals
            and p-values do not account for its selection, and under the gap
            rule the unit whose estimate equals ``m`` has z-statistic 0.
        margin_quantile : float, default=0.95
            Quantile for the 'mixture' margin method.
        margin_fraction : float, default=0.01
            Fraction ``c`` of the total importance for the relative margin,
            strictly between 0 and 1.
        alternative : str, default='two-sided'
            Interval type ('two-sided', 'greater', or 'less'). With
            'two-sided' and 'greater', a unit is significant when its interval
            lies above ``m``, testing ``H0: phi <= m``; the two-sided p-value
            is ``min(1, 2 * P(Z > zscore))``, which is below ``alpha`` exactly
            when the two-sided interval lies above ``m``. With 'less', it is
            significant when its interval lies below ``m``. The intervals are
            for ``phi``; compare them with ``m``, not with 0. With the
            relative margin, their half-width uses the standard error of
            ``phi_u - m``; with a large ``margin_fraction``, use them only for
            that comparison.
        verbose : bool, default=False
            Whether to print debug information.
        averaging : {'cpi', 'scpi'}, default='cpi'
            Averaging of the counterfactual losses over the replacement
            draws: 'cpi' applies the loss to each draw and averages
            (normalized CPI), 'scpi' averages the counterfactual predictions
            and then applies the loss (Sobol-CPI).

        Returns
        -------
        ConfIntResults
            Inference results, one value per feature or group, with
            ``get_*()`` accessors, ``summary_frame()`` and ``significant()``. The
            settings used are in ``settings``, and ``summary()`` gives a
            formatted table.

        Examples
        --------
        >>> results = explainer(X_test, y=y_test)
        >>> ci = results.conf_int(alpha=0.05, alternative="greater")
        >>> ci.get_score(), ci.get_pvalue()
        >>> results.conf_int(alpha=0.1)            # another level, same data
        >>> results.conf_int(groups={"a": [0, 1], "b": [2]}, target="Z")
        """
        # Imported here: fdfi.inference imports this module.
        from .inference import group_contributions, relative_margin, wald_inference

        target = self._check_target(target)
        suffix = _suffix(self._averaging(averaging))
        if f"phi_{target}" not in self._data:
            raise ValueError(
                f"These results hold no {target}-space estimates"
                + (
                    "; cross-fitted flows trained on each fold define unrelated "
                    "latent coordinates (pass a shared flow_model to keep them)."
                    if target == "Z" and "cross-fitted" in self.explainer_name
                    else "."
                )
            )
        check.boolean(threshold_null, "threshold_null")
        n = self.n or 0
        if n < 2:
            raise ValueError("conf_int() needs at least two explained observations.")
        relative = None
        if groups is not None or margin_method == "relative":
            # Group standard errors and the relative margin need the pseudo
            # outcomes of each observation.
            try:
                ueifs = self._data[f"ueifs_{target}{suffix}"]
            except KeyError as exc:
                reason = "These results hold no pseudo outcomes of each observation."
                if groups is None:
                    reason += (
                        " The default margin_method='relative' needs them; pass "
                        "a prespecified margin with margin_method='fixed'."
                    )
                raise ValueError(reason) from exc
            root_n = np.sqrt(ueifs.shape[0])
            if self.n_folds > 1:
                root_n *= np.sqrt((self.n_folds - 1) / self.n_folds)
        if groups is not None:
            # Latent coordinates are not paired one to one with features, so
            # latent groups use the latent labels (Z0, Z1, ... or latent_names).
            names, units = group_contributions(
                ueifs, groups, threshold_null, self._names(target)
            )
            phi_hat = units.mean(axis=0)
            se_raw = units.std(axis=0, ddof=1) / root_n
        else:
            names = None
            phi_hat = self._data[f"phi_{target}{suffix}"]
            se_raw = self._data[f"se_{target}{suffix}"]
            units = ueifs if margin_method == "relative" else None
        if margin_method == "relative":
            relative = relative_margin(ueifs, units, margin_fraction, root_n)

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
            margin_fraction=margin_fraction,
            alternative=alternative,
            target=target,
            feature_names=self._names(target) if groups is None else None,
            verbose=verbose,
            relative=relative,
        )
        ci.settings["explainer"] = self.explainer_name
        ci.settings["averaging"] = averaging if self.averagings else None
        if groups is not None:
            ci.settings["threshold_null"] = threshold_null
        return ci

    @classmethod
    def from_contributions(
        cls,
        ueifs: np.ndarray,
        n_folds: int = 1,
        feature_names: Optional[Sequence] = None,
        evaluation_index=None,
        name: str = "",
    ) -> "ExplanationResults":
        """Results from per-observation contributions computed elsewhere.

        For contributions of a feature-importance method outside the
        explainers of this package, so that they are tested with the same
        :meth:`conf_int`. The estimate of a feature is the mean of its
        column. The results hold one kind of contributions, in the original
        space only.

        Parameters
        ----------
        ueifs : numpy.ndarray of shape (n, d)
            Per-observation contributions (uncentered UEIFs); finite, with
            ``n >= 2``.
        n_folds : int, default=1
            Number of cross-fitting folds the rows were held out from; with
            ``K > 1``, standard errors use ``sqrt(n (K - 1) / K)``.
        feature_names : sequence of str, optional
            One name per column; by default the columns of a data frame.
        evaluation_index : sequence, optional
            One label per row; by default the index of a data frame.
        name : str, default=''
            Name of the method, shown in summaries.

        Examples
        --------
        >>> results = ExplanationResults.from_contributions(ueifs, n_folds=2)
        >>> results.conf_int(alternative="greater").summary()
        """
        if hasattr(ueifs, "columns"):
            if feature_names is None:
                feature_names = check.columns(ueifs, "ueifs")
            if evaluation_index is None:
                evaluation_index = ueifs.index
        ueifs = check.matrix(ueifs, "ueifs")
        if ueifs.shape[0] < 2:
            raise ValueError("ueifs needs at least two rows")
        check.integer(n_folds, "n_folds")
        return cls(
            contribution_fields({"cpi": (ueifs, None)}, n_folds=n_folds),
            explainer_name=name,
            n=ueifs.shape[0],
            feature_names=feature_names,
            evaluation_index=evaluation_index,
            n_folds=n_folds,
        )

    def __repr__(self) -> str:
        try:
            head = "ExplanationResults"
            meta = []
            if getattr(self, "explainer_name", ""):
                meta.append(self.explainer_name)
            averagings = getattr(self, "averagings", ())
            if averagings:
                meta.append(" and ".join(a.upper() for a in averagings))
            if getattr(self, "n_folds", 1) > 1 and "fold" not in self.explainer_name:
                meta.append(f"{self.n_folds} folds")
            if getattr(self, "n", None) is not None:
                meta.append(f"n = {self.n} samples")
            if "phi_X" in self._data:
                meta.append(f"d = {self.n_features} features")
            lines = [head + (f" ({', '.join(meta)})" if meta else "")]
            lines.append(self._repr_getters())
            if "phi_X" in self._data and "se_X" in self._data:
                k = min(5, self.n_features)
                label = ", CPI" if len(averagings) > 1 else ""
                lines.append(f"  Top {k} features (X-space{label}):")
                phi, se = self._data["phi_X"], self._data["se_X"]
                for j in np.argsort(-phi, kind="stable")[:k]:
                    lines.append(
                        f"    feature {self.feature_names[j] if self.feature_names else j}: "
                        f"{phi[j]:.4f} (se {se[j]:.4f})"
                    )
            lines.append(
                "  Use .summary_frame() for the full table; .conf_int() for inference."
            )
            if len(averagings) > 1:
                lines.append(
                    "  These are for CPI; pass averaging='scpi' to the getters, "
                    "summary_frame() and conf_int() for SCPI."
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
    when ``groups`` was given, in the order of ``names``.
    ``get_pvalue_adj()`` returns ``None`` without multiple testing. Other
    getters raise ``KeyError`` for unavailable fields. The arrays are copied
    when the object is created and are read-only.

    The dictionary ``settings`` holds the settings with a single value:
    ``explainer``, ``averaging`` ('cpi' or 'scpi'; None for contributions from
    ``from_contributions``), ``target``, ``alpha``,
    ``alternative``, ``multitest_method``, ``margin`` (the ``m`` of
    ``H0: phi <= m``), ``margin_method`` (the rule that set it: 'relative',
    'fixed', 'gap' or 'mixture'), ``margin_quantile``, ``margin_fraction``
    (the fraction of the total importance, or ``None`` for the other rules),
    ``var_floor_method`` ('none', 'mixture' or 'fixed'),
    ``var_floor_c``, ``var_floor_quantile`` and ``threshold_null`` (``None``
    without ``groups``). ``summary()`` gives a formatted table.
    """

    def __init__(
        self,
        data: Dict[str, Any],
        settings: Optional[Dict[str, Any]] = None,
        feature_names: Optional[Sequence] = None,
    ):
        # Incomplete records remain printable for diagnostics.
        values = data.get("score")
        if values is not None and (np.ndim(values) != 1 or not len(values)):
            raise ValueError("score must be a nonempty vector")
        d = len(values) if values is not None else 0
        for key in (
            "se",
            "ci_lower",
            "ci_upper",
            "ranking",
            "reject_null",
            "pvalue",
            "pvalue_adj",
            "zscore",
            "groups",
        ):
            if data.get(key) is None:
                continue
            if key == "groups":
                if isinstance(data[key], str) or len(data[key]) != d:
                    raise ValueError(f"groups must contain one name per unit ({d})")
            elif np.shape(data[key]) != (d,):
                raise ValueError(f"{key} must contain one entry per unit ({d})")
        self.feature_names = check.labels(feature_names, d)
        self._data = _frozen_copy(data)
        #: Settings of the inference with a single value.
        self.settings = dict(settings or {})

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
        """Return signed z-statistics; infinite for a unit with zero standard
        error and an estimate other than the margin."""
        return self._data["zscore"]

    def get_pvalue_adj(self) -> Optional[np.ndarray]:
        """Return adjusted p-values, or None without multiple testing."""
        return self._data.get("pvalue_adj")

    def get_reject_null(self) -> np.ndarray:
        """Return the boolean null-rejection decisions."""
        return self._data["reject_null"]

    def _null_hypothesis(self) -> Tuple[str, str]:
        """Return the null hypothesis line and the decision rule line."""
        margin = self.settings["margin"]
        method = self.settings["margin_method"]
        fraction = self.settings.get("margin_fraction")
        if method == "relative":
            how = f"{100 * fraction:g}% of the total importance"
            if fraction > 0:
                how += f", {margin / fraction:.4f}"
        elif method != "fixed":
            how = f"{method} rule, chosen from the estimates"
        else:
            how = "fixed"
        m_str = "0" if margin == 0 else f"{margin:.4f}"
        h0 = "phi >= m" if self.settings["alternative"] == "less" else "phi <= m"
        if self.settings["multitest_method"]:
            rule = (
                "A unit is significant when its adjusted p-value is below "
                f"{self.settings['alpha']}."
            )
        elif self.settings["alternative"] == "less":
            rule = "A unit is significant when its upper bound is below m."
        else:
            rule = "A unit is significant when its lower bound exceeds m."
        return f"H0: {h0}, m = {m_str} ({how})", rule

    @property
    def names(self) -> list:
        """Feature labels or indices, latent coordinates, or group names."""
        if self._data.get("groups") is not None:
            return list(self._data["groups"])
        return list(self.feature_names or range(len(self.get_score())))

    def significant(self) -> list:
        """Labels of units with ``reject_null``."""
        names = self.names
        return [names[i] for i in np.flatnonzero(np.asarray(self.get_reject_null()))]

    def summary_frame(self, feature_names: Optional[Sequence[str]] = None):
        """Return the inference table as a :class:`pandas.DataFrame`.

        The margin ``m`` that every unit is tested against is in
        ``settings["margin"]``.
        """
        pd = _require_pandas()
        names = check.labels(feature_names, len(self.get_score())) or self.names
        lower, upper = self.get_ci()
        cols = {
            "estimate": self.get_score(),
            "se": self.get_se(),
            "ci_lower": lower,
            "ci_upper": upper,
            "zscore": self.get_zscore(),
            "pvalue": self.get_pvalue(),
        }
        if self.get_pvalue_adj() is not None:
            cols["pvalue_adj"] = self.get_pvalue_adj()
        cols["reject_null"] = self.get_reject_null()
        cols["ranking"] = self.get_ranking()
        label = "group" if self._data.get("groups") is not None else "feature"
        return pd.DataFrame(
            cols, index=pd.Index(names, name=label, tupleize_cols=False)
        )

    _SUMMARY_SETTINGS = ("alpha", "alternative", "multitest_method", "margin", "margin_method")

    def _require_settings(self, what: str, keys: Sequence[str] = _SUMMARY_SETTINGS) -> None:
        """Raise a clear error when settings that ``what`` reads are missing."""
        missing = [key for key in keys if key not in self.settings]
        if missing:
            raise ValueError(
                f"{what} needs the settings recorded by conf_int(), but "
                f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
                "missing; create ConfIntResults with results.conf_int(), or pass "
                "these settings to its constructor."
            )

    def summary(self) -> "FeatureImportanceSummary":
        """Return these results as a formatted table.

        Nothing is computed again. ``print()`` shows the table, and
        ``as_text()``, ``as_latex()`` and ``as_html()`` export it. The
        settings and the results are in its ``settings`` and ``table``.
        """
        relative = self.settings.get("margin_method") == "relative"
        self._require_settings(
            "summary()",
            self._SUMMARY_SETTINGS + (("margin_fraction",) if relative else ()),
        )
        return FeatureImportanceSummary(self)

    def __repr__(self) -> str:
        try:
            n_units = len(self.get_score())
            unit = "groups" if self._data.get("groups") is not None else "features"
            n_sig = int(np.sum(np.asarray(self.get_reject_null())))
            meta = []
            settings = self.settings
            if settings.get("averaging"):
                meta.append(settings["averaging"].upper())
            if settings["target"] is not None:
                meta.append(f"target {settings['target']}")
            meta.append(f"alpha = {settings['alpha']}")
            meta.append(settings["alternative"])
            lines = [f"ConfIntResults ({', '.join(meta)})"]
            lines.append(self._repr_getters())
            lines.append(f"  Units: {n_units} {unit} | significant: {n_sig}")
            null, rule = self._null_hypothesis()
            lines.append(
                f"  {null} | multiple testing: "
                f"{settings['multitest_method'] or 'none'}"
            )
            lines.append(f"  {rule}")
            lines.append(
                "  Use .summary_frame() for the full table, .significant() for the "
                "significant units, or .summary() for a formatted report."
            )
            return "\n".join(lines)
        except Exception:
            text = f"{type(self).__name__} ({len(getattr(self, '_data', {}))} fields)"
            if hasattr(self, "_data"):
                text += "\n" + self._repr_getters()
            return text


_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    # Other glyphs in the default font encoding (OT1).
    "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
    # An option of the preceding line break when they start a row.
    "[": "{[}", "*": "{*}",
}


def _latex_escape(text: str) -> str:
    # One pass, so that the braces of an inserted command are not escaped.
    return "".join(_LATEX_SPECIAL.get(char, char) for char in text)


def _html_escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


class FeatureImportanceSummary:
    """
    Formatted table of inference results, returned by
    :meth:`ConfIntResults.summary`.

    ``print()`` shows the table, and ``as_text()``, ``as_latex()`` and
    ``as_html()`` export it. ``settings`` and ``table`` give the settings and
    the results of the inference. They are read from the
    :class:`ConfIntResults`, and nothing is computed again.

    Examples
    --------
    >>> ci = results.conf_int(alternative="greater")
    >>> print(ci.summary())
    >>> ci.summary().settings["margin"]
    >>> ci.summary().table["pvalue"]
    >>> ci.summary().as_latex()
    """

    #: Signs printed next to p-values, as in R and statsmodels.
    SIGNIF_CODES = "Signif. codes:  0 '***' 0.01 '**' 0.05 '*' 0.1 ' ' 1"

    def __init__(
        self,
        ci: ConfIntResults,
        title: str = "Feature Importance Results",
    ):
        self._ci = ci
        self.title = title
        self._notes = list(ci._null_hypothesis())
        if ci.settings.get("margin_method") == "relative":
            self._notes.append("Std Err and bounds include the sampling error of m.")
        if ci._data.get("floor_fallback"):
            self._notes.append(
                "The total importance is not significantly positive, so the "
                "mixture variance floor is used."
            )
        if len(ci._data.get("margin_units", ())):
            self._notes.append("(m) The estimate of this unit is m, so its z is 0.")

    @property
    def settings(self) -> Dict[str, Any]:
        """Settings of the inference, as in :attr:`ConfIntResults.settings`."""
        return dict(self._ci.settings)

    @property
    def table(self):
        """Results as a :class:`pandas.DataFrame`, as returned by
        :meth:`ConfIntResults.summary_frame`."""
        return self._ci.summary_frame()

    # ------------------------------------------------------------------
    # Table contents
    # ------------------------------------------------------------------
    def _pvalues(self) -> np.ndarray:
        ci = self._ci
        return ci.get_pvalue_adj() if ci.settings["multitest_method"] else ci.get_pvalue()

    def _pvalue_label(self) -> Tuple[str, str]:
        if self._ci.settings["multitest_method"]:
            return "pvalue_adj", "Adj P-val"
        return "pvalue", "P-value"

    def _stars(self) -> List[str]:
        return [
            "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
            for p in self._pvalues()
        ]

    def _unit_names(self) -> List[str]:
        ci = self._ci
        marked = set(np.asarray(ci._data.get("margin_units", ())).tolist())
        return [
            f"{name} (m)" if i in marked else str(name)
            for i, name in enumerate(ci.names)
        ]

    def _unit_label(self) -> str:
        return "Group" if self._ci._data.get("groups") is not None else "Feature"

    def _columns(self) -> List[Tuple[str, str, np.ndarray]]:
        """(key, printed label, values) of the numeric columns."""
        ci = self._ci
        lower, upper = ci.get_ci()
        key, label = self._pvalue_label()
        return [
            ("estimate", "Estimate", ci.get_score()),
            ("se", "Std Err", ci.get_se()),
            ("ci_lower", "CI Lower", lower),
            ("ci_upper", "CI Upper", upper),
            ("zscore", "z", ci.get_zscore()),
            (key, label, self._pvalues()),
        ]

    def _settings_lines(self) -> List[str]:
        s = self._ci.settings
        lines = []
        if s.get("explainer"):  # None for contributions from outside an explainer
            method = f" ({s['averaging'].upper()})" if s.get("averaging") else ""
            lines.append(f"Method: {s['explainer']}{method}")
        lines += [
            f"Number of units: {len(self._ci.names)}",
            f"Significance level: {s['alpha']}",
            f"Alternative: {s['alternative']}",
        ]
        if s["multitest_method"]:
            lines.append(f"Multiple testing: {s['multitest_method']}")
        return lines

    def _significant_line(self) -> str:
        return f"Significant units: {len(self._ci.significant())} / {len(self._ci.names)}"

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
        lines += self._notes[:2]
        lines += ["-" * width, header, "-" * width]
        stars = self._stars()
        for i, name in enumerate(names):
            row = " ".join(cell(key, values[i]) for key, _, values in cols)
            lines.append(f"{name:<{w}} {row} {stars[i]:>4}")
        lines.append("=" * width)
        lines.append(self._significant_line())
        lines += self._notes[2:]
        lines += ["---", self.SIGNIF_CODES, "=" * width]
        return "\n".join(lines)

    def as_latex(self) -> str:
        """Return the summary as a LaTeX table (uses ``booktabs``)."""

        def cell(key: str, value: float) -> str:
            if np.isnan(value):
                return "NaN"
            if np.isinf(value):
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
        notes = [self._significant_line() + "."] + self._notes
        lines.append(r"\par\smallskip{\footnotesize "
                     + r" \\ ".join(_latex_escape(t) for t in notes) + "}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def as_html(self) -> str:
        """Return the summary as an HTML table."""

        def cell(key: str, value: float) -> str:
            if np.isnan(value):
                return "nan"
            if np.isinf(value):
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
        notes = [self._significant_line()] + self._notes + [self.SIGNIF_CODES]
        out += [f"<p>{_html_escape(t)}</p>" for t in notes]
        return "\n".join(out)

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
