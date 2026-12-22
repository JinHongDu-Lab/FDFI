"""
Wald inference for feature importance.

:meth:`ExplanationResults.conf_int <fdfi.results.ExplanationResults.conf_int>`
and :func:`conf_int` share this code. :func:`conf_int` applies the same tests to
per-observation contributions computed outside an explainer, for example in a
user-written cross-fitting loop or by another importance estimator.
"""

import warnings
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from .results import ConfIntResults
from . import _validation as check
from .utils import TwoComponentMixture

# From this many units, ``margin_method='auto'`` uses the mixture rule; below,
# the gap rule.
MARGIN_MIXTURE_MIN_UNITS = 30

_ALTERNATIVES = ("two-sided", "greater", "less")
_MARGIN_METHODS = ("relative", "auto", "mixture", "gap", "fixed")
_VAR_FLOOR_METHODS = ("auto", "none", "mixture", "fixed")


def normalize_groups(
    groups: Union[dict, np.ndarray, Any], d: int, feature_names=None
) -> dict:
    """Return ``{group_name: array of feature indices}`` for ``groups``.

    ``groups`` is a dict ``{name: indices}``, a 1-D array of ``d`` group
    labels, or a binary pandas DataFrame (features x groups).
    """
    check.integer(d, "d")
    if isinstance(groups, dict):
        result = {}
        for key, indices in groups.items():
            idx = np.asarray(indices)
            if (
                idx.ndim != 1
                or not idx.size
                or idx.dtype.kind not in "iu"
                or any(isinstance(i, (bool, np.bool_)) for i in indices)
            ):
                raise ValueError(
                    f"groups[{key!r}] must be a nonempty vector of integer indices"
                )
            if idx.min() < 0 or idx.max() >= d:
                raise ValueError(
                    f"groups[{key!r}] indices must be in [0, {d}), got {idx}"
                )
            if len(np.unique(idx)) != len(idx):
                raise ValueError(f"groups[{key!r}] contains duplicate indices")
            result[key] = idx
    elif isinstance(groups, np.ndarray):
        if groups.shape != (d,):
            raise ValueError(
                f"groups must have one label per feature ({d}), got {groups.shape}"
            )
        if groups.dtype.kind in "fc" and not np.isfinite(groups).all():
            raise ValueError("groups contains missing or nonfinite labels")
        try:
            labels = np.unique(groups)
            result = {label: np.flatnonzero(groups == label) for label in labels}
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "groups must contain comparable, nonmissing labels"
            ) from exc
        if any(label is None for label in labels):
            raise ValueError("groups contains missing labels")
    elif hasattr(groups, "columns"):
        names = check.columns(groups, "groups")
        if len(groups) != d or not groups.index.is_unique:
            raise ValueError(
                f"groups must have {d} unique feature rows, got {groups.shape}"
            )
        if feature_names is not None and tuple(groups.index) != tuple(range(d)):
            check.check_columns(
                tuple(groups.index), tuple(feature_names), "groups index"
            )
        membership = check.numeric(groups, "groups")
        if not np.isin(membership, [0, 1]).all():
            raise ValueError("groups membership must be binary (0 or 1)")
        result = {key: np.flatnonzero(col) for key, col in zip(names, membership.T)}
    else:
        raise TypeError(
            f"groups must be dict, 1D array, or DataFrame, got {type(groups)}"
        )
    if not result or any(not len(idx) for idx in result.values()):
        raise ValueError("groups must contain at least one group and no empty groups")
    return result


def group_contributions(
    ueifs: np.ndarray,
    groups: Union[dict, np.ndarray, Any],
    threshold_null: bool,
    feature_names=None,
) -> Tuple[list, np.ndarray]:
    """Group names and the ``(n, k)`` per-observation contributions of groups.

    A group's contribution is the sum of its features' contributions; with
    ``threshold_null``, a feature whose mean contribution is negative
    contributes zero.
    """
    check.boolean(threshold_null, "threshold_null")
    if feature_names is None:
        feature_names = check.columns(ueifs, "ueifs")
    ueifs = check.matrix(ueifs, "ueifs", min_rows=2)
    names, columns = [], []
    for name, indices in normalize_groups(
        groups, ueifs.shape[1], feature_names
    ).items():
        ueifs_g = ueifs[:, indices].copy()
        if threshold_null:
            ueifs_g[:, ueifs_g.mean(axis=0) < 0] = 0
        names.append(name)
        columns.append(ueifs_g.sum(axis=1))
    # Column-major, so that each group's column is contiguous and its mean and
    # standard deviation are summed in the same order as for a single vector.
    return names, np.asfortranarray(np.column_stack(columns))


def group_scores(
    ueifs: np.ndarray,
    groups: Union[dict, np.ndarray, Any],
    threshold_null: bool,
    root_n: float,
    feature_names=None,
) -> Tuple[list, np.ndarray, np.ndarray]:
    """Group names, estimates and raw standard errors from contributions.

    The contributions of groups are those of :func:`group_contributions`. The
    standard error is the sample standard deviation divided by ``root_n``.
    """
    check.real(root_n, "root_n", positive=True)
    names, summed = group_contributions(ueifs, groups, threshold_null, feature_names)
    return names, summed.mean(axis=0), summed.std(axis=0, ddof=1) / root_n


def relative_margin(
    ueifs: np.ndarray,
    unit_contributions: np.ndarray,
    margin_fraction: float,
    root_n: float,
) -> Tuple[float, np.ndarray, float]:
    """Margin ``m = c * total``, standard errors of ``phi_u - m`` and the
    z-statistic of the total.

    The total importance is the sum of the estimates of all features, with
    negative estimates set to zero; its contribution is the sum of the
    contributions of those features. The standard error of each unit's
    ``phi_u - m`` comes from the per-observation contrast ``psi_u - c *
    psi_total``, so it includes the sampling error of ``m``.

    Parameters
    ----------
    ueifs : numpy.ndarray of shape (n, d)
        Per-observation contributions of all features.
    unit_contributions : numpy.ndarray of shape (n, k)
        Per-observation contributions of the tested units (features or
        groups).
    margin_fraction : float
        The fraction ``c``, strictly between 0 and 1.
    root_n : float
        Divisor of the sample standard deviation, ``sqrt(n)`` or its
        cross-fitted version.

    Returns
    -------
    tuple
        ``(m, se, total_z)``. The null boundary ``phi_u = m`` lies away from
        zero only when the total is positive; ``total_z``, the sum of the
        estimates of all features over its standard error, tells whether it
        is clearly so.
    """
    check.probability(margin_fraction, "margin_fraction")
    check.real(root_n, "root_n", positive=True)
    ueifs = check.matrix(ueifs, "ueifs", min_rows=2)
    units = check.matrix(unit_contributions, "unit_contributions", min_rows=2)
    if len(units) != len(ueifs):
        raise ValueError("ueifs and unit_contributions must have the same rows")
    total = ueifs[:, ueifs.mean(axis=0) >= 0].sum(axis=1)
    contrast = units - margin_fraction * total[:, None]
    # Whether the total is clearly positive is tested on the sum over all
    # features: keeping only nonnegative means would bias it upward.
    plain = ueifs.sum(axis=1)
    total_se = plain.std(ddof=1) / root_n
    total_z = float(plain.mean() / total_se) if total_se > 0 else (
        np.inf if plain.mean() > 0 else 0.0
    )
    return (
        float(margin_fraction * total.mean()),
        contrast.std(axis=0, ddof=1) / root_n,
        total_z,
    )


def _stabilized_se(
    se_raw: np.ndarray,
    n: int,
    var_floor_c: float,
    var_floor_method: str,
    var_floor_quantile: float,
) -> np.ndarray:
    """Combine the raw standard errors with the variance floor."""
    if var_floor_method == "none":
        return se_raw
    if var_floor_method == "mixture":
        floor = TwoComponentMixture().fit(se_raw[np.isfinite(se_raw)]).quantile(
            var_floor_quantile, "smaller"
        )
    else:
        if var_floor_c <= 0:
            return se_raw
        floor = var_floor_c / np.sqrt(n)
    return np.sqrt(se_raw**2 + floor**2)


def _gap_margin(phi_hat: np.ndarray, verbose: bool = False) -> float:
    """Largest-gap margin: split null and signal scores at the largest
    multiplicative jump (gap on the log scale).

    Log-transformed scores make a jump from 0.03 to 0.57 (about 19x) dominate a
    jump from 3.6 to 6.2 (about 1.7x). The margin is the score at the top of
    the lower cluster, and at least zero, as for the mixture rule (null scores
    estimate zero and can be negative).
    """
    # NaN scores (e.g. a constant feature) cannot be ranked; ignore them.
    vals = np.sort(np.asarray(phi_hat, dtype=float)[np.isfinite(phi_hat)])
    if len(vals) < 2:
        return 0.0
    # Work in log-space above a floor. A negative score is pure noise, so its
    # magnitude sets the floor and scores within it share one level; otherwise
    # a small fraction of the smallest positive score handles zeros.
    if vals[0] < 0:
        floor = -vals[0]
    elif np.any(vals > 0):
        floor = max(vals[vals > 0].min() * 1e-2, 1e-12)
    else:
        floor = 1e-12
    log_gaps = np.diff(np.log(np.maximum(vals, floor)))
    k = int(np.argmax(log_gaps))  # index of the lower-side element
    margin = max(float(vals[k]), 0.0)  # top of the null cluster
    if verbose:
        print(
            f"[margin] gap: sorted phi range [{vals[0]:.4f}, {vals[-1]:.4f}], "
            f"largest log-gap between rank {k} ({vals[k]:.4f}) and {k+1} "
            f"({vals[k+1]:.4f}), ratio={np.exp(log_gaps[k]):.1f}x, "
            f"margin={margin:.4f}"
        )
    return margin


def _select_margin(
    phi_hat: np.ndarray,
    margin: float,
    margin_method: str,
    margin_quantile: float,
    verbose: bool,
) -> Tuple[float, str]:
    """Return ``(margin, method used)`` for the rules other than 'relative'."""
    method = margin_method
    if method == "auto":
        d = len(phi_hat)
        method = "gap" if d < MARGIN_MIXTURE_MIN_UNITS else "mixture"
        if verbose:
            print(f"[margin] method=auto -> {method} ({d} units)")
    if method == "fixed":
        if verbose:
            print(f"[margin] method=fixed, margin={margin:.4f}")
        return float(margin), "fixed"
    if method == "gap":
        return _gap_margin(phi_hat, verbose), "gap"
    mixture = TwoComponentMixture().fit(phi_hat[np.isfinite(phi_hat)])
    margin = max(float(mixture.quantile(margin_quantile, "smaller")), 0.0)
    if verbose:
        print(
            f"[margin] mixture: means={mixture.means_.round(4)}, "
            f"weights={mixture.weights_.round(3)}, margin={margin:.4f}"
        )
    return margin, "mixture"


def wald_inference(
    phi_hat: np.ndarray,
    se_raw: np.ndarray,
    n: int,
    alpha: float = 0.05,
    groups: Optional[Sequence] = None,
    multitest_method: Optional[str] = None,
    var_floor_c: float = 0.1,
    var_floor_method: str = "auto",
    var_floor_quantile: float = 0.95,
    margin: float = 0.0,
    margin_method: str = "auto",
    margin_quantile: float = 0.95,
    margin_fraction: float = 0.01,
    alternative: str = "two-sided",
    target: Optional[str] = None,
    verbose: bool = False,
    feature_names: Optional[Sequence] = None,
    relative: Optional[Tuple[float, np.ndarray, float]] = None,
) -> ConfIntResults:
    """Wald intervals and tests from estimates and raw standard errors.

    See :meth:`ExplanationResults.conf_int <fdfi.results.ExplanationResults.conf_int>` for the
    arguments. ``n`` is the number of observations behind the estimates, used
    by the fixed variance floor ``var_floor_c / sqrt(n)``; ``groups`` holds the
    unit names of group-level results.

    The relative margin needs the per-observation contributions, which this
    function does not see: with ``margin_method='relative'``, pass
    ``relative=(m, se, total_z)`` from :func:`relative_margin`, where ``se``
    holds the standard errors of ``phi_hat - m``; :func:`conf_int` and
    :meth:`ExplanationResults.conf_int` do this. Without contributions the
    default here is ``margin_method='auto'``.
    """
    check.integer(n, "n", 2)
    check.probability(alpha, "alpha")
    check.probability(margin_quantile, "margin_quantile")
    check.probability(var_floor_quantile, "var_floor_quantile")
    check.probability(margin_fraction, "margin_fraction")
    check.real(margin, "margin")
    check.real(var_floor_c, "var_floor_c")
    check.choice(alternative, "alternative", _ALTERNATIVES)
    check.choice(margin_method, "margin_method", _MARGIN_METHODS)
    check.choice(var_floor_method, "var_floor_method", _VAR_FLOOR_METHODS)
    if target is not None:
        check.choice(target, "target", ("X", "Z"))
    if multitest_method is not None and not isinstance(multitest_method, str):
        raise ValueError("multitest_method must be a statsmodels method name or None")
    phi_hat = check.numeric(phi_hat, "phi_hat").astype(float, copy=False)
    se_raw = check.numeric(se_raw, "se_raw")
    if phi_hat.ndim != 1 or not phi_hat.size or se_raw.shape != phi_hat.shape:
        raise ValueError("phi_hat and se_raw must be nonempty vectors of equal length")
    if (se_raw < 0).any():
        raise ValueError("se_raw must contain nonnegative standard errors")
    if groups is not None and (
        isinstance(groups, str)
        or not hasattr(groups, "__len__")
        or len(groups) != len(phi_hat)
    ):
        raise ValueError("groups must have one name per estimate")
    if margin != 0 and margin_method != "fixed":
        warnings.warn(
            f"margin={margin} is ignored because margin_method="
            f"{margin_method!r} chooses the margin; pass margin_method='fixed' "
            "to test against it.",
            UserWarning,
            stacklevel=3,
        )
    if margin_method == "relative" and relative is None:
        raise ValueError(
            "margin_method='relative' needs the per-observation "
            "contributions: use conf_int() or ExplanationResults.conf_int(), "
            "or choose another margin_method."
        )
    # The floor guards tests whose margin can be at or near zero, where the
    # influence function of a quadratic functional degenerates. The relative
    # margin keeps the null boundary away from zero, and needs no floor, when
    # the total importance is clearly positive; otherwise m is near zero too.
    floor_fallback = False
    if var_floor_method == "auto":
        var_floor_method = "mixture"
        if margin_method == "relative":
            if relative[2] >= stats.norm.ppf(1 - alpha):
                var_floor_method = "none"
            else:
                floor_fallback = True
    if margin_method == "relative":
        margin, se_raw = relative[0], relative[1]
        se_raw = check.numeric(se_raw, "relative standard errors")
        if se_raw.shape != phi_hat.shape or (se_raw < 0).any():
            raise ValueError(
                "relative must hold the margin and one nonnegative standard "
                "error per estimate"
            )
        margin, margin_method_used = float(margin), "relative"
        if verbose:
            print(
                f"[margin] relative: {margin_fraction:g} x total importance, "
                f"margin={margin:.4f}"
            )
    se = _stabilized_se(
        np.asarray(se_raw, dtype=float),
        n,
        var_floor_c,
        var_floor_method,
        var_floor_quantile,
    )
    if margin_method != "relative":
        margin, margin_method_used = _select_margin(
            phi_hat, margin, margin_method, margin_quantile, verbose
        )
    # Under the gap rule, the margin is the estimate of one unit, whose
    # z-statistic is therefore 0; summaries mark it.
    if margin_method_used == "gap" and margin > 0:
        margin_units = np.flatnonzero(phi_hat == margin)
    else:
        margin_units = np.array([], dtype=int)

    with np.errstate(divide="ignore", invalid="ignore"):
        z_scores = (phi_hat - margin) / se
        if alternative == "less":
            z = stats.norm.ppf(1 - alpha)
            ci_lower = np.full_like(phi_hat, -np.inf)
            ci_upper = phi_hat + z * se
            reject_null = ci_upper < margin
            pvalues = stats.norm.cdf(z_scores)
        else:
            # Importance below the margin is practically null, so only an
            # interval above the margin rejects H0: phi <= margin. The
            # two-sided p-value is below alpha exactly when the two-sided
            # interval lies above the margin.
            two_sided = alternative == "two-sided"
            z = stats.norm.ppf(1 - alpha / 2 if two_sided else 1 - alpha)
            ci_lower = phi_hat - z * se
            ci_upper = phi_hat + z * se if two_sided else np.full_like(phi_hat, np.inf)
            reject_null = ci_lower > margin
            pvalues = stats.norm.sf(z_scores)
            if two_sided:
                pvalues = np.minimum(2 * pvalues, 1.0)
        pvalues = np.where(np.isfinite(pvalues), pvalues, 1.0)

    signed_z = np.where(np.isfinite(z_scores), z_scores, 0.0)
    # Rank 1 = highest z-score; a stable sort orders ties by position.
    ranking = np.empty(len(signed_z), dtype=int)
    ranking[np.argsort(-signed_z, kind="stable")] = np.arange(1, len(signed_z) + 1)

    out = {
        "score": phi_hat,
        "se": se,
        "zscore": signed_z,
        "ranking": ranking,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "reject_null": reject_null,
        "pvalue": pvalues,
        "margin_units": margin_units,
        "floor_fallback": floor_fallback,
    }
    if multitest_method is not None:
        try:
            from statsmodels.stats.multitest import multipletests
        except ImportError as exc:
            raise ImportError(
                "Multiple testing correction requires statsmodels. "
                "Install it with `pip install statsmodels`."
            ) from exc
        try:
            reject, pvals_corrected, _, _ = multipletests(
                pvalues, alpha=alpha, method=multitest_method
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid multitest_method {multitest_method!r}: {exc}"
            ) from exc
        out["reject_null"] = reject
        out["pvalue_adj"] = pvals_corrected
    if groups is not None:
        out["groups"] = list(groups)
    settings = {
        "explainer": None,  # set by ExplanationResults.conf_int, as "method"
        "method": None,
        "target": target,
        "alpha": alpha,
        "alternative": alternative,
        "multitest_method": multitest_method,
        "margin": float(margin),
        "margin_method": margin_method_used,
        "margin_quantile": margin_quantile,
        "margin_fraction": margin_fraction if margin_method_used == "relative" else None,
        "var_floor_method": var_floor_method,
        "var_floor_c": var_floor_c,
        "var_floor_quantile": var_floor_quantile,
        "threshold_null": None,  # set by the callers for group-level results
    }
    return ConfIntResults(out, settings, feature_names=feature_names)


def conf_int(
    ueifs: np.ndarray,
    alpha: float = 0.05,
    groups: Optional[Union[dict, np.ndarray, Any]] = None,
    threshold_null: bool = True,
    n_folds: int = 1,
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
) -> ConfIntResults:
    """Confidence intervals and tests from per-observation contributions.

    Applies the inference of :meth:`ExplanationResults.conf_int
    <fdfi.results.ExplanationResults.conf_int>` to an ``(n, d)`` array of
    contributions (uncentered UEIFs), one row per evaluated observation, such
    as ``results.get_ueifs_X()`` or the held-out contributions of a
    cross-fitting loop. The estimate of a feature is the mean of its column.

    For cross-fitted inference, fit an explainer (model, transformation and
    resampling pool) on the training rows of each of ``K`` folds, stack the
    contributions of its held-out rows, and pass them with ``n_folds=K``.
    Give each fold explainer its own ``random_state``, so that the folds use
    independent Monte Carlo draws:

    >>> from sklearn.model_selection import KFold
    >>> ueifs = np.empty((n, d))
    >>> folds = KFold(5, shuffle=True, random_state=0).split(X)
    >>> for k, (train, test) in enumerate(folds):
    ...     model = RandomForestRegressor().fit(X[train], y[train])
    ...     explainer = OTExplainer(model.predict, X[train], random_state=k)
    ...     ueifs[test] = explainer(X[test], y=y[test]).get_ueifs_X()
    >>> ci = conf_int(ueifs, n_folds=5)

    Parameters
    ----------
    ueifs : numpy.ndarray of shape (n, d)
        Per-observation contributions; finite, with ``n >= 2``.
    n_folds : int, default=1
        Number of cross-fitting folds the rows come from. With ``K > 1``
        folds, standard errors use ``sqrt(n (K - 1) / K)`` in place of
        ``sqrt(n)``.
    groups, threshold_null
        As in :meth:`ExplanationResults.conf_int`: ``threshold_null`` sets the
        contributions of a feature with negative mean to zero before group
        sums. ``groups=np.arange(d)`` makes every feature its own group, so
        that each feature is thresholded.
    alpha, multitest_method, var_floor_c, var_floor_method, \
var_floor_quantile, margin, margin_method, margin_quantile, margin_fraction, \
alternative, verbose
        As in :meth:`ExplanationResults.conf_int`. The fixed variance floor is
        ``var_floor_c / sqrt(n)``. The total importance of the relative
        margin sums all columns of ``ueifs`` with nonnegative means.

    Returns
    -------
    ConfIntResults
        One row per feature, or per group when ``groups`` is given.

    Examples
    --------
    >>> import numpy as np
    >>> from fdfi.inference import conf_int
    >>> rng = np.random.default_rng(0)
    >>> ueifs = rng.normal([1.0, 0.0, 0.5], 1.0, size=(200, 3))
    >>> ci = conf_int(ueifs, alternative="greater", margin_method="fixed")
    >>> ci.significant()
    [0, 2]
    """
    feature_names = check.columns(ueifs, "ueifs")
    ueifs = check.numeric(ueifs, "ueifs").astype(float, copy=False)
    check.boolean(threshold_null, "threshold_null")
    if ueifs.ndim != 2:
        raise ValueError(
            f"ueifs must be a 2-D array (n, d), got {ueifs.ndim} dimensions"
        )
    n, d = ueifs.shape
    if n < 2 or d < 1:
        raise ValueError(
            f"ueifs needs at least 2 rows and 1 column, got shape {ueifs.shape}"
        )
    check.integer(n_folds, "n_folds")

    root_n = np.sqrt(n)
    if n_folds > 1:
        root_n *= np.sqrt((n_folds - 1) / n_folds)
    if groups is None:
        names, units = None, ueifs
    else:
        names, units = group_contributions(
            ueifs, groups, threshold_null, feature_names
        )
    phi_hat = units.mean(axis=0)
    se_raw = units.std(axis=0, ddof=1) / root_n
    relative = None
    if margin_method == "relative":
        relative = relative_margin(ueifs, units, margin_fraction, root_n)
    ci = wald_inference(
        phi_hat,
        se_raw,
        n,
        alpha=alpha,
        groups=names,
        feature_names=feature_names if groups is None else None,
        multitest_method=multitest_method,
        var_floor_c=var_floor_c,
        var_floor_method=var_floor_method,
        var_floor_quantile=var_floor_quantile,
        margin=margin,
        margin_method=margin_method,
        margin_quantile=margin_quantile,
        margin_fraction=margin_fraction,
        alternative=alternative,
        verbose=verbose,
        relative=relative,
    )
    if groups is not None:
        ci.settings["threshold_null"] = threshold_null
    return ci
