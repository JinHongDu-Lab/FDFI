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
from .utils import TwoComponentMixture

# With fewer units, ``margin_method='auto'`` fixes the margin at 0: a margin
# chosen from a handful of estimates is one of them and carries no information.
MARGIN_AUTO_MIN_UNITS = 10
# From this many units, ``'auto'`` uses the mixture rule; below, the gap rule.
MARGIN_MIXTURE_MIN_UNITS = 30

_ALTERNATIVES = ("two-sided", "greater", "less")
_MARGIN_METHODS = ("auto", "mixture", "gap", "fixed")
_VAR_FLOOR_METHODS = ("mixture", "fixed")


def normalize_groups(groups: Union[dict, np.ndarray, Any], d: int) -> dict:
    """Return ``{group_name: array of feature indices}`` for ``groups``.

    ``groups`` is a dict ``{name: indices}``, a 1-D array of ``d`` group
    labels, or a binary pandas DataFrame (features x groups).
    """
    if isinstance(groups, dict):
        return {k: np.asarray(v, dtype=int) for k, v in groups.items()}
    if isinstance(groups, np.ndarray) and groups.ndim == 1:
        return {label: np.where(groups == label)[0] for label in np.unique(groups)}
    if hasattr(groups, "iloc"):
        return {col: np.where(groups[col].values > 0)[0] for col in groups.columns}
    raise TypeError(f"groups must be dict, 1D array, or DataFrame, got {type(groups)}")


def group_scores(
    ueifs: np.ndarray,
    groups: Union[dict, np.ndarray, Any],
    threshold_null: bool,
    root_n: float,
) -> Tuple[list, np.ndarray, np.ndarray]:
    """Group names, estimates and raw standard errors from contributions.

    A group's contribution is the sum of its features' contributions; with
    ``threshold_null``, a feature whose mean contribution is negative
    contributes zero. The standard error is the sample standard deviation
    divided by ``root_n``.
    """
    names, phi_hat, se_raw = [], [], []
    for name, indices in normalize_groups(groups, ueifs.shape[1]).items():
        ueifs_g = ueifs[:, indices].copy()
        if threshold_null:
            ueifs_g[:, ueifs_g.mean(axis=0) < 0] = 0
        summed = ueifs_g.sum(axis=1)
        names.append(name)
        phi_hat.append(summed.mean())
        se_raw.append(summed.std(ddof=1) / root_n)
    return names, np.array(phi_hat), np.array(se_raw)


def _stabilized_se(
    se_raw: np.ndarray,
    n: int,
    var_floor_c: float,
    var_floor_method: str,
    var_floor_quantile: float,
) -> np.ndarray:
    """Combine the raw standard errors with the variance floor."""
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
) -> Tuple[float, str, bool]:
    """Return ``(margin, method used, whether 'auto' chose it)``."""
    if margin != 0 and margin_method != "fixed":
        warnings.warn(
            f"margin={margin} is ignored because margin_method="
            f"{margin_method!r} chooses the margin; pass margin_method='fixed' "
            "to test against it.",
            UserWarning,
            stacklevel=4,
        )
    auto = margin_method == "auto"
    method = margin_method
    if auto:
        d = len(phi_hat)
        if d < MARGIN_AUTO_MIN_UNITS:
            method, margin = "fixed", 0.0
        elif d < MARGIN_MIXTURE_MIN_UNITS:
            method = "gap"
        else:
            method = "mixture"
        if verbose:
            print(f"[margin] method=auto -> {method} ({d} units)")
    if method == "fixed":
        if verbose:
            print(f"[margin] method=fixed, margin={margin:.4f}")
        return float(margin), "fixed", auto
    if method == "gap":
        return _gap_margin(phi_hat, verbose), "gap", auto
    mixture = TwoComponentMixture().fit(phi_hat[np.isfinite(phi_hat)])
    margin = max(float(mixture.quantile(margin_quantile, "smaller")), 0.0)
    if verbose:
        print(
            f"[margin] mixture: means={mixture.means_.round(4)}, "
            f"weights={mixture.weights_.round(3)}, margin={margin:.4f}"
        )
    return margin, "mixture", auto


def wald_inference(
    phi_hat: np.ndarray,
    se_raw: np.ndarray,
    n: int,
    alpha: float = 0.05,
    groups: Optional[Sequence] = None,
    multitest_method: Optional[str] = None,
    var_floor_c: float = 0.1,
    var_floor_method: str = "mixture",
    var_floor_quantile: float = 0.95,
    margin: float = 0.0,
    margin_method: str = "auto",
    margin_quantile: float = 0.95,
    alternative: str = "two-sided",
    target: Optional[str] = None,
    verbose: bool = False,
) -> ConfIntResults:
    """Wald intervals and tests from estimates and raw standard errors.

    See :meth:`ExplanationResults.conf_int <fdfi.results.ExplanationResults.conf_int>` for the
    arguments. ``n`` is the number of observations behind the estimates, used
    by the fixed variance floor ``var_floor_c / sqrt(n)``; ``groups`` holds the
    unit names of group-level results.
    """
    if alternative not in _ALTERNATIVES:
        raise ValueError("alternative must be 'greater', 'less', or 'two-sided'")
    if margin_method not in _MARGIN_METHODS:
        raise ValueError(
            "margin_method must be 'auto', 'mixture', 'gap', or 'fixed', "
            f"got '{margin_method}'"
        )
    if var_floor_method not in _VAR_FLOOR_METHODS:
        raise ValueError(
            f"var_floor_method must be 'mixture' or 'fixed', got '{var_floor_method}'"
        )
    phi_hat = np.asarray(phi_hat, dtype=float)
    se = _stabilized_se(
        np.asarray(se_raw, dtype=float),
        n,
        var_floor_c,
        var_floor_method,
        var_floor_quantile,
    )
    margin, margin_method_used, margin_auto = _select_margin(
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
        "margin_auto": margin_auto,
        "margin_units": margin_units,
    }
    if multitest_method is not None:
        try:
            from statsmodels.stats.multitest import multipletests
        except ImportError as exc:
            raise ImportError(
                "Multiple testing correction requires statsmodels. "
                "Install it with `pip install statsmodels`."
            ) from exc
        reject, pvals_corrected, _, _ = multipletests(
            pvalues, alpha=alpha, method=multitest_method
        )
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
        "var_floor_method": var_floor_method,
        "var_floor_c": var_floor_c,
        "var_floor_quantile": var_floor_quantile,
        "threshold_null": None,  # set by the callers for group-level results
    }
    return ConfIntResults(out, settings)


def conf_int(
    ueifs: np.ndarray,
    alpha: float = 0.05,
    groups: Optional[Union[dict, np.ndarray, Any]] = None,
    threshold_null: bool = True,
    n_folds: int = 1,
    multitest_method: Optional[str] = None,
    var_floor_c: float = 0.1,
    var_floor_method: str = "mixture",
    var_floor_quantile: float = 0.95,
    margin: float = 0.0,
    margin_method: str = "auto",
    margin_quantile: float = 0.95,
    alternative: str = "two-sided",
    verbose: bool = False,
) -> ConfIntResults:
    """Confidence intervals and tests from per-observation contributions.

    Applies the inference of :meth:`ExplanationResults.conf_int
    <fdfi.results.ExplanationResults.conf_int>` to an ``(n, d)`` array of
    contributions (uncentered UEIFs), one row per evaluated observation, such
    as ``results.get_ueifs_X()`` or the held-out contributions of a user-written
    cross-fitting loop. The estimate of a feature is the mean of its column.

    Parameters
    ----------
    ueifs : numpy.ndarray of shape (n, d)
        Per-observation contributions; finite, with ``n >= 2``.
    n_folds : int, default=1
        Number of cross-fitting folds the rows come from. With ``K > 1``
        folds, standard errors use ``sqrt(n (K - 1) / K)`` in place of
        ``sqrt(n)``, as :class:`~fdfi.explainers.Crossfitting` does.
    groups, threshold_null
        As in :meth:`ExplanationResults.conf_int`: ``threshold_null`` sets the
        contributions of a feature with negative mean to zero before group
        sums. ``groups=np.arange(d)`` makes every feature its own group, so
        that each feature is thresholded.
    alpha, multitest_method, var_floor_c, var_floor_method, \
var_floor_quantile, margin, margin_method, margin_quantile, alternative, verbose
        As in :meth:`ExplanationResults.conf_int`. The fixed variance floor is
        ``var_floor_c / sqrt(n)``.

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
    ueifs = np.asarray(ueifs, dtype=float)
    if ueifs.ndim != 2:
        raise ValueError(
            f"ueifs must be a 2-D array (n, d), got {ueifs.ndim} dimensions"
        )
    n, d = ueifs.shape
    if n < 2 or d < 1:
        raise ValueError(
            f"ueifs needs at least 2 rows and 1 column, got shape {ueifs.shape}"
        )
    if not np.all(np.isfinite(ueifs)):
        raise ValueError("ueifs contains NaN or infinite values")
    if int(n_folds) != n_folds or n_folds < 1:
        raise ValueError(f"n_folds must be a positive integer, got {n_folds!r}")

    root_n = np.sqrt(n)
    if n_folds > 1:
        root_n *= np.sqrt((n_folds - 1) / n_folds)
    if groups is None:
        names = None
        phi_hat = ueifs.mean(axis=0)
        se_raw = ueifs.std(axis=0, ddof=1) / root_n
    else:
        names, phi_hat, se_raw = group_scores(ueifs, groups, threshold_null, root_n)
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
        verbose=verbose,
    )
    if groups is not None:
        ci.settings["threshold_null"] = threshold_null
    return ci
