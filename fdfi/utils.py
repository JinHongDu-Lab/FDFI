"""
Utility functions for DFI.

This module provides helper functions used across the package.
"""

import numpy as np
from dataclasses import dataclass, field
from scipy import stats
from . import _validation as check
from typing import Optional, Union, Any, Tuple


# Constants for logit link function
_LOGIT_MIN_PROB = 1e-7
_LOGIT_MAX_PROB = 1 - 1e-7


def validate_input(X: Any) -> np.ndarray:
    """
    Validate and convert input to numpy array.
    
    Parameters
    ----------
    X : array-like
        Input data to validate.
    
    Returns
    -------
    numpy.ndarray
        Validated numpy array.
    
    Raises
    ------
    ValueError
        If input cannot be converted to a valid numpy array.
    """
    if not isinstance(X, np.ndarray):
        try:
            X = np.asarray(X)
        except Exception as e:
            raise ValueError(f"Cannot convert input to numpy array: {e}")
    
    if X.ndim == 0:
        raise ValueError("Input must be at least 1-dimensional")
    
    return X


def sample_background(
    data: np.ndarray,
    n_samples: int,
    random_state: Optional[int] = None
) -> np.ndarray:
    """
    Sample background data for explanations.
    
    Parameters
    ----------
    data : numpy.ndarray
        Full dataset to sample from.
    n_samples : int
        Number of samples to draw.
    random_state : int, optional
        Random seed for reproducibility.
    
    Returns
    -------
    numpy.ndarray
        Sampled background data.
    """
    check.integer(n_samples, "n_samples")
    if not hasattr(data, "iloc"):
        data = np.asarray(data)
    check.matrix(data, "data")
    if random_state is not None:
        check.integer(random_state, "random_state", 0, 2**32 - 1)
        np.random.seed(random_state)
    
    n_available = len(data)
    if n_samples >= n_available:
        return data.copy()
    
    indices = np.random.choice(n_available, size=n_samples, replace=False)
    return data.iloc[indices] if hasattr(data, "iloc") else np.asarray(data)[indices]


def get_feature_names(
    data: Any,
    feature_names: Optional[list] = None
) -> list:
    """
    Get or generate feature names.
    
    Parameters
    ----------
    data : array-like
        Data to get feature names for.
    feature_names : list, optional
        User-provided feature names.
    
    Returns
    -------
    list
        Feature names.
    """
    columns = check.columns(data, "data")
    data = validate_input(data)
    n_features = data.shape[1] if data.ndim > 1 else 1
    
    if feature_names is not None:
        if not hasattr(feature_names, "__len__"):
            raise ValueError("feature_names must be a sequence of labels")
        if len(feature_names) != n_features:
            raise ValueError(
                f"Number of feature names ({len(feature_names)}) does not "
                f"match number of features ({n_features})"
            )
        return list(check.labels(feature_names, n_features))
    
    if columns is not None:
        return list(columns)
    return [f"Feature {i}" for i in range(n_features)]


def convert_to_link(
    predictions: np.ndarray,
    link: str = "identity"
) -> np.ndarray:
    """
    Convert predictions using a link function.
    
    Parameters
    ----------
    predictions : numpy.ndarray
        Model predictions.
    link : str, default="identity"
        Link function to use. Options: "identity", "logit".
    
    Returns
    -------
    numpy.ndarray
        Transformed predictions.
    
    Raises
    ------
    ValueError
        If link function is not recognized.
    """
    predictions = check.numeric(predictions, "predictions")
    if link == "identity":
        return predictions
    elif link == "logit":
        # Convert probabilities to logit scale
        predictions = np.clip(predictions, _LOGIT_MIN_PROB, _LOGIT_MAX_PROB)
        return np.log(predictions / (1 - predictions))
    else:
        raise ValueError(f"Unknown link function: {link}")


def check_additivity(
    shap_values: np.ndarray,
    predictions: np.ndarray,
    base_value: float,
    tol: float = 1e-3
) -> Tuple[bool, float]:
    """
    Check if SHAP values satisfy the additivity property.
    
    The additivity property states that the sum of SHAP values plus
    the base value should equal the prediction.
    
    Parameters
    ----------
    shap_values : numpy.ndarray
        Feature importance values. Shape (n_samples, n_features).
    predictions : numpy.ndarray
        Model predictions. Shape (n_samples,).
    base_value : float
        Base value (expected output).
    tol : float, default=1e-3
        Tolerance for checking equality.
    
    Returns
    -------
    bool
        Whether additivity is satisfied.
    float
        Maximum absolute difference.
    """
    shap_values = check.matrix(shap_values, "shap_values")
    predictions = check.numeric(predictions, "predictions")
    if predictions.shape != (len(shap_values),):
        raise ValueError("predictions must have one value per row of shap_values")
    check.real(base_value, "base_value")
    check.real(tol, "tol", minimum=0)
    predicted_from_shap = base_value + shap_values.sum(axis=1)
    diff = np.abs(predicted_from_shap - predictions)
    max_diff = np.max(diff)
    
    return max_diff <= tol, max_diff


@dataclass
class TwoComponentMixture:
    r"""
    Two-component Gaussian mixture model for quantile estimation.

    Fits a two-Gaussian mixture to a 1-D array of non-negative values and
    exposes component-specific quantile queries.  Used internally by
    :meth:`~fdfi.results.ExplanationResults.conf_int` for both variance-floor
    estimation (from raw standard errors) and practical-significance margin
    estimation (from point estimates).

    When the number of samples is below ``min_samples``, a robust fallback
    (median + MAD) is used instead of the full EM algorithm.

    Parameters
    ----------
    n_components : int, default=2
        Number of Gaussian components.  Fixed at 2 in the current design.
    random_state : int, default=0
        Random seed forwarded to :class:`sklearn.mixture.GaussianMixture`.
    min_samples : int, default=10
        Minimum number of samples required to attempt GMM fitting; below
        this threshold the robust fallback is used.

    Attributes
    ----------
    means\_ : np.ndarray of shape (2,)
        Component means after fitting.
    stds\_ : np.ndarray of shape (2,)
        Component standard deviations after fitting.
    weights\_ : np.ndarray of shape (2,)
        Component mixing weights after fitting.
    gmm\_ : GaussianMixture or None
        Fitted sklearn GMM object; ``None`` when the robust fallback was used.
    method_used\_ : str
        Either ``'gmm'`` or ``'robust'``, indicating which fitting path ran.

    Examples
    --------
    >>> import numpy as np
    >>> from fdfi.utils import TwoComponentMixture
    >>> rng = np.random.default_rng(0)
    >>> se = np.abs(rng.normal(0.1, 0.05, size=100))
    >>> mix = TwoComponentMixture().fit(se)
    >>> floor = mix.quantile(0.95, component="smaller")
    >>> print(f"variance floor: {floor:.4f}")
    """
    n_components: int = 2
    random_state: int = 0
    min_samples: int = 10

    means_: np.ndarray = field(default=None, init=False, repr=False)
    stds_: np.ndarray = field(default=None, init=False, repr=False)
    weights_: np.ndarray = field(default=None, init=False, repr=False)
    gmm_: object = field(default=None, init=False, repr=False)
    method_used_: str = field(default=None, init=False)

    def fit(self, x: np.ndarray) -> "TwoComponentMixture":
        """
        Fit the two-component mixture to data.

        Parameters
        ----------
        x : np.ndarray
            1-D array of values to fit.  Multi-dimensional arrays are
            flattened automatically.

        Returns
        -------
        self : TwoComponentMixture
            The fitted instance (enables method chaining).
        """
        x = check.numeric(x, "x").flatten()
        if not x.size:
            raise ValueError("x must contain at least one value")

        if len(x) < self.min_samples:
            self._fit_robust(x)
        else:
            self._fit_gmm(x)

        return self

    def _fit_robust(self, x: np.ndarray) -> None:
        median = np.median(x)
        scale = self._robust_scale(x)

        self.means_ = np.array([median, median])
        self.stds_ = np.array([scale, scale])
        self.weights_ = np.array([0.5, 0.5])
        self.gmm_ = None
        self.method_used_ = "robust"

    def _fit_gmm(self, x: np.ndarray) -> None:
        try:
            from sklearn.mixture import GaussianMixture
        except Exception:
            self._fit_robust(x)
            return

        gmm = GaussianMixture(
            n_components=self.n_components,
            random_state=self.random_state,
        )
        gmm.fit(x.reshape(-1, 1))

        self.means_ = gmm.means_.flatten()
        self.stds_ = np.sqrt(gmm.covariances_.flatten())
        self.weights_ = gmm.weights_
        self.gmm_ = gmm
        self.method_used_ = "gmm"

    @staticmethod
    def _robust_scale(x: np.ndarray) -> float:
        if hasattr(stats, "qn_scale"):
            try:
                qn = stats.qn_scale(x)
                if qn > 0:
                    return float(qn)
            except Exception:
                pass

        mad = stats.median_abs_deviation(x, scale="normal")
        if mad > 0:
            return float(mad)

        q75, q25 = np.percentile(x, [75, 25])
        iqr = q75 - q25
        if iqr > 0:
            return float(iqr / 1.349)

        return float((np.max(x) - np.min(x)) / 4)

    def quantile(self, q: float, component: str = "larger") -> float:
        """
        Return the ``q``-th quantile of one mixture component.

        Parameters
        ----------
        q : float
            Quantile level in ``(0, 1)``.
        component : {'larger', 'smaller'}, default='larger'
            Which component to use.  ``'larger'`` selects the component with
            the higher mean (typically the signal component); ``'smaller'``
            selects the component with the lower mean (noise / floor).

        Returns
        -------
        float
            The requested quantile value.

        Raises
        ------
        ValueError
            If :meth:`fit` has not been called yet.
        """
        if self.means_ is None:
            raise ValueError("Call fit() first.")

        check.probability(q, "q")
        check.choice(component, "component", ("larger", "smaller"))
        idx = np.argmax(self.means_) if component == "larger" else np.argmin(self.means_)
        return float(self.means_[idx] + stats.norm.ppf(q) * self.stds_[idx])

    def plot(self, x: np.ndarray, ax=None, **kwargs):
        """
        Plot a histogram of the data overlaid with the fitted component PDFs.

        Parameters
        ----------
        x : np.ndarray
            Original data values (used for the histogram).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.  A new figure is created when *None*.
        **kwargs
            Additional keyword arguments forwarded to
            :func:`matplotlib.axes.Axes.hist`.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axes containing the plot.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()

        x = np.asarray(x).flatten()
        ax.hist(x, bins="auto", density=True, alpha=0.5, **kwargs)

        x_grid = np.linspace(x.min(), x.max(), 200)
        for i in range(len(self.means_)):
            pdf = self.weights_[i] * stats.norm.pdf(
                x_grid, self.means_[i], self.stds_[i]
            )
            label = f"Component {i+1} (μ={self.means_[i]:.3f}, σ={self.stds_[i]:.3f})"
            ax.plot(x_grid, pdf, label=label)

        ax.legend()
        ax.set_title(f"Mixture fit (method: {self.method_used_})")
        return ax


def detect_feature_types(
    X: np.ndarray,
    categorical_threshold: int = 10,
    feature_types: Optional[np.ndarray] = None,
) -> dict:
    """
    Auto-detect feature types from data.

    Classifies each column of ``X`` as ``'binary'``, ``'categorical'``, or
    ``'continuous'`` based on the number of unique values and whether they are
    integer-like.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Input feature matrix.
    categorical_threshold : int, default=10
        Features with at most this many unique values are considered
        categorical (provided they are integer-like); features with exactly
        2 unique values are always classified as binary.
    feature_types : np.ndarray of shape (n_features,), optional
        Pre-specified type labels (``'binary'``, ``'categorical'``,
        ``'continuous'``) for each feature.  When provided, auto-detection is
        skipped and this array is used directly.

    Returns
    -------
    dict
        Dictionary with the following keys:

        ``'binary'`` : list of int
            Column indices of binary features.
        ``'categorical'`` : list of int
            Column indices of categorical features.
        ``'continuous'`` : list of int
            Column indices of continuous features.
        ``'types'`` : np.ndarray of shape (n_features,)
            Per-feature type label strings.
        ``'ranges'`` : np.ndarray of shape (n_features,)
            Per-feature value range (used for Gower distance normalisation);
            always ``1.0`` for binary/categorical features.

    Raises
    ------
    ValueError
        If ``feature_types`` is provided but its length does not match the
        number of features.
    """
    X = check.matrix(X, "X")
    check.integer(categorical_threshold, "categorical_threshold", 0)
    n, d = X.shape

    if feature_types is not None:
        types = np.array(feature_types)
        if (
            types.shape != (d,)
            or not np.isin(types, ["binary", "categorical", "continuous"]).all()
        ):
            raise ValueError(
                f"feature_types must contain {d} binary, categorical or continuous labels"
            )
    else:
        types = np.empty(d, dtype=object)
        for j in range(d):
            unique_vals = np.unique(X[:, j])
            n_unique = len(unique_vals)

            if n_unique == 2:
                types[j] = "binary"
            elif n_unique <= categorical_threshold:
                if np.allclose(X[:, j], np.round(X[:, j])):
                    types[j] = "categorical"
                else:
                    types[j] = "continuous"
            else:
                types[j] = "continuous"

    ranges = np.zeros(d)
    for j in range(d):
        if types[j] == "continuous":
            ranges[j] = X[:, j].max() - X[:, j].min()
            if ranges[j] == 0:
                ranges[j] = 1.0
        else:
            ranges[j] = 1.0

    binary_idx = [j for j in range(d) if types[j] == "binary"]
    categorical_idx = [j for j in range(d) if types[j] == "categorical"]
    continuous_idx = [j for j in range(d) if types[j] == "continuous"]

    return {
        "binary": binary_idx,
        "categorical": categorical_idx,
        "continuous": continuous_idx,
        "types": types,
        "ranges": ranges,
    }


def gower_cost_matrix(
    X: np.ndarray,
    Z: np.ndarray,
    feature_types: np.ndarray,
    feature_ranges: np.ndarray,
    feature_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute the Gower distance matrix between two sets of mixed-type samples.

    Gower distance handles a mix of continuous, binary, and categorical
    features by normalising continuous differences by the feature range and
    using 0/1 indicator differences for discrete features.

    Parameters
    ----------
    X : np.ndarray of shape (n, d)
        First set of samples.
    Z : np.ndarray of shape (m, d)
        Second set of samples.
    feature_types : np.ndarray of shape (d,)
        Per-feature type labels; each element must be ``'binary'``,
        ``'categorical'``, or ``'continuous'``.
    feature_ranges : np.ndarray of shape (d,)
        Per-feature value ranges for continuous-feature normalisation.
        Typically obtained from :func:`detect_feature_types`.
    feature_weights : np.ndarray of shape (d,), optional
        Non-negative weights for each feature.  Normalised to sum to 1
        internally.  Defaults to uniform weights.

    Returns
    -------
    C : np.ndarray of shape (n, m)
        Pairwise Gower distance matrix.  Values are in ``[0, 1]``.
    """
    X, Z = np.asarray(X), np.asarray(Z)
    if (
        X.ndim != 2
        or Z.ndim != 2
        or not X.size
        or not Z.size
        or X.shape[1] != Z.shape[1]
    ):
        raise ValueError(
            "X and Z must be nonempty matrices with the same number of features"
        )
    n, d = X.shape
    m = Z.shape[0]
    feature_ranges = check.numeric(feature_ranges, "feature_ranges")
    if np.shape(feature_types) != (d,) or feature_ranges.shape != (d,):
        raise ValueError("feature_types and feature_ranges need one entry per feature")
    for kind, span in zip(feature_types, feature_ranges):
        check.choice(kind, "feature_types", ("binary", "categorical", "continuous"))
        if kind == "continuous" and span <= 0:
            raise ValueError("feature_ranges must be positive for continuous features")

    if feature_weights is None:
        feature_weights = np.ones(d) / d
    else:
        feature_weights = check.numeric(feature_weights, "feature_weights")
        if (
            feature_weights.shape != (d,)
            or (feature_weights < 0).any()
            or not feature_weights.sum() > 0
        ):
            raise ValueError(
                f"feature_weights must have {d} nonnegative entries with positive sum"
            )
        feature_weights = feature_weights / feature_weights.sum()

    C = np.zeros((n, m))
    for j in range(d):
        if feature_types[j] in ("binary", "categorical"):
            C += feature_weights[j] * (
                X[:, j:j + 1] != Z[:, j:j + 1].T
            ).astype(float)
        else:
            C += feature_weights[j] * np.abs(X[:, j:j + 1] - Z[:, j:j + 1].T) / feature_ranges[j]

    return C


def compute_latent_independence(Z: np.ndarray, subset_size: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """
    Compute pairwise distance correlation (dCor) between latent dimensions.

    Lower off-diagonal values indicate greater independence of latent factors.

    Parameters
    ----------
    Z : np.ndarray
        Latent representations. Shape (n_samples, n_latent_dims).
    subset_size : int, optional
        If provided and n_samples > subset_size, randomly subsample for efficiency.

    Returns
    -------
    dcor_matrix : np.ndarray
        Pairwise distance correlation matrix. Shape (d, d).
    median_dcor : float
        Median of off-diagonal entries as a single independence score.
    """
    Z = check.matrix(Z, "Z")
    if subset_size is not None:
        check.integer(subset_size, "subset_size")
    n, d = Z.shape
    if d == 1:
        return np.ones((1, 1), dtype=float), 0.0

    if subset_size is not None and n > subset_size:
        idx = np.random.choice(n, size=subset_size, replace=False)
        Z = Z[idx]
        n = subset_size

    # Build centered distance matrices once per latent dimension, then
    # compute all pairwise distance covariances in one matrix multiply.
    total_entries = d * n * n
    storage_dtype = np.float32 if total_entries > 25_000_000 else np.float64
    centered = np.empty((d, n * n), dtype=storage_dtype)

    for j in range(d):
        z = np.asarray(Z[:, j], dtype=np.float64)
        dist = np.abs(z[:, None] - z[None, :])
        row_mean = dist.mean(axis=1, keepdims=True)
        centered_dist = dist - row_mean - row_mean.T + dist.mean()
        centered[j] = centered_dist.reshape(-1)

    dcov_sq = (centered @ centered.T).astype(np.float64, copy=False) / (n * n)
    dcov_sq = (dcov_sq + dcov_sq.T) * 0.5  # numerical symmetry

    dcov_diag = np.clip(np.diag(dcov_sq), 0.0, None)
    denom = np.sqrt(np.outer(dcov_diag, dcov_diag))
    dcor_matrix = np.zeros((d, d), dtype=np.float64)
    valid = denom > 0
    dcor_matrix[valid] = np.sqrt(np.clip(dcov_sq[valid], 0.0, None) / denom[valid])
    np.fill_diagonal(dcor_matrix, 1.0)

    mask = ~np.eye(d, dtype=bool)
    off_diag_values = dcor_matrix[mask]
    median_dcor = float(np.median(off_diag_values))

    return dcor_matrix, median_dcor


def compute_mmd(
    X_real: np.ndarray,
    X_generated: np.ndarray,
    sigma: float = 1.0,
    subset_size: Optional[int] = None,
) -> float:
    """
    Compute Maximum Mean Discrepancy (MMD) with a Gaussian RBF kernel.

    Measures distributional distance between real and generated data. Lower
    values indicate better fidelity.

    Parameters
    ----------
    X_real : np.ndarray
        Real data. Shape (n_real, n_features).
    X_generated : np.ndarray
        Generated or reconstructed data. Shape (n_gen, n_features).
    sigma : float, default=1.0
        Bandwidth for the Gaussian kernel.
    subset_size : int, optional
        If provided, subsample each dataset to this size for efficiency.

    Returns
    -------
    float
        Non-negative MMD score.
    """
    check.check_columns(
        check.columns(X_generated), check.columns(X_real), "X_generated"
    )
    X_real = check.matrix(X_real, "X_real")
    X_generated = check.matrix(X_generated, "X_generated", width=X_real.shape[1])
    check.real(sigma, "sigma", positive=True)
    if subset_size is not None:
        check.integer(subset_size, "subset_size")

    n_real, n_gen = X_real.shape[0], X_generated.shape[0]

    if subset_size is not None:
        if n_real > subset_size:
            idx_real = np.random.choice(n_real, size=subset_size, replace=False)
            X_real = X_real[idx_real]
        if n_gen > subset_size:
            idx_gen = np.random.choice(n_gen, size=subset_size, replace=False)
            X_generated = X_generated[idx_gen]

    X_real = np.asarray(X_real, dtype=np.float64)
    X_generated = np.asarray(X_generated, dtype=np.float64)

    inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma)

    def kernel_mean(x: np.ndarray, y: np.ndarray) -> float:
        x_sq = np.sum(x * x, axis=1, keepdims=True)
        y_sq = np.sum(y * y, axis=1, keepdims=True).T
        sq_dist = x_sq + y_sq - 2.0 * (x @ y.T)
        np.maximum(sq_dist, 0.0, out=sq_dist)
        sq_dist *= -inv_two_sigma_sq
        np.exp(sq_dist, out=sq_dist)
        return float(sq_dist.mean())

    mmd_sq = (
        kernel_mean(X_real, X_real)
        + kernel_mean(X_generated, X_generated)
        - 2.0 * kernel_mean(X_real, X_generated)
    )
    mmd = float(np.sqrt(np.maximum(mmd_sq, 0.0)))

    return mmd
