"""
Base Explainer class for DFI.

Provides the interface for computing feature importance using disentangled
methods, plus shared diagnostics logic used by all Explainer subclasses.
Inference (``conf_int()``) is a method of the
:class:`~fdfi.results.ExplanationResults` returned by each call.
"""

import numpy as np
from typing import Optional, Callable, Any, Dict, Tuple
from ..utils import compute_latent_independence, compute_mmd
from .. import _validation as check
from ..losses import brier, log_loss, resolve_loss, squared_error, zero_one
from ..results import AVERAGINGS, ExplanationResults, contribution_fields


def _refuse_averaging(kwargs):
    """Refuse a choice of averaging, which would otherwise be ignored."""
    for key, reason in (
        ("method", "was removed"),
        ("averaging", "is not an argument of the explainers"),
    ):
        if key in kwargs:
            raise TypeError(
                f"{key} {reason}: every explainer computes both averagings, "
                "CPI and SCPI; choose one with results.conf_int(averaging=...) "
                "and the getters' averaging argument."
            )


class Explainer:
    """
    Base class for DFI explainers.
    
    This class provides the interface for computing feature importance
    using disentangled methods, similar to SHAP explainers. Calling an
    explainer returns an :class:`~fdfi.results.ExplanationResults`, whose
    ``conf_int()`` method gives confidence intervals and tests for that call,
    and ``conf_int().summary()`` a formatted table of them.
    
    Parameters
    ----------
    model : callable
        A function returning one scalar prediction per row. See
        ``model_input`` for the input format.
    data : numpy.ndarray or pandas.DataFrame, optional
        Background data to use for explanations.
    **kwargs : dict
        Additional parameters for the explainer.  Notable keys:

        - ``model_input`` defaults to ``"auto"``. Bound predictors with
          ``feature_names_in_`` receive a DataFrame. Other callables receive
          arrays. Set ``"dataframe"`` with named background data for a wrapper
          that needs columns, or ``"array"`` for an array-only predictor.
        - ``latent_names`` (sequence, optional): labels of the latent
          coordinates in results, ``conf_int(target="Z")``, latent-space groups
          and the diagnostics; ``Z0``, ``Z1``, ... by default. Latent
          coordinates are not paired one to one with features.
        - ``loss`` (str or callable, default ``None`` → squared error): the loss
          ``L(y_true, y_pred)`` used to define importance.  String keys such as
          ``'l1'``, ``'huber'``, ``'pinball'``, ``'log_loss'``, ``'brier'`` are
          accepted (see :func:`fdfi.losses.available_losses`), or pass any
          callable returning the per-sample loss.  Passing true labels ``y`` at
          call time uses the loss-difference (DFI) form; otherwise a label-free
          divergence from the model's own prediction is used.
    
    Attributes
    ----------
    model : callable
        The model being explained.
    data : numpy.ndarray or None
        Background data for explanations.
    
    Examples
    --------
    >>> import numpy as np
    >>> from fdfi.explainers import Explainer
    >>> 
    >>> # Define a simple model
    >>> def model(x):
    ...     return x.sum(axis=1)
    >>> 
    >>> # Create an explainer
    >>> explainer = Explainer(model)
    >>> 
    >>> # Compute explanations (when implemented)
    >>> # explanations = explainer(X_test)
    """
    
    def __init__(
        self,
        model: Callable[[np.ndarray], np.ndarray],
        data: Optional[np.ndarray] = None,
        **kwargs: Any
    ):
        """Initialize the Explainer."""
        if not callable(model):
            raise TypeError(f"model must be callable, got {type(model).__name__}")
        _refuse_averaging(kwargs)
        self.model = model
        self.model_input = kwargs.get("model_input", "auto")
        check.choice(self.model_input, "model_input", ("auto", "array", "dataframe"))
        self.data = self.feature_names = None
        self._set_data(data)
        # Labels of the latent coordinates; Z0, Z1, ... unless given. Latent
        # coordinates are not paired one to one with features.
        self.latent_names = kwargs.get("latent_names")
        if self.latent_names is not None:
            if self.data is None:
                raise ValueError("latent_names needs background data")
            try:
                self.latent_names = check.labels(self.latent_names, self.data.shape[1])
            except ValueError as exc:
                raise ValueError(str(exc).replace("feature_names", "latent_names")) from exc
        self.kwargs = kwargs
        # Number of observations of the last call, shown when printed; the
        # results of each call are held only by its ExplanationResults.
        self._last_n = None
        self.verbose = kwargs.get("verbose", False)
        # Loss used to define feature importance. ``None`` → squared error,
        # which reduces the DFI score to the classic difference of L2 residuals.
        self.loss = kwargs.get("loss", None)
        self._loss = resolve_loss(self.loss)
        self._binary = self._loss in (brier, log_loss, zero_one)
        self.diagnostics = None
        self.compute_diagnostics = kwargs.get("compute_diagnostics", True)
        check.boolean(self.compute_diagnostics, "compute_diagnostics")
        self.diagnostics_subset_max_samples = kwargs.get(
            "diagnostics_subset_max_samples", 1000
        )
        self.latent_independence_thresholds = kwargs.get(
            "latent_independence_thresholds", (0.1, 0.25)
        )
        self.distribution_fidelity_thresholds = kwargs.get(
            "distribution_fidelity_thresholds", (0.05, 0.15)
        )

        if self.diagnostics_subset_max_samples is not None:
            check.integer(
                self.diagnostics_subset_max_samples, "diagnostics_subset_max_samples"
            )
        for key in (
            "latent_independence_thresholds",
            "distribution_fidelity_thresholds",
        ):
            limits = check.numeric(getattr(self, key), key)
            if limits.shape != (2,) or not 0 <= limits[0] <= limits[1]:
                raise ValueError(f"{key} must be two ordered nonnegative thresholds")
        fit_flow = kwargs.get("fit_flow", True)
        self.flow_engine = None
        if data is not None and fit_flow:
            try:
                from ..models import FlowMatchingModel
            except ImportError as exc:
                raise ImportError(
                    "Flow matching requires torch; install it or pass fit_flow=False."
                ) from exc
            self.flow_engine = FlowMatchingModel(
                X=self.data, dim=self.data.shape[1], device=kwargs.get("device")
            )
            print("Training flow model for disentanglement...")
            self.flow_engine.fit(num_steps=kwargs.get("num_steps", 5000))

    # ------------------------------------------------------------------
    # Background schema, evaluation and model predictions
    # ------------------------------------------------------------------
    def _set_data(self, data):
        """Capture the schema and a copy of the background, independently of any
        subsequent evaluation. New data for the same explainer must have the same
        features, since the model does; without names they keep the known ones."""
        owner = getattr(self.model, "__self__", None)
        fitted = getattr(owner, "feature_names_in_", None)
        names = check.columns(data, "data")
        width = getattr(owner, "n_features_in_", None)
        if fitted is not None:
            check.check_columns(names, tuple(fitted), "data")
            width = len(fitted)
            if names is None:
                names = tuple(fitted)
        if self.data is not None:
            check.check_columns(names, self.feature_names, "data")
            names = names or self.feature_names
            width = self.data.shape[1]
        self._named_input = self.model_input == "dataframe" or (
            self.model_input == "auto" and fitted is not None
        )
        if self._named_input and names is None and data is not None:
            raise ValueError(
                "model_input='dataframe' requires named background columns"
            )
        if data is not None:
            # The checked matrix can share its memory with the caller's array or
            # frame, whose later edits must not change the background. An array
            # keeps its memory layout, so that results do not depend on the copy.
            order = "C" if hasattr(data, "columns") else "K"
            self.data = check.matrix(data, "data", width=width).copy(order=order)
        self.feature_names = names

    def _evaluation(self, X, y):
        names = check.columns(X)
        width = self.data.shape[1] if self.data is not None else None
        values = check.matrix(X, "X", width=width)
        check.check_columns(names, self.feature_names)
        response = check.response(y, X, len(values), self._binary)
        if response is None and self._loss is zero_one:
            raise ValueError(
                "loss='zero_one' needs the observed labels y: without labels, "
                "importance is measured against the model's own predictions, "
                "which is not meaningful for a discontinuous loss"
            )
        return values, response, self.feature_names or names

    def _predict(self, X):
        """Use the same model input contract for original and perturbed rows."""
        data = check.named_matrix(X, self.feature_names) if self._named_input else X
        pred = check.numeric(self.model(data), "model predictions")
        if pred.shape == (len(X), 1):
            pred = pred[:, 0]
        if pred.shape != (len(X),):
            raise ValueError(
                f"model must return one scalar prediction per row, expected "
                f"({len(X)},) or ({len(X)}, 1), got {pred.shape}"
            )
        if self._binary:
            pred = check.probabilities(
                pred, "model predictions must be probabilities in [0, 1] for this loss"
            )
        return pred

    def _whiten(self, data: np.ndarray) -> None:
        """Fit the Gaussian whitening of ``data``: ``mean``, ``cov``,
        ``L = cov^{1/2}`` and ``L_inv``, with the eigenvalues of ``cov`` clipped
        below at ``regularize``."""
        check.real(self.regularize, "regularize", minimum=0)
        if data is None or len(data) < 2:
            raise ValueError("data needs at least 2 background rows for whitening")
        self.mean = np.mean(data, axis=0, keepdims=True)
        # atleast_2d: np.cov returns a 0-d array when d = 1.
        cov = np.atleast_2d(np.cov(data, rowvar=False, ddof=0))
        self.cov = (cov + cov.T) / 2
        eigenvals, eigenvecs = np.linalg.eigh(self.cov)
        eigenvals = np.maximum(eigenvals, self.regularize)
        if np.any(eigenvals <= 0):
            raise ValueError("data has singular covariance. Use positive regularize.")
        self.L = (eigenvecs * eigenvals ** 0.5) @ eigenvecs.T
        self.L_inv = (eigenvecs * eigenvals ** -0.5) @ eigenvecs.T

    def _set_random_state(self, random_state: Optional[int]) -> None:
        """Store ``random_state`` (``None`` means 0) and the seed sequence from
        which :meth:`_call_key` spawns each call's Monte Carlo streams."""
        self.random_state = 0 if random_state is None else random_state
        check.integer(self.random_state, "random_state", 0)
        self._seeds = np.random.SeedSequence(self.random_state)

    def _call_key(self) -> int:
        """Seed for one call's Monte Carlo draws.

        Each call spawns a new key from ``random_state``, so successive calls
        (e.g. on chunks of a test set) use independent draws, while a sequence
        of calls is reproducible.
        """
        return int(self._seeds.spawn(1)[0].generate_state(1)[0])

    def _set_pool(self, X: np.ndarray) -> None:
        """Set the latent pool ``Z_full`` that counterfactuals resample from to
        the latent features of ``X``."""
        raise NotImplementedError

    def _ueifs(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Per-sample UEIFs of ``X`` for both averagings,
        ``{"cpi": (ueifs_X, ueifs_Z), "scpi": (ueifs_X, ueifs_Z)}``, each of
        shape (n, d), computed from the same counterfactual draws."""
        raise NotImplementedError

    def _explain(
        self, X: np.ndarray, y: Optional[np.ndarray], kwargs: Dict[str, Any]
    ) -> ExplanationResults:
        """Shared ``__call__``: aggregate the per-sample UEIFs of ``X``."""
        _refuse_averaging(kwargs)
        index = X.index if hasattr(X, "columns") else None
        X, y, names = self._evaluation(X, y)
        if getattr(self, "sampling_method", None) == "permutation" and len(X) < 2:
            raise ValueError(
                "sampling_method='permutation' permutes the explained rows, so "
                "it needs at least 2 of them"
            )
        ueifs = self._ueifs(X, y)
        n = X.shape[0]
        self._last_n = n
        return ExplanationResults(
            contribution_fields(ueifs),
            explainer_name=type(self).__name__,
            n=n,
            averagings=AVERAGINGS,
            feature_names=names,
            evaluation_index=index,
            latent_names=self.latent_names,
        )

    # ------------------------------------------------------------------
    # Printing
    # ------------------------------------------------------------------
    #: Attributes shown in the printed representation when present.
    _REPR_PARAMS = ("nsamples", "sampling_method", "random_state")

    def _repr_loss(self) -> str:
        loss = getattr(self, "loss", None)
        if loss is None:
            return "squared_error (default)"
        if isinstance(loss, str):
            return loss
        return getattr(loss, "__name__", type(loss).__name__)

    def _repr_lines(self) -> list:
        lines = [type(self).__name__]
        data = getattr(self, "data", None)
        if data is not None:
            shape = np.shape(data)
            if len(shape) == 2:
                lines.append(
                    f"  Background data: {shape[0]} samples x {shape[1]} features"
                )
            else:
                lines.append(f"  Background data: shape {shape}")
        else:
            lines.append("  Background data: none")
        params = [
            f"{k}={getattr(self, k)!r}" for k in self._REPR_PARAMS if hasattr(self, k)
        ]
        params.append(f"loss={self._repr_loss()}")
        lines.append("  Settings: " + ", ".join(params))
        diag = getattr(self, "diagnostics", None)
        if isinstance(diag, dict) and "latent_independence_label" in diag:
            lines.append(
                "  Diagnostics: latent independence "
                f"{diag.get('latent_independence_label')}, distribution fidelity "
                f"{diag.get('distribution_fidelity_label')}"
            )
        if getattr(self, "_last_n", None) is None:
            lines.append(
                "  Status: not yet applied; call explainer(X) to compute importance"
            )
        else:
            lines.append(
                f"  Status: importance computed on {getattr(self, '_last_n', None)} "
                "samples; call .conf_int() on the returned results"
            )
        return lines

    def __repr__(self) -> str:
        try:
            return "\n".join(self._repr_lines())
        except Exception:
            return type(self).__name__

    def __str__(self) -> str:
        return self.__repr__()

    def _ueif_from_counterfactuals(
        self,
        y_pred: np.ndarray,
        y_tilde_all: np.ndarray,
        averaging: str = "cpi",
        y_true: Optional[np.ndarray] = None,
        base_var: Optional[np.ndarray] = None,
        rep_var: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Per-feature uncentered EIF from counterfactual predictions.

        Generalises the L2 residual-difference importance to an arbitrary loss
        ``L = self._loss``.  The averaging order (formalised in the FDFI docs)
        is selected via ``averaging``:

        - ``'cpi'`` (the normalized FDFI convention): apply the loss to each
          replicate, average the loss differences, and multiply by one half —
          ``0.5 * E_b[L(r, ŷ_b) - L(r, ŷ)]``.  With outcomes and the squared
          error the orthogonalizing term ``(y - ŷ)(ŷ - E_b[ŷ_b])`` is added,
          which removes the first-order bias in the regression error.
        - ``'scpi'`` (Sobol-CPI): average the counterfactual predictions first,
          then apply the loss — ``L(r, E_b[ŷ_b]) - L(r, ŷ)``.

        When the baseline ``ŷ`` and the replicates ``ŷ_b`` are Monte Carlo
        averages (the EOT latent regression), ``base_var`` and ``rep_var`` are
        their Monte Carlo variances, and ``'cpi'`` removes the bias they cause
        under the squared error; without ``rep_var`` the replicates are taken
        to have the baseline's variance on average.  The
        squared error is recognized as the built-in ``squared_error`` or
        ``brier`` loss.

        The factor one half makes CPI target the same population quantity as
        SCPI under squared loss, an exact disentangling map, and a Bayes
        predictor.  It is the normalization used by the FDFI paper; conventional
        (unnormalized) CPI is twice this value.

        When ``y_true`` is provided the score is a difference of losses (the DFI
        / LOCO form, centred near zero for null features)::

            CPI  = 0.5 * E_b[L(y_true, ŷ_b) - L(y_true, ŷ)]
            SCPI = L(y_true, E_b[ŷ_b]) - L(y_true, ŷ)

        Otherwise it is the label-free form that uses the model's own prediction
        ``ŷ`` as the reference and subtracts the self-loss floor::

            CPI  = 0.5 * E_b[L(ŷ, ŷ_b) - L(ŷ, ŷ)]
            SCPI = L(ŷ, E_b[ŷ_b]) - L(ŷ, ŷ)

        For the squared error (and other losses with ``L(a, a) = 0``) this is the
        prediction shift ``(ŷ - ŷ_b)²``.  For a proper scoring rule such as
        log-loss or Brier it is the associated Bregman divergence between the
        baseline and counterfactual predictions (e.g. ``KL(ŷ ‖ ŷ_b)`` for
        log-loss), which is non-negative and ~0 for null features.  Non-proper /
        discontinuous losses (e.g. ``zero_one``) are not meaningful label-free;
        explainers require ``y`` for ``zero_one``.

        Parameters
        ----------
        y_pred : ndarray of shape (n,)
            Baseline predictions ``ŷ``: the model at the observed inputs, or the
            EOT latent regression at the observed latent features.
        y_tilde_all : ndarray of shape (B, n)
            Counterfactual predictions for the ``B`` Monte-Carlo replicates of
            the perturbed feature.
        averaging : {'cpi', 'scpi'}, default='cpi'
            Averaging order (see above).
        y_true : ndarray of shape (n,), optional
            True outcomes.  When omitted, the label-free divergence form above is
            used.
        base_var : ndarray of shape (n,), optional
            Monte Carlo variance of ``y_pred``; None when ``y_pred`` is exact.
        rep_var : ndarray of shape (n,), optional
            Monte Carlo variance of the counterfactual predictions, averaged
            over the ``B`` replicates (``'cpi'``).

        Returns
        -------
        ndarray of shape (n,)
            Per-sample uncentered EIF for the feature.
        """
        def loss(ref, pred):
            values = check.numeric(self._loss(ref, pred), "loss output")
            if values.shape != pred.shape:
                raise ValueError(
                    f"loss must return per-sample values of shape {pred.shape}, "
                    f"got {values.shape}"
                )
            # Boolean and unsigned losses cannot be subtracted as they are.
            return values if values.dtype.kind == "f" else values.astype(float)

        check.choice(averaging, "averaging", AVERAGINGS)
        squared = self._loss in (squared_error, brier)

        if y_true is None:
            # Label-free: reference is the model's own prediction; subtract the
            # self-loss floor L(ŷ, ŷ) so null features stay near zero. This is 0
            # for regression losses and the predictive entropy for proper
            # scoring rules (giving a Bregman divergence).
            ref = np.asarray(y_pred)
            base = loss(ref, ref)
        else:
            ref = np.asarray(y_true)
            base = loss(ref, y_pred)

        y_pred = np.asarray(y_pred, dtype=float)
        y_tilde_all = np.asarray(y_tilde_all, dtype=float)
        m = y_tilde_all.mean(axis=0)
        v0 = 0.0 if base_var is None else np.asarray(base_var, dtype=float)

        if averaging == "cpi":
            perturbed = loss(ref[None, :], y_tilde_all).mean(axis=0)
            if squared:
                # Each squared replicate loss carries the replicate's Monte
                # Carlo variance.
                perturbed = perturbed - (v0 if rep_var is None else rep_var)
            score = 0.5 * (perturbed - base)
            if squared and y_true is not None:
                # Orthogonalized CPI: (y - ŷ)(ŷ - mean_b ŷ_b) removes the
                # first-order bias in the regression error, so the expectation
                # matches the SCPI estimand.  The Monte Carlo noise of ŷ enters
                # -0.5 (y - ŷ)^2 and this product, hence + 1.5 v0.
                score = score + (ref - y_pred) * (y_pred - m) + 1.5 * v0
            elif squared:
                # 0.5 (ŷ - ŷ_b)^2 also carries half the variance of ŷ.
                score = score - 0.5 * v0
            return score

        # Sobol-CPI estimates the restricted prediction by averaging the
        # counterfactual predictions before evaluating the loss.
        return loss(ref, m) - base

    def _log(self, message: str, level: str = "INFO") -> None:
        """Consistent, verbosity-aware logging with unified style."""
        v = getattr(self, "verbose", False)
        if v is False:
            return
        if v in ("all", True, "final"):
            print(f"[FDFI][{level.upper()}] {message}")

    @staticmethod
    def _qualitative_score(
        value: float,
        thresholds: Tuple[float, float],
        lower_is_better: bool = True,
    ) -> str:
        """
        Return GOOD / MODERATE / POOR label based on thresholds.

        thresholds: (good_cutoff, moderate_cutoff); behavior flips if lower_is_better=False.
        """
        good, moderate = thresholds
        if lower_is_better:
            if value < good:
                return "GOOD"
            if value < moderate:
                return "MODERATE"
            return "POOR"
        if value > moderate:
            return "POOR"
        if value > good:
            return "MODERATE"
        return "GOOD"

    def _decode_from_Z(self, Z: np.ndarray) -> np.ndarray:
        """
        Decode latent-space samples to original feature space.

        Subclasses with disentanglement maps (OT/EOT/Flow) should implement this.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement latent decoding."
        )

    def _get_diagnostics_sources(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return default (X_orig, Z_full) used for diagnostics."""
        return self.data, getattr(self, "Z_full", None)

    def _compute_diagnostics(
        self,
        X_orig: Optional[np.ndarray] = None,
        Z_full: Optional[np.ndarray] = None,
        report_title: Optional[str] = None,
    ) -> Optional[dict]:
        """
        Compute and store generic disentanglement diagnostics.

        Diagnostics:
        - Latent independence: median distance correlation across latent dims.
        - Distribution fidelity: Maximum Mean Discrepancy (MMD) between
          original data and reconstructions.
        """
        if not self.compute_diagnostics:
            return None

        if X_orig is None or Z_full is None:
            default_X, default_Z = self._get_diagnostics_sources()
            if X_orig is None:
                X_orig = default_X
            if Z_full is None:
                Z_full = default_Z

        if X_orig is None or Z_full is None:
            return None

        # Neither diagnostic pairs rows: dCor uses Z alone, and the MMD compares
        # the distribution of X_orig with that of the decoded Z, so X_orig may
        # be a subset of a different size; only the widths must agree.
        check.check_columns(
            check.columns(X_orig, "X_orig"), self.feature_names, "X_orig"
        )
        X_arr = check.matrix(X_orig, "X_orig")
        Z_arr = check.matrix(Z_full, "Z_full", width=X_arr.shape[1])
        n = max(len(X_arr), len(Z_arr))
        X_use, Z_use = X_arr, Z_arr
        subset_size = None
        if (
            self.diagnostics_subset_max_samples is not None
            and n > self.diagnostics_subset_max_samples
        ):
            subset_size = int(self.diagnostics_subset_max_samples)

        dcor_matrix, median_dcor = compute_latent_independence(
            Z_use, subset_size=subset_size
        )
        dcor_label = self._qualitative_score(
            float(median_dcor),
            thresholds=self.latent_independence_thresholds,
            lower_is_better=True,
        )

        X_hat = self._decode_from_Z(Z_use)
        mmd_score = compute_mmd(X_use, X_hat, subset_size=subset_size)
        mmd_label = self._qualitative_score(
            float(mmd_score),
            thresholds=self.distribution_fidelity_thresholds,
            lower_is_better=True,
        )

        self.diagnostics = {
            "latent_names": self.latent_names
            or tuple(f"Z{i}" for i in range(Z_use.shape[1])),
            "latent_independence_dcor": dcor_matrix,
            "latent_independence_median": float(median_dcor),
            "distribution_fidelity_mmd": float(mmd_score),
            "latent_independence_label": dcor_label,
            "distribution_fidelity_label": mmd_label,
        }

        title = report_title if report_title is not None else self.__class__.__name__
        self._log(f"{title} Diagnostics", level="diag")
        self._log(
            f"Latent independence (median dCor): {median_dcor:.6f} [{dcor_label}]  "
            "-> lower is better",
            level="diag",
        )
        self._log(
            f"Distribution fidelity (MMD):       {mmd_score:.6f} [{mmd_label}]  "
            "-> lower is better",
            level="diag",
        )
        return self.diagnostics

    def diagnose(
        self,
        X_orig: Optional[np.ndarray] = None,
        Z_full: Optional[np.ndarray] = None,
        report_title: Optional[str] = None,
    ) -> dict:
        """
        Compute (or recompute) disentanglement diagnostics.

        Evaluates latent independence via pairwise distance correlation (dCor)
        and distribution fidelity via Maximum Mean Discrepancy (MMD).  Called
        automatically during ``__init__`` when ``compute_diagnostics=True``.
        Use this method to recompute diagnostics on a custom subset or after
        calling :meth:`set_flow`.

        Parameters
        ----------
        X_orig : np.ndarray of shape (n_samples, n_features), optional
            Original-space data to use for MMD fidelity check.  When *None*
            the background data stored during ``__init__`` is used.
        Z_full : np.ndarray of shape (n_samples, n_features), optional
            Pre-encoded latent representations.  When *None* the background
            latent data stored during ``__init__`` is used.
        report_title : str, optional
            Label shown in verbose logging output.

        Returns
        -------
        diagnostics : dict
            Dictionary with keys:

            ``latent_independence_dcor`` : np.ndarray
                Pairwise dCor matrix of shape ``(d, d)``.
            ``latent_independence_median`` : float
                Median off-diagonal dCor (lower = more independent).
            ``latent_independence_label`` : str
                Qualitative label ``'GOOD'``, ``'MODERATE'``, or ``'POOR'``.
            ``distribution_fidelity_mmd`` : float
                MMD between original and reconstructed distributions.
            ``distribution_fidelity_label`` : str
                Qualitative label ``'GOOD'``, ``'MODERATE'``, or ``'POOR'``.

        Raises
        ------
        ValueError
            If diagnostics are unavailable (e.g. ``compute_diagnostics=False``
            was set and no latent data is accessible).

        Examples
        --------
        >>> diag = explainer.diagnose()
        >>> print(diag["latent_independence_label"])  # 'GOOD' / 'MODERATE' / 'POOR'
        >>> print(diag["distribution_fidelity_mmd"])
        """
        diagnostics = self._compute_diagnostics(
            X_orig=X_orig,
            Z_full=Z_full,
            report_title=report_title,
        )
        if diagnostics is None:
            raise ValueError(
                "Diagnostics unavailable. Ensure diagnostics are enabled and latent data exists."
            )
        return diagnostics
    
    def __call__(
        self,
        X: np.ndarray,
        **kwargs: Any
    ) -> np.ndarray:
        """
        Compute feature importance for the given input.
        
        Parameters
        ----------
        X : numpy.ndarray or pandas.DataFrame
            Input data to explain. Shape (n_samples, n_features).
        **kwargs : dict
            Additional parameters for explanation.
        
        Returns
        -------
        numpy.ndarray
            Feature importance values. Shape (n_samples, n_features).
        
        Raises
        ------
        NotImplementedError
            This method must be implemented by subclasses.
        """
        n_samples, n_features = X.shape
        attributions = np.zeros((n_samples, n_features))
        
        raise NotImplementedError(
            "Explainer.__call__ must be implemented by subclasses"
        )
    
    def shap_values(
        self,
        X: np.ndarray,
        **kwargs: Any
    ) -> np.ndarray:
        """
        Compute SHAP-like values (alias for __call__).
        
        Parameters
        ----------
        X : numpy.ndarray or pandas.DataFrame
            Input data to explain.
        **kwargs : dict
            Additional parameters.
        
        Returns
        -------
        numpy.ndarray
            Feature importance values.
        """
        return self(X, **kwargs)
