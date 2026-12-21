"""
Cross-fitted DFI explainer for valid inference at small sample sizes.
"""

import numpy as np
from typing import Optional, Union, Callable, Any
from .base import Explainer
from .. import _validation as check
from ..results import ExplanationResults
from .ot import OTExplainer


# Why the results of Crossfitting on new data hold no pseudo outcomes.
_NO_UEIFS_NEW_DATA = (
    "These results come from Crossfitting on new data (cf(X_new)): each of the "
    "{K} fold explainers computes pseudo outcomes for X_new, and only their "
    "averaged estimates and pooled standard errors are kept, so there are no "
    "pseudo outcomes of each observation. get_ueifs_X(), get_ueifs_Z() and group "
    "inference (conf_int(groups=...)) need them; use the results of cf(), the "
    "cross-fitted run on the data, or explain X_new with a single explainer."
)


class Crossfitting(Explainer):
    """
    Cross-fitted DFI explainer for valid inference at small sample sizes.

    Wraps any Explainer subclass and performs cross-fitting using a
    scikit-learn cross-validation splitter.  A scikit-learn estimator passed
    as ``model`` is refitted on the training portion of each split, the
    latent resampling pool is restricted to that portion, and importance is
    evaluated on the held-out portion.  The disentanglement map itself (the
    OT/EOT whitening or the trained flow) is fitted on the full ``data`` in
    every split, so this is a partial out-of-fold wrapper rather than full
    nuisance cross-fitting.  A callable ``model`` is not refitted.

    The results of the cross-fitted run (``results = explainer()``) support
    ``results.conf_int()``, also with ``groups``.
    They hold the held-out pseudo outcomes of each observation
    (``get_ueifs_X()``, ``get_ueifs_Z()``) and the number of folds
    ``results.n_folds``; standard errors use ``sqrt(n (K - 1) / K)``, so do
    not compute inference from the pseudo outcomes directly, but use
    ``results.conf_int()`` or ``fdfi.inference.conf_int(ueifs,
    groups=np.arange(d), n_folds=results.n_folds)``, where each feature is
    its own group, so that a feature with a negative mean is set to 0.

    The results of scoring new data (``explainer(X_new)``) average the
    estimates of the fold explainers and pool their standard errors, and keep
    no pseudo outcomes of each observation: they support feature-level
    ``conf_int()``, while ``get_ueifs_X()``, ``get_ueifs_Z()`` and
    ``conf_int(groups=...)`` raise ``ValueError``.

    Parameters
    ----------
    model : callable or estimator
        A fixed prediction function or an estimator fitted on each training fold.
    data : numpy.ndarray or pandas.DataFrame
        Full dataset.  Shape (n, d).
    explainer_class : type, default=OTExplainer
        The explainer class to instantiate per split.  Must be a subclass
        of Explainer (e.g., OTExplainer, EOTExplainer, FlowExplainer).
    cv : int or sklearn cross-validation splitter, default=5
        Controls how data is split for cross-fitting.
        Pass an ``int`` for ``KFold(n_splits=cv, shuffle=True)``,
        or any scikit-learn splitter instance (e.g. ``KFold``,
        ``StratifiedKFold``, ``ShuffleSplit``, ``RepeatedKFold``,
        ``GroupKFold``).  Any object implementing
        ``.split(X, y, groups)`` is accepted.
    y : array-like of shape (n,), optional
        Target / response variable.  Required only when using a stratified
        splitter so that fold assignment preserves class distribution.
    groups : array-like of shape (n,), optional
        Group labels for group-aware splitters (``GroupKFold``, etc.).
    random_state : int or None, default=0
        Seed for the default ``KFold`` splitter (when *cv* is int) and for the
        fold explainers, each of which gets its own seed spawned from it.
        ``None`` draws fresh entropy, so results are not reproducible.
    **kwargs : dict
        Additional keyword arguments forwarded to each split's explainer
        constructor (e.g., nsamples, epsilon, sampling_method, num_steps).

    Attributes
    ----------
    cv_ : sklearn splitter instance
        The resolved cross-validation splitter.
    fold_explainers : list[Explainer]
        The fitted explainer instances (one per split).
    fold_indices : list[tuple[numpy.ndarray, numpy.ndarray]]
        ``(train_idx, test_idx)`` for each split.
    """

    _accept_estimator = True

    def _repr_lines(self) -> list:
        lines = super()._repr_lines()
        n_folds = getattr(getattr(self, "cv_", None), "n_splits", "?")
        explainer_class = getattr(self, "explainer_class", None)
        base = getattr(explainer_class, "__name__", str(explainer_class))
        lines.insert(2, f"  Cross-fitting: {base} on {n_folds} folds")
        return lines

    def __init__(
        self,
        model: Callable[[np.ndarray], np.ndarray],
        data: np.ndarray,
        explainer_class: type = OTExplainer,
        cv: Union[int, Any] = 5,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None,
        cv_kwargs: Optional[dict] = None,
        random_state: Optional[int] = 0,
        **kwargs: Any,
    ):
        # Remove fit_flow from kwargs before passing to super() and child explainers
        # so it doesn't conflict with the hardcoded fit_flow=False below.
        kwargs.pop("fit_flow", None)
        super().__init__(model, data, fit_flow=False, **kwargs)
        if self.data is None:
            raise ValueError("data is required for Crossfitting")
        if not isinstance(explainer_class, type) or not issubclass(
            explainer_class, Explainer
        ):
            raise TypeError("explainer_class must be an Explainer subclass")
        if random_state is not None:
            check.integer(random_state, "random_state", 0)
        if cv_kwargs is not None and not isinstance(cv_kwargs, dict):
            raise TypeError("cv_kwargs must be a dictionary")
        self._data_index = data.index.copy(deep=True) if hasattr(data, "columns") else None
        self.explainer_class = explainer_class
        self.y = check.response(y, data, len(self.data), self._binary)
        for key, value in [("groups", groups), *(cv_kwargs or {}).items()]:
            if key in ("groups", "y") and value is not None:
                if np.shape(value) != (len(self.data),):
                    raise ValueError(f"{key} must have one entry per row of data")
                check.check_index(data, value, key)
        self.groups = np.asarray(groups) if groups is not None else None
        # cv_kwargs: extra keyword arguments forwarded to cv.split().
        # Overrides the defaults (y=self.y, groups=self.groups).
        # Use case: pass discrete class labels to StratifiedKFold when y
        # is continuous (e.g. standardized), e.g. cv_kwargs={"y": y_binary}.
        self.cv_kwargs = cv_kwargs or {}
        self.random_state = random_state
        self.cf_kwargs = kwargs

        self.cv_ = self._resolve_cv(cv)
        self.fold_explainers: list = []
        self.fold_indices: list = []

    # ------------------------------------------------------------------
    # CV resolution
    # ------------------------------------------------------------------

    def _resolve_cv(self, cv: Union[int, Any]) -> Any:
        """Resolve *cv* parameter to a scikit-learn splitter instance."""
        if isinstance(cv, (int, np.integer)):
            check.integer(cv, "cv", 2, len(self.data))
            if self.random_state is not None:
                check.integer(self.random_state, "random_state", 0, 2**32 - 1)
            from sklearn.model_selection import KFold
            return KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        # Accept any object with a .split() method
        if not callable(getattr(cv, "split", None)):
            raise TypeError(
                f"cv must be an int or an object with a .split() method, "
                f"got {type(cv)}"
            )
        return cv

    # ------------------------------------------------------------------
    # __call__
    # ------------------------------------------------------------------

    def __call__(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
    ) -> ExplanationResults:
        """
        Compute cross-fitted feature importance.

        If *X* is ``None``, performs full cross-fitting on ``self.data``:
        each split's test set is the held-out portion of the data.

        If *X* is provided, uses the ensemble of fitted fold explainers
        to compute importance on *X* and averages the results.

        Parameters
        ----------
        X : numpy.ndarray, pandas.DataFrame or None
            If None, cross-fit on ``self.data``. Otherwise, average the fold
            estimates on new observations of shape (m, d).
        y : numpy.ndarray or pandas.Series, optional
            Outcomes for new data ``X``, shape (m,), used by the loss as in
            the wrapped explainer. Cross-fitting uses the ``y`` given at
            construction.

        Returns
        -------
        ExplanationResults
            Result with ``get_*()`` accessors, ``summary_frame()`` and
            ``conf_int()``. Same fields as OT / Flow:
            ``phi_X, std_X, se_X, phi_Z, std_Z, se_Z``.
        """
        if X is not None:
            return self._ensemble_predict(X, y)
        if y is not None:
            raise ValueError(
                "y is only used with new data X; pass the outcomes for "
                "cross-fitting to Crossfitting(y=...)."
            )
        return self._crossfit()

    # ------------------------------------------------------------------
    # Internal: cross-fit on self.data
    # ------------------------------------------------------------------

    @staticmethod
    def _fold_indices(train, test, n):
        parts = []
        for part, values in (("training", train), ("test", test)):
            idx = np.asarray(values)
            if idx.dtype.kind == "b" and idx.shape == (n,):
                idx = np.flatnonzero(idx)
            if (
                idx.ndim != 1
                or not idx.size
                or idx.dtype.kind not in "iu"
                or idx.min() < 0
                or idx.max() >= n
            ):
                raise ValueError(
                    f"cv.split() must yield nonempty row indices in [0, {n})"
                )
            if np.unique(idx).size != idx.size:
                raise ValueError(
                    f"cv.split() returned duplicate {part} row indices within a fold"
                )
            parts.append(idx)
        if np.intersect1d(*parts).size:
            raise ValueError(
                "cv.split() training and test rows must be disjoint within a fold"
            )
        return parts

    def _crossfit(self) -> ExplanationResults:
        """Cross-fit and return ExplanationResults with get_*() accessors.

        Returns
        -------
        ExplanationResults
            Aggregated importance and uncertainty for evaluated samples.
        """
        n, d = self.data.shape
        self.fold_explainers = []
        self.fold_indices = []

        # Detect whether the model is a sklearn-style estimator that should
        # be cloned and refitted per fold (true cross-fitting of the predictor).
        named = self.feature_names if self.model_input != "array" else None
        background = check.named_matrix(self.data, self.feature_names)

        # Collect per-sample UEIFs; support overlapping test sets
        ueif_counts = np.zeros(n, dtype=int)
        ueifs_X_accum = np.zeros((n, d))
        ueifs_Z_accum = np.zeros((n, d))

        _split_kw = {"y": self.y, "groups": self.groups}
        _split_kw.update(self.cv_kwargs)
        # Each fold draws its own counterfactuals and coupling noise; a shared
        # seed would give rows in different folds identical draws.
        seeds = np.random.SeedSequence(self.random_state)
        for train_idx, test_idx in self.cv_.split(self.data, **_split_kw):
            train_idx, test_idx = self._fold_indices(train_idx, test_idx, n)
            self.fold_indices.append((train_idx, test_idx))

            if self._is_estimator:
                from sklearn.base import clone
                if self.y is None:
                    raise ValueError(
                        "y must be provided to Crossfitting when model is a "
                        "sklearn estimator so it can be refitted per fold."
                    )
                fold_clf = clone(self.model)
                fold_clf.fit(
                    check.named_matrix(self.data[train_idx], named), self.y[train_idx]
                )
                if hasattr(fold_clf, "predict_proba") and hasattr(fold_clf, "classes_"):
                    if len(fold_clf.classes_) == 2:
                        fold_model = lambda X_, clf=fold_clf: clf.predict_proba(X_)[:, 1]
                    else:
                        fold_model = lambda X_, clf=fold_clf: clf.predict(X_)
                else:
                    fold_model = lambda X_, clf=fold_clf: clf.predict(X_)
            else:
                fold_model = self.model

            # Build fold explainer on FULL data so that covariance / whitening
            # uses all n observations (matches refit_cov=False in the reference).
            # This avoids rank-deficiency when d > n_train (half the data).
            # Diagnostics are suppressed because the latent pool of all n
            # samples is immediately replaced by the training fold's below.
            fold_kwargs = {"compute_diagnostics": False}
            fold_kwargs.update(self.cf_kwargs)
            if self._is_estimator and named is not None:
                fold_kwargs["model_input"] = "dataframe"
            fold_exp = self.explainer_class(
                model=fold_model,
                data=background,
                random_state=int(seeds.spawn(1)[0].generate_state(1)[0]),
                **fold_kwargs,
            )
            # Counterfactuals resample from the training fold only.
            fold_exp._set_pool(self.data[train_idx])
            self.fold_explainers.append(fold_exp)

            X_test = self.data[test_idx]
            y_test = self.y[test_idx] if self.y is not None else None
            ueifs_X_fold, ueifs_Z_fold = fold_exp._ueifs(X_test, y_test)

            # Accumulate (handles overlapping test sets by averaging later)
            for local_i, global_i in enumerate(test_idx):
                ueifs_X_accum[global_i] += ueifs_X_fold[local_i]
                ueifs_Z_accum[global_i] += ueifs_Z_fold[local_i]
                ueif_counts[global_i] += 1

        # Average for samples that appeared in multiple test sets
        if not self.fold_explainers:
            raise ValueError("cv.split() yielded no folds")
        seen = ueif_counts > 0
        ueifs_X_accum[seen] /= ueif_counts[seen, None]
        ueifs_Z_accum[seen] /= ueif_counts[seen, None]

        # Keep only the samples that were actually evaluated
        ueifs_X = ueifs_X_accum[seen]
        ueifs_Z = ueifs_Z_accum[seen]
        n_eff = int(seen.sum())

        # Null-threshold for the feature estimates: zero out features whose mean
        # UEIF is negative (matches the DFI paper: features with E[UEIF] < 0
        # have no evidence of importance). Applied to a *copy* so that the
        # stored pseudo outcomes remain unthresholded — conf_int(groups=...)
        # can then apply its own threshold_null flag on the raw arrays.
        ueifs_X_thresh = ueifs_X.copy()
        ueifs_Z_thresh = ueifs_Z.copy()
        for arr in (ueifs_X_thresh, ueifs_Z_thresh):
            null_mask = arr.mean(axis=0) < 0
            arr[:, null_mask] = 0.0

        # SE with n_folds correction to match the DFI paper:
        #   sqn_eff = sqrt(n) * sqrt((n_folds-1)/n_folds)
        # For n_folds=2 this gives sqn_eff = sqrt(n/2), which is sqrt(2)× larger
        # than the naive sqrt(n), resulting in more conservative inference.
        n_folds = getattr(self.cv_, "n_splits", 1)
        sqn_eff = np.sqrt(n_eff)
        if n_folds > 1:
            sqn_eff *= np.sqrt((n_folds - 1) / n_folds)

        ddof = 1 if n_eff > 1 else 0
        results = {
            "phi_X": ueifs_X_thresh.mean(axis=0),
            "std_X": ueifs_X_thresh.std(axis=0),
            "se_X": ueifs_X_thresh.std(axis=0, ddof=ddof) / sqn_eff,
            "phi_Z": ueifs_Z_thresh.mean(axis=0),
            "std_Z": ueifs_Z_thresh.std(axis=0),
            "se_Z": ueifs_Z_thresh.std(axis=0, ddof=ddof) / sqn_eff,
            "ueifs_X": ueifs_X,
            "ueifs_Z": ueifs_Z,
        }
        self._last_n = n_eff
        # conf_int(groups=...) uses the same sqrt(n (K-1)/K) scale.
        return ExplanationResults(
            results,
            explainer_name=type(self).__name__,
            n=n_eff,
            n_folds=n_folds,
            # The accumulator is in input order, including each held-out row once.
            evaluation_index=self._data_index[seen] if self._data_index is not None else None,
            method=self._fold_method(),
            feature_names=self.feature_names,
        )

    # ------------------------------------------------------------------
    # Internal: ensemble prediction on new data
    # ------------------------------------------------------------------

    def _ensemble_predict(
        self, X: np.ndarray, y: Optional[np.ndarray]
    ) -> ExplanationResults:
        """Predict with the fitted folds.

        Returns
        -------
        ExplanationResults
            Importance and uncertainty on the new data.
        """
        X, y, names = self._evaluation(X, y)
        if not self.fold_explainers:
            # No fold explainers yet — run cross-fitting first
            self._crossfit()

        n = X.shape[0]
        phi_X_list, phi_Z_list = [], []
        se_X_list, se_Z_list = [], []

        for fold_exp in self.fold_explainers:
            # The fold's own estimates (CPI for FlowExplainer method='both'),
            # as in the cross-fitted run.
            r = self._moments(*fold_exp._ueifs(X, y))
            phi_X_list.append(r["phi_X"])
            phi_Z_list.append(r["phi_Z"])
            se_X_list.append(r["se_X"])
            se_Z_list.append(r["se_Z"])

        K = len(self.fold_explainers)
        phi_X = np.mean(phi_X_list, axis=0)
        phi_Z = np.mean(phi_Z_list, axis=0)

        # Pooled SE: sqrt( mean of se_k^2 ) — accounts for within-fold variance
        se_X = np.sqrt(np.mean(np.array(se_X_list) ** 2, axis=0))
        se_Z = np.sqrt(np.mean(np.array(se_Z_list) ** 2, axis=0))

        std_X = se_X * np.sqrt(n)
        std_Z = se_Z * np.sqrt(n)

        results = {
            "phi_X": phi_X,
            "std_X": std_X,
            "se_X": se_X,
            "phi_Z": phi_Z,
            "std_Z": std_Z,
            "se_Z": se_Z,
        }
        self._last_n = n
        return ExplanationResults(
            results,
            explainer_name=type(self).__name__,
            n=n,
            n_folds=K,
            no_ueifs_reason=_NO_UEIFS_NEW_DATA.format(K=K),
            feature_names=names,
            method=self._fold_method(),
        )

    def _fold_method(self) -> Optional[str]:
        """Importance method of the fold explainers' UEIFs; a FlowExplainer
        with method='both' contributes its CPI UEIFs (see ``_ueifs``)."""
        if not self.fold_explainers:
            return None
        method = getattr(self.fold_explainers[0], "method", None)
        return "cpi" if method == "both" else method
