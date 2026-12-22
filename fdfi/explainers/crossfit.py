"""
Cross-fitted DFI: the model, the transformation and the resampling pool are
fitted on the training rows of each fold, and importance is evaluated on the
held-out rows.
"""

from typing import Any, Optional

import numpy as np

from .base import Explainer
from .ot import OTExplainer
from .. import _validation as check
from ..losses import brier, log_loss, resolve_loss, zero_one
from ..results import AVERAGINGS, ExplanationResults, contribution_fields


class CrossFitExplainer:
    """
    Cross-fitted DFI explainer.

    For each fold of a scikit-learn cross-validation splitter, a clone of
    ``estimator`` is fitted on the training rows, an explainer of class
    ``explainer_class`` is built on the same rows (so that its
    transformation and resampling pool use them only), and the held-out
    rows are explained. Calling the object returns one
    :class:`~fdfi.results.ExplanationResults` with the contributions of
    every row from the fold that held it out, in input order, for both
    averagings; ``results.conf_int()`` then uses ``sqrt(n (K - 1) / K)`` in
    place of ``sqrt(n)`` in the standard errors, with ``K`` folds.

    Parameters
    ----------
    estimator : scikit-learn estimator
        Unfitted estimator with ``fit`` and ``predict``; it is cloned and
        fitted on each training fold. For the binary losses ('brier',
        'log_loss', 'zero_one'), the explainers use ``predict_proba(X)[:, 1]``.
    explainer_class : type, default=OTExplainer
        :class:`OTExplainer`, :class:`EOTExplainer` or :class:`FlowExplainer`.
        A :class:`FlowExplainer` trains a flow on each training fold unless
        ``flow_model`` is given, for example a flow trained on an auxiliary
        sample.
    cv : int or cross-validation splitter, default=5
        Number of folds of a shuffled ``KFold``, or a splitter whose test sets
        partition the rows, such as ``KFold``, ``StratifiedKFold`` or
        ``GroupKFold``.
    random_state : int, default=0
        Seed of the shuffled ``KFold`` (when ``cv`` is an integer) and of the
        fold explainers, each of which draws from its own stream.
    **explainer_kwargs
        Arguments of ``explainer_class``, such as ``nsamples`` or ``loss``.

    Attributes
    ----------
    fold_explainers_ : list of Explainer
        The fitted explainer of each fold, after a call.
    folds_ : list of (numpy.ndarray, numpy.ndarray)
        Training and test row positions of each fold, after a call.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> cfe = CrossFitExplainer(RandomForestRegressor(random_state=0),
    ...                         explainer_class=OTExplainer, cv=5, nsamples=50)
    >>> results = cfe(X, y)
    >>> print(results.conf_int().summary())
    """

    def __init__(
        self,
        estimator: Any,
        explainer_class: type = OTExplainer,
        cv: Any = 5,
        random_state: int = 0,
        **explainer_kwargs: Any,
    ):
        if not all(callable(getattr(estimator, a, None)) for a in ("fit", "predict")):
            raise TypeError(
                "estimator must be an unfitted estimator with fit and predict, "
                f"got {type(estimator).__name__}"
            )
        if not isinstance(explainer_class, type) or not issubclass(explainer_class, Explainer):
            raise TypeError("explainer_class must be an Explainer subclass")
        if isinstance(cv, int) and not isinstance(cv, bool):
            check.integer(cv, "cv", 2)
        elif not callable(getattr(cv, "split", None)):
            raise TypeError("cv must be an integer or a splitter with a split method")
        check.integer(random_state, "random_state", 0)
        for key in ("model", "data", "random_state", "method"):
            if key in explainer_kwargs:
                raise TypeError(
                    f"{key} is not an argument of CrossFitExplainer's fold explainers"
                    + (
                        "; both averagings are computed, choose one with "
                        "results.conf_int(averaging=...)" if key == "method" else ""
                    )
                )
        self.estimator = estimator
        self.explainer_class = explainer_class
        self.cv = cv
        self.random_state = random_state
        self.explainer_kwargs = explainer_kwargs
        self._binary = resolve_loss(explainer_kwargs.get("loss")) in (brier, log_loss, zero_one)

    def _splitter(self):
        if not isinstance(self.cv, int):
            return self.cv
        from sklearn.model_selection import KFold

        return KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)

    def _predictor(self, fitted):
        if not self._binary:
            return fitted.predict
        if not callable(getattr(fitted, "predict_proba", None)):
            raise TypeError("the binary losses need an estimator with predict_proba")
        return lambda X: fitted.predict_proba(X)[:, 1]

    def __call__(self, X: Any, y: Any, cv_groups: Optional[Any] = None) -> ExplanationResults:
        """
        Cross-fit and explain every row of ``X`` from the fold that holds it out.

        Parameters
        ----------
        X : numpy.ndarray or pandas.DataFrame of shape (n, d)
            Features.
        y : numpy.ndarray or pandas.Series of shape (n,)
            Outcomes, used to fit the estimator and by the loss.
        cv_groups : array-like of shape (n,), optional
            Group labels passed to ``cv.split``, e.g. for ``GroupKFold``.

        Returns
        -------
        ExplanationResults
            Both averagings, in X- and Z-space, with ``n_folds`` equal to the
            number of folds.
        """
        from sklearn.base import clone

        named = hasattr(X, "columns")
        check.columns(X)
        values = check.matrix(X, "X", min_rows=2)
        n = values.shape[0]
        response = check.response(y, X, n, self._binary)
        if response is None:
            raise ValueError("y is required: it is used to fit the estimator")
        if cv_groups is not None and np.shape(cv_groups) != (n,):
            raise ValueError("cv_groups must have one entry per row of X")
        rows = (lambda idx: X.iloc[idx]) if named else (lambda idx: values[idx])

        folds = []
        count = np.zeros(n, dtype=int)
        for train, test in self._splitter().split(values, response, cv_groups):
            train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
            if np.intersect1d(train, test).size:
                raise ValueError("each fold's training and test rows must be disjoint")
            np.add.at(count, test, 1)
            folds.append((train, test))
        if len(folds) < 2 or not np.all(count == 1):
            raise ValueError(
                "CrossFitExplainer needs at least two folds whose test sets "
                "partition the rows (each row held out once), as in KFold, "
                "StratifiedKFold or GroupKFold"
            )

        kwargs = dict(self.explainer_kwargs)
        if named:
            kwargs.setdefault("model_input", "dataframe")
        seeds = np.random.SeedSequence(self.random_state).spawn(len(folds))
        ueifs = {a: [np.empty(values.shape), np.empty(values.shape)] for a in AVERAGINGS}
        explainers, names = [], None
        for (train, test), seed in zip(folds, seeds):
            fitted = clone(self.estimator).fit(rows(train), response[train])
            explainer = self.explainer_class(
                self._predictor(fitted),
                rows(train),
                random_state=int(seed.generate_state(1)[0]),
                **kwargs,
            )
            fold = explainer(rows(test), y=response[test])
            names = fold.feature_names
            for averaging in AVERAGINGS:
                ueifs[averaging][0][test] = fold.get_ueifs_X(averaging=averaging)
                ueifs[averaging][1][test] = fold.get_ueifs_Z(averaging=averaging)
            explainers.append(explainer)
        self.fold_explainers_ = explainers
        self.folds_ = folds
        K = len(folds)
        return ExplanationResults(
            contribution_fields({a: tuple(u) for a, u in ueifs.items()}, n_folds=K),
            explainer_name=f"{self.explainer_class.__name__}, {K}-fold cross-fitted",
            n=n,
            averagings=AVERAGINGS,
            feature_names=names,
            evaluation_index=X.index if named else None,
            n_folds=K,
        )

    def __repr__(self) -> str:
        return (
            f"CrossFitExplainer({type(self.estimator).__name__}, "
            f"explainer_class={self.explainer_class.__name__}, cv={self.cv!r}, "
            f"random_state={self.random_state})"
        )
