"""
Cross-fitted DFI: the model, the transformation and the resampling pool are
fitted on the training rows of each fold, and importance is evaluated on the
held-out rows.
"""

import warnings
from typing import Any, Optional, Sequence, Union

import numpy as np

from .base import Explainer
from .flow import FlowExplainer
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
        fitted on each training fold. A binary classifier is explained
        through ``predict_proba(X)[:, 1]``, the probability of its second
        class, and the loss compares it with the indicator of that class,
        so any numeric coding of the two labels works; other classifiers
        are refused. A regressor is explained
        through ``predict``, and the binary losses ('brier', 'log_loss',
        'zero_one') need ``predict_proba``.
    explainer_class : type, default=OTExplainer
        :class:`OTExplainer`, :class:`EOTExplainer` or :class:`FlowExplainer`.
        A :class:`FlowExplainer` trains a flow on each training fold unless
        ``flow_model`` is given, for example a flow trained on an auxiliary
        sample.
    cv : int or cross-validation splitter, default=5
        Number of folds of a shuffled ``KFold``, or a splitter whose test sets
        partition the rows, such as ``KFold``, ``StratifiedKFold`` or
        ``GroupKFold``.
    random_state : int or sequence of int, default=0
        An integer seeds the shuffled ``KFold`` (when ``cv`` is an integer)
        and the fold explainers, each of which draws from its own stream
        spawned from it. A sequence gives the seed of each fold's explainer,
        in the order of the folds of ``cv``, which must then be a splitter.
    **explainer_kwargs
        Arguments of ``explainer_class``, such as ``nsamples`` or ``loss``.

    Notes
    -----
    Original-space results are always pooled over the folds. Latent-space
    results are kept only when the folds estimate the same latent coordinates:
    for :class:`OTExplainer` and :class:`EOTExplainer`, whose coordinates are
    the symmetric whitening of the fold's mean and covariance (and, with
    ``auto_epsilon``, use the fold's epsilon), so that they differ across folds
    only by estimation error, as the fitted predictors do; and for
    :class:`FlowExplainer` with a shared ``flow_model``. Flows trained on each
    fold define unrelated latent coordinates, so their results hold no
    latent-space fields.

    The whitening of :class:`OTExplainer` and :class:`EOTExplainer` needs more
    training rows than features in every fold, preferably several times as
    many. Otherwise the training rows do not span the feature space, the
    held-out rows are scaled up in the missing directions, and the scores have
    no meaning; a warning says so.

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
        random_state: Union[int, Sequence[int]] = 0,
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
        if isinstance(random_state, (int, np.integer)) and not isinstance(random_state, bool):
            check.integer(random_state, "random_state", 0)
        else:
            if isinstance(cv, int):
                raise TypeError(
                    "a sequence random_state gives the seeds of the folds of cv, "
                    "so cv must be a splitter such as KFold(...)"
                )
            if not isinstance(random_state, (list, tuple, np.ndarray)) or not len(random_state):
                raise ValueError(
                    "random_state must be a nonnegative integer or a sequence of them, "
                    f"got {random_state!r}"
                )
            for seed in random_state:
                check.integer(seed, "each seed of random_state", 0)
            random_state = [int(seed) for seed in random_state]
        for key in ("model", "data", "random_state", "method", "averaging"):
            if key in explainer_kwargs:
                raise TypeError(
                    f"{key} is not an argument of CrossFitExplainer's fold explainers"
                    + (
                        "; both averagings are computed, choose one with "
                        "results.conf_int(averaging=...)"
                        if key in ("method", "averaging")
                        else ""
                    )
                )
        self.estimator = estimator
        self.explainer_class = explainer_class
        self.cv = cv
        self.random_state = random_state
        self.explainer_kwargs = explainer_kwargs
        self._binary = resolve_loss(explainer_kwargs.get("loss")) in (brier, log_loss, zero_one)
        # Flows trained on each fold give unrelated latent coordinates.
        self._shared_latent = not issubclass(explainer_class, FlowExplainer) or (
            explainer_kwargs.get("flow_model") is not None
        )

    def _splitter(self):
        if not isinstance(self.cv, int):
            return self.cv
        from sklearn.model_selection import KFold

        return KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)

    def _predictor(self, fitted):
        from sklearn.base import is_classifier

        if is_classifier(fitted):
            classes = getattr(fitted, "classes_", ())
            if len(classes) != 2 or not callable(getattr(fitted, "predict_proba", None)):
                raise TypeError(
                    "CrossFitExplainer explains a classifier through the probability "
                    "of its second class, so it needs a binary classifier with "
                    f"predict_proba; got {len(classes)} classes"
                )
            return lambda X: fitted.predict_proba(X)[:, 1]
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
            Both averagings, in X-space and (see Notes) in Z-space, with
            ``n_folds`` equal to the number of folds.
        """
        from sklearn.base import clone, is_classifier

        named = hasattr(X, "columns")
        check.columns(X)
        values = check.matrix(X, "X", min_rows=2)
        n = values.shape[0]
        classifier = is_classifier(self.estimator)
        # A classifier is fitted on its own labels; the loss then compares the
        # probability of the second class with the indicator of that class.
        response = check.response(y, X, n, self._binary and not classifier)
        if response is None:
            raise ValueError("y is required: it is used to fit the estimator")
        # Checked on all rows: a training fold can hold two of several classes.
        if classifier and len(np.unique(response)) != 2:
            raise TypeError(
                "CrossFitExplainer needs a binary classifier, but y has "
                f"{len(np.unique(response))} classes"
            )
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

        smallest, d = min(len(train) for train, _ in folds), values.shape[1]
        if smallest <= d and not issubclass(self.explainer_class, FlowExplainer):
            warnings.warn(
                f"A training fold has {smallest} rows for {d} features. The "
                "whitening is fitted on the training rows only, so the scores "
                "of the held-out rows are not meaningful; use more rows, more "
                "folds or fewer features.",
                stacklevel=2,
            )

        kwargs = dict(self.explainer_kwargs)
        if named:
            kwargs.setdefault("model_input", "dataframe")
        if isinstance(self.random_state, list):
            if len(self.random_state) != len(folds):
                raise ValueError(
                    f"random_state gives {len(self.random_state)} seeds for "
                    f"{len(folds)} folds"
                )
            seeds = self.random_state
        else:
            seeds = [
                int(s.generate_state(1)[0])
                for s in np.random.SeedSequence(self.random_state).spawn(len(folds))
            ]
        ueifs = {a: [np.empty(values.shape), np.empty(values.shape)] for a in AVERAGINGS}
        explainers, names = [], None
        for (train, test), seed in zip(folds, seeds):
            fitted = clone(self.estimator).fit(rows(train), response[train])
            explainer = self.explainer_class(
                self._predictor(fitted),
                rows(train),
                random_state=seed,
                **kwargs,
            )
            y_test = response[test]
            if classifier:
                y_test = (y_test == fitted.classes_[1]).astype(float)
            fold = explainer(rows(test), y=y_test)
            names = fold.feature_names
            for averaging in AVERAGINGS:
                ueifs[averaging][0][test] = fold.get_ueifs_X(averaging=averaging)
                ueifs[averaging][1][test] = fold.get_ueifs_Z(averaging=averaging)
            explainers.append(explainer)
        self.fold_explainers_ = explainers
        self.folds_ = folds
        K = len(folds)
        if not self._shared_latent:
            for u in ueifs.values():
                u[1] = None
        return ExplanationResults(
            contribution_fields({a: tuple(u) for a, u in ueifs.items()}, n_folds=K),
            explainer_name=f"{self.explainer_class.__name__}, {K}-fold cross-fitted",
            n=n,
            averagings=AVERAGINGS,
            feature_names=names,
            evaluation_index=X.index if named else None,
            n_folds=K,
            latent_names=explainers[0].latent_names if self._shared_latent else None,
        )

    def __repr__(self) -> str:
        return (
            f"CrossFitExplainer({type(self.estimator).__name__}, "
            f"explainer_class={self.explainer_class.__name__}, cv={self.cv!r}, "
            f"random_state={self.random_state})"
        )
