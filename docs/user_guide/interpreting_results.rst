Interpreting Results
====================

After calling an explainer, FDFI returns two kinds of objects: the
``ExplanationResults`` from ``explainer(X_test)`` and the ``ConfIntResults``
from ``results.conf_int()``. This page explains what every getter
means and when to prefer X-space versus Z-space attribution.

.. contents:: On this page
   :local:
   :depth: 2

----

The ExplanationResults Object
-----------------------------

Calling any working explainer returns an object with the following getters:

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Getter
     - Shape
     - Description
   * - ``get_phi_X()``
     - ``(d,)``
     - Mean UEIF (uncentered efficient influence function) in the **original
       feature space**.  Summarises how much each original feature contributes
       to prediction variance across the test set.
   * - ``get_se_X()``
     - ``(d,)``
     - Standard error of ``phi_X`` (across test samples).  Use this for error
       bars in :func:`~fdfi.plots.summary_bar` and confidence intervals in
       :meth:`~fdfi.results.ExplanationResults.conf_int`.
   * - ``get_std_X()``
     - ``(d,)``
     - Standard deviation of per-sample UEIFs in X-space (``se_X * sqrt(n)``).
   * - ``get_phi_Z()``
     - ``(d,)``
     - Mean UEIF in the **latent (disentangled) space**.  Because features are
       approximately independent in Z-space, each ``phi_Z[j]`` measures the
       *intrinsic* contribution of latent dimension *j* without correlation
       confounding.
   * - ``get_se_Z()``
     - ``(d,)``
     - Standard error of ``phi_Z``.
   * - ``get_std_Z()``
     - ``(d,)``
     - Standard deviation of per-sample UEIFs in Z-space.
   * - ``get_ueifs_X()``
     - ``(n_test, d)``
     - Per-sample UEIFs (observation-level pseudo outcomes) in X-space; their
       column means are ``phi_X``.
   * - ``get_ueifs_Z()``
     - ``(n_test, d)``
     - Per-sample UEIFs in Z-space.

The object also provides the inference method ``conf_int()``, computed from
the values it holds. Calling the explainer again returns a new object and
leaves this one unchanged, and ``conf_int()`` can be called repeatedly with
different settings.

With ``FlowExplainer(method='both')`` these getters return CPI, the same
getters with the suffix ``_scpi`` (``get_phi_X_scpi()``, ...) return SCPI, and
``conf_int()`` and ``conf_int_scpi()`` test CPI and SCPI.

Per-Sample UEIFs
~~~~~~~~~~~~~~~~

``results.get_ueifs_X()`` and ``results.get_ueifs_Z()`` return the per-sample
attributions, each of shape ``(n_test, d)``. They belong to the results of one
call; the explainer does not keep them.

.. warning::

   For the results of ``Crossfitting`` (``results = cf()``), the per-sample
   UEIFs are held-out values pooled over ``K = results.n_folds`` folds. Their
   standard error uses ``sqrt(n (K - 1) / K)`` rather than ``sqrt(n)``, and
   ``get_phi_X()`` sets the estimate of a feature with a negative mean to 0,
   so computing the mean and standard error of ``get_ueifs_X()`` or
   ``get_ueifs_Z()`` directly gives wrong results. For inference use
   ``results.conf_int()``, or
   ``fdfi.inference.conf_int(results.get_ueifs_X(), groups=np.arange(d),
   n_folds=results.n_folds)`` (each feature its own group, so that, as in
   ``Crossfitting``, a feature with a negative mean is set to 0).

   ``Crossfitting`` on new data (``cf(X_new)``) averages, for each row of ``X_new``, the per-sample UEIFs of
   the fold explainers and stores them, so its results behave like those of
   a single explainer: ``get_ueifs_X()``, ``get_ueifs_Z()`` and every
   ``conf_int()`` option work, and ``results_new.n_folds`` is 1 because
   ``X_new`` is not split.

These are used by :func:`~fdfi.plots.summary_plot` (beeswarm),
:func:`~fdfi.plots.waterfall_plot`, :func:`~fdfi.plots.force_plot`,
:func:`~fdfi.plots.dependence_plot`, and
:meth:`~fdfi.results.ExplanationResults.conf_int` with ``groups=``.

.. code-block:: python

   results = explainer(X_test)

   # Global bar chart
   from fdfi.plots import summary_bar, summary_plot
   summary_bar(results.get_phi_X(), results.get_se_X(), feature_names=feature_names)

   # Per-sample beeswarm
   summary_plot(results.get_ueifs_X(), features=X_test, feature_names=feature_names)

X-space vs. Z-space
~~~~~~~~~~~~~~~~~~~~

Both spaces answer different questions:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Attribute
     - When to prefer it
   * - ``get_phi_X()`` / ``ueifs_X``
     - Importance of the *original observed* features.  Accounts for the
       correlation structure (correlated features share credit via the Jacobian).
       Use this for feature selection, model debugging, and reporting to
       stakeholders.
   * - ``get_phi_Z()`` / ``ueifs_Z``
     - Importance of the *latent independent* dimensions.  Each dimension's
       contribution is orthogonal to all others.  Use this for theoretical
       analysis or when you specifically want correlation-free attribution.

----

The ``conf_int()`` Object
--------------------------

:meth:`~fdfi.results.ExplanationResults.conf_int` returns a ``ConfIntResults`` with the
following getters (arrays have length ``d`` for feature-level output, or length
``G`` for group-level output):

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Getter
     - Type
     - Description
   * - ``get_score()``
     - ``ndarray (d,)``
     - Estimated feature importance — the mean UEIF (after optional null
       thresholding).  This is the point estimate used as the centre of the CI.
   * - ``get_se()``
     - ``ndarray (d,)``
     - Standard error after variance-floor regularisation.  The floor prevents
       near-zero SEs from inflating z-scores for unimportant features.
   * - ``get_zscore()``
     - ``ndarray (d,)``
     - Signed z-statistic: ``(score - margin) / se``.  Positive means feature
       importance exceeds the margin.
   * - ``get_ranking()``
     - ``ndarray[int] (d,)``
     - Rank by descending z-score; ``1`` = most important.
   * - ``get_ci_lower()``
     - ``ndarray (d,)``
     - Lower confidence-interval bound.  ``-inf`` when
       ``alternative='less'``.
   * - ``get_ci_upper()``
     - ``ndarray (d,)``
     - Upper confidence-interval bound.  ``+inf`` when
       ``alternative='greater'``.
   * - ``get_ci()``
     - ``(ndarray, ndarray)``
     - Both bounds as ``(lower, upper)``.
   * - ``get_reject_null()``
     - ``ndarray[bool] (d,)``
     - ``True`` where the null hypothesis is rejected at significance level
       ``alpha``.
   * - ``get_pvalue()``
     - ``ndarray (d,)``
     - p-value of the test set by ``alternative`` (see
       :doc:`statistical_inference`).
   * - ``get_pvalue_adj()``
     - ``ndarray (d,)``
     - Multiple-testing-adjusted p-value.  Returns None unless
       ``multitest_method`` was specified (e.g. ``'fdr_bh'``).

``ci.names`` lists the feature labels (indices for unnamed arrays), latent
coordinates or group names. ``ci.significant()`` lists the significant units.
Use ``ci.summary_frame()`` for a pandas table and ``ci.summary()`` for a
formatted report. See :doc:`named_inputs` for an example.

The settings with a single value are in the dictionary ``ci.settings``:

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Key
     - Type
     - Description
   * - ``"explainer"``
     - ``str``
     - Class name of the explainer.
   * - ``"method"``
     - ``str``
     - Importance method: ``'cpi'`` or ``'scpi'``.
   * - ``"target"``
     - ``str``
     - ``'X'`` or ``'Z'``.
   * - ``"alpha"``
     - ``float``
     - Significance level.
   * - ``"alternative"``
     - ``str``
     - ``'two-sided'``, ``'greater'``, or ``'less'``.
   * - ``"multitest_method"``
     - ``str``
     - Multiple-testing correction, or None.
   * - ``"margin"``
     - ``float``
     - The margin ``m`` of ``H0: phi <= m`` (see :doc:`statistical_inference`).
   * - ``"margin_method"``
     - ``str``
     - The rule that set the margin: ``'relative'``, ``'fixed'``, ``'gap'``,
       or ``'mixture'``.
   * - ``"margin_quantile"``
     - ``float``
     - Quantile of the ``'mixture'`` margin rule.
   * - ``"margin_fraction"``
     - ``float`` or ``None``
     - Fraction of the total importance of the ``'relative'`` margin.
   * - ``"var_floor_method"``
     - ``str``
     - Variance floor of the standard errors: ``'none'``, ``'mixture'`` or
       ``'fixed'``.
   * - ``"var_floor_c"``
     - ``float``
     - Constant of the ``'fixed'`` variance floor.
   * - ``"var_floor_quantile"``
     - ``float``
     - Quantile of the ``'mixture'`` variance floor.
   * - ``"threshold_null"``
     - ``bool``
     - Whether features with a negative mean count as 0 in group sums; None
       without ``groups``.

.. code-block:: python

   ci = results.conf_int(alpha=0.05, alternative="greater")
   lower, upper = ci.get_ci()

   import numpy as np
   significant = np.where(ci.get_reject_null())[0]
   print("Significant features:", significant)
   print("z-scores:", ci.get_zscore()[significant].round(2))
   print("p-values:", ci.get_pvalue()[significant].round(4))

Reading Diagnostics
--------------------

After initialisation, disentangled explainers (``OTExplainer``,
``EOTExplainer``, ``FlowExplainer``) populate ``explainer.diagnostics``.  Call
:meth:`~fdfi.explainers.Explainer.diagnose` to recompute on a custom subset.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Getter
     - Meaning
   * - ``latent_independence_median``
     - Median off-diagonal dCor.  Lower is better (features more independent).
   * - ``latent_independence_label``
     - ``'GOOD'`` < 0.10, ``'MODERATE'`` < 0.25, otherwise ``'POOR'``.
   * - ``distribution_fidelity_mmd``
     - MMD between background and reconstructed distributions.
   * - ``distribution_fidelity_label``
     - ``'GOOD'`` < 0.05, ``'MODERATE'`` < 0.15, otherwise ``'POOR'``.

A ``'POOR'`` disentanglement label means the latent space is not well
decorrelated; X-space and Z-space attributions may both be unreliable.  Try
:class:`~fdfi.explainers.EOTExplainer` or
:class:`~fdfi.explainers.FlowExplainer` for potentially better disentanglement.

.. seealso::

   :doc:`statistical_inference` — detailed guidance on confidence intervals,
   one-sided tests, variance floors, and FDR correction.

   :doc:`choosing_explainer` — when to use each explainer class.
