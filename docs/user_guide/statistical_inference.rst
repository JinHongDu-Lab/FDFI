Statistical Inference with FDFI
================================

FDFI provides CLT-based confidence intervals and hypothesis tests for feature
importances.  This page explains how inference works, the options available,
and how to use them correctly.

.. contents:: On this page
   :local:
   :depth: 2

----

How FDFI Inference Works
--------------------------

The unit-effect independent features (UEIFs) are defined per test sample.
Under regularity conditions, their sample mean ``phi`` is asymptotically
normal:

.. math::

   \frac{\hat{\phi}_j - \phi_j^*}{\hat{\sigma}_j / \sqrt{n}}
   \;\xrightarrow{d}\; \mathcal{N}(0,1)

where ``n`` is the number of test samples and ``hat{sigma}_j`` is the
estimated standard deviation of the per-sample UEIFs for feature *j*.  This
gives the standard error ``se_j = hat{sigma}_j / sqrt(n)`` used in confidence
intervals.

.. note::

   The central-limit-theorem approximation works best when ``n >= 30``.  With
   very small test sets the coverage of the reported CIs will be approximate.

For ``OTExplainer`` and ``EOTExplainer`` the standard errors treat the mean
and covariance estimated from the background as fixed, so the intervals cover
the importance under that fitted geometry.  The estimation error of the
covariance is not included and can make the intervals for ``phi_X`` too
narrow for the importance under the population covariance.

----

Variance Floor
--------------

When many features have near-zero importance, their raw SEs can be
spuriously small, causing inflated z-scores.  FDFI addresses this by fitting
a :class:`~fdfi.utils.TwoComponentMixture` to the distribution of raw standard
errors and using the upper quantile of the *smaller* (noise) component as a
**variance floor**.  All SEs below the floor are clamped to the floor before
computing z-statistics.

This prevents noise-level importances from appearing statistically significant
and is especially useful when the number of features is large.

**Controlling the floor**:

.. code-block:: python

   ci = results.conf_int(
       alpha=0.05,
       variance_floor_q=0.90,     # quantile of the noise component (default 0.90)
       variance_floor_method="mixture",
   )

----

The Margin Parameter
--------------------

``conf_int()`` tests the null hypothesis ``H0: phi_j <= m`` for a margin
``m >= 0``. Feature importance is a quadratic functional, so at
``phi_j = 0`` its influence function degenerates and Wald intervals are not
valid near zero. Testing a small practical null ``phi_j <= m``, like the
variance floor, makes the inference conservative there.

The intervals are for ``phi_j`` itself: a unit is significant when its
interval lies above ``m`` (below ``m`` for ``alternative='less'``), not
above 0. The table from ``ci.summary()`` states ``H0``, the value of ``m`` and
the rule that set it, and gives the z-statistic ``(phi_j - m) / se``. The data
frame from ``ci.summary_frame()`` holds the same results; there, read ``m``
from ``ci.settings["margin"]``.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``margin_method``
     - Behaviour
   * - ``'auto'`` (default)
     - ``m = 0`` with fewer than 10 units, ``'gap'`` with fewer than 30, and
       ``'mixture'`` otherwise.
   * - ``'fixed'``
     - Use the provided ``margin`` value.
   * - ``'gap'``
     - Sort the estimates and set ``m`` to the top of the lower cluster, below
       the largest gap on the log scale. ``m`` is then the estimate of one
       unit, whose z-statistic is 0; the summary table marks it with
       ``(m)``.
   * - ``'mixture'``
     - Fit a :class:`~fdfi.utils.TwoComponentMixture` to the estimates and use
       the upper quantile (``margin_quantile``) of the smaller component.

A margin chosen from the estimates is exploratory: the intervals and p-values
do not account for its selection, and with a handful of units it is one of a
few numbers, which is why ``'auto'`` uses ``m = 0`` below 10 units. With
``m = 0`` the test is not conservative near zero: a feature with no effect can
have a small positive estimate, for example a label-free score, which is never
negative, or one from an imperfect transformation, and then be reported as
significant. For a confirmatory analysis, fix the margin in advance and use
the fixed variance floor:

.. code-block:: python

   ci = results.conf_int(
       alternative="greater",
       margin_method="fixed", margin=0.0,
       var_floor_method="fixed",
   )

----

One-sided vs. Two-sided Tests
-------------------------------

The ``alternative`` parameter sets the interval type and the direction of the
test.  Importance at or below the margin is practically null, so both
``'two-sided'`` and ``'greater'`` test ``H0: phi <= margin`` and reject only
when the interval lies above the margin; a score significantly *below* the
margin is not significant.

.. list-table::
   :header-rows: 1
   :widths: 15 30 55

   * - Value
     - Rejects when
     - When to use
   * - ``'two-sided'``
     - ``ci_lower > margin``
     - Default.  Reports two-sided intervals; the p-value
       ``min(1, 2 * P(Z > zscore))`` is 1 for scores below the margin.
   * - ``'greater'``
     - ``ci_lower > margin``
     - One-sided test at level ``alpha``.  The CI has an open upper bound
       (+∞); the plot renders it with a ► caret.
   * - ``'less'``
     - ``ci_upper < margin``
     - Tests whether importance is *below* the margin.  The CI has an open
       lower bound (−∞); the plot renders it with a ◄ caret.

.. code-block:: python

   # One-sided test (greater)
   ci = results.conf_int(alpha=0.05, alternative="greater")

   from fdfi.plots import confidence_interval_plot
   confidence_interval_plot(ci, feature_names=feature_names)

For a side-by-side comparison see the
:doc:`../tutorials/confidence_intervals` tutorial.

----

Multiple-Testing Correction
-----------------------------

When testing many features simultaneously, the family-wise type-I error rate
is inflated.  Pass ``multitest_method`` to apply one of the
:func:`statsmodels.stats.multitest.multipletests` methods:

.. code-block:: python

   ci = results.conf_int(
       alpha=0.05,
       alternative="greater",
       multitest_method="fdr_bh",   # Benjamini-Hochberg FDR control
   )

   # Inspect adjusted p-values and rejection flags
   import pandas as pd
   pd.DataFrame({
       "feature":    feature_names,
       "score":      ci.get_score().round(4),
       "pvalue_adj": ci.get_pvalue_adj().round(4),
       "reject":     ci.get_reject_null(),
   })

Commonly used methods:

* ``'fdr_bh'`` — Benjamini-Hochberg (FDR control; recommended for feature selection).
* ``'bonferroni'`` — Bonferroni correction (family-wise error rate; conservative).
* ``'holm'`` — Holm-Bonferroni (family-wise, less conservative).

----

Cross-fitting
-------------

When the test set is small or the model is highly non-linear, the empirical
cross-covariance used for the Gaussian OT map can over-fit to the background
sample, inducing finite-sample bias in the attributions.  Cross-fitting
addresses this by alternating which half of the data is used to fit the OT
map vs. evaluate the UEIFs:

Cross-fitting is provided by the :class:`~fdfi.explainers.Crossfitting` wrapper,
which accepts any explainer class:

.. code-block:: python

   from fdfi.explainers import Crossfitting, OTExplainer

   cf = Crossfitting(
       model.predict,
       data=X_background,
       explainer_class=OTExplainer,   # or EOTExplainer / FlowExplainer
       cv=5,                          # 5-fold KFold, or any sklearn splitter
       nsamples=100,
       random_state=42,
   )
   results = cf()                     # cross-fit on X_background
   ci = results.conf_int(alpha=0.05)

Cross-fitting is especially helpful when ``len(X_background)`` is small
(< 200) and the number of features is large.  See
:doc:`choosing_explainer` for the full list of ``Crossfitting`` options.

----

Complete Example
----------------

.. code-block:: python

   import numpy as np
   from sklearn.ensemble import GradientBoostingRegressor
   from fdfi.explainers import OTExplainer
   from fdfi.plots import summary_bar, confidence_interval_plot

   rng = np.random.default_rng(42)
   n, d = 300, 8
   X = rng.standard_normal((n, d))
   y = X[:, 0] * 2 + X[:, 1] - X[:, 3] * 0.5 + rng.standard_normal(n) * 0.5

   model = GradientBoostingRegressor(n_estimators=100, random_state=42)
   model.fit(X[:200], y[:200])

   feature_names = [f"F{i}" for i in range(d)]
   explainer = OTExplainer(model.predict, data=X[:200], nsamples=80)
   results = explainer(X[200:])

   # Bar chart with error bars
   summary_bar(results.get_phi_X(), results.get_se_X(), feature_names=feature_names)

   # One-sided confidence intervals (greater) with FDR correction
   ci = results.conf_int(
       alpha=0.05,
       alternative="greater",
       multitest_method="fdr_bh",
   )
   confidence_interval_plot(ci, feature_names=feature_names)

.. seealso::

   :doc:`interpreting_results` — reference table for all result getters.

   :doc:`../tutorials/confidence_intervals` — worked tutorial with visual
   comparisons of one-sided and two-sided CIs.
