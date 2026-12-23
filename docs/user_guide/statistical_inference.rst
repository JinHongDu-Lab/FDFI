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

Near ``phi_j = 0`` the raw SEs of a quadratic functional can be spuriously
small, causing inflated z-scores in a test against a margin at or near zero.
A **variance floor** adds a constant to the squared SEs,
``se = sqrt(se_raw**2 + floor**2)``. With ``var_floor_method='mixture'`` the
floor is the upper quantile (``var_floor_quantile``) of the *smaller* (noise)
component of a :class:`~fdfi.utils.TwoComponentMixture` fitted to the raw SEs;
with ``'fixed'`` it is ``var_floor_c / sqrt(n)``; ``'none'`` adds nothing.

The default, ``'auto'``, uses no floor with the default relative margin, whose
null boundary is away from zero (see below), and the mixture floor with the
other margins. If the total importance is not significantly positive at level
``alpha`` (a one-sided z test of the sum of the estimates of all features),
the relative margin is itself near zero, so ``'auto'`` uses the mixture floor
there too, and the summary says so.

.. code-block:: python

   ci = results.conf_int(
       margin_method="fixed", margin=0.0,
       var_floor_method="mixture",
       var_floor_quantile=0.90,   # quantile of the noise component (default 0.95)
   )

----

The Margin Parameter
--------------------

``conf_int()`` tests the null hypothesis ``H0: phi_j <= m`` for a margin
``m >= 0``. Feature importance is a quadratic functional, so at
``phi_j = 0`` its influence function degenerates and Wald intervals are not
valid near zero; a test of ``phi_j <= 0`` can then report a feature with no
effect but a small positive estimate (for example from an imperfect
transformation) as significant.

By default the margin is **relative**: ``H0: phi_j <= c * total``, where the
total is the sum of the estimates of all features (negative estimates set to
zero) and ``c = margin_fraction`` is 0.01, so a unit is significant when it
carries more than 1% of the total importance. The test is the Wald test of
``phi_j - c * total``, whose per-observation contribution is
``psi_j - c * psi_total``: its standard error includes the sampling error of
``m``, and at the null boundary ``phi_j = m > 0`` the influence function does
not degenerate, so the test is regular and needs no variance floor (unless
the total importance is not significantly positive, see above). For a
group, ``psi_j`` is the sum of the contributions of its features; the total
stays the sum over all features.

The intervals are for ``phi_j`` itself (with the relative margin, their
half-width uses the standard error of ``phi_j - m``): a unit is significant
when its interval lies above ``m`` (below ``m`` for ``alternative='less'``),
not above 0. The table from ``ci.summary()`` states ``H0``, the value of ``m``
and the rule that set it, and gives the z-statistic ``(phi_j - m) / se``. With
the relative margin, the interval of a feature that dominates the total is
narrower than one from the standard error of ``phi_j``, by about the fraction
``c``. This is negligible at the default 0.01; with a large ``margin_fraction``,
use the intervals only to compare ``phi_j`` with ``m``. The
data frame from ``ci.summary_frame()`` holds the same results; there, read
``m`` from ``ci.settings["margin"]``.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``margin_method``
     - Behaviour
   * - ``'relative'`` (default)
     - ``m = margin_fraction * total``, with ``margin_fraction=0.01``. Needs
       the per-observation contributions, which every explainer's results
       hold.
   * - ``'fixed'``
     - Use the provided ``margin`` value, prespecified on the scale of the
       importance.
   * - ``'auto'``
     - ``'gap'`` with fewer than 30 units and ``'mixture'`` otherwise.
   * - ``'gap'``
     - Sort the estimates and set ``m`` to the top of the lower cluster, below
       the largest gap on the log scale. ``m`` is then the estimate of one
       unit, whose z-statistic is 0; the summary table marks it with
       ``(m)``.
   * - ``'mixture'``
     - Fit a :class:`~fdfi.utils.TwoComponentMixture` to the estimates and use
       the upper quantile (``margin_quantile``) of the smaller component.

The relative margin is set by the prespecified fraction ``c``, not chosen
from the estimates. The ``'gap'``, ``'mixture'`` and ``'auto'`` margins are
exploratory: the intervals and p-values do not account for the selection of
``m``, and under the gap rule one unit's estimate is ``m``. A margin fixed on
the scale of the importance is prespecified too; with ``m = 0`` use a
variance floor:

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

.. _cross-fitting:

Cross-fitting
-------------

Valid inference needs the transformation, the model and the resampling pool
to be fitted on data independent of the rows they score.
:class:`~fdfi.explainers.CrossFitExplainer` does this for every row: in each
of ``K`` folds it fits a clone of the estimator and builds the explainer on
the training rows, explains the held-out rows, and returns one
``ExplanationResults`` whose ``conf_int()`` uses ``sqrt(n (K - 1) / K)`` in
place of ``sqrt(n)`` in the standard errors:

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor
   from fdfi.explainers import CrossFitExplainer, OTExplainer

   cfe = CrossFitExplainer(
       RandomForestRegressor(random_state=0),
       explainer_class=OTExplainer,   # or EOTExplainer / FlowExplainer
       cv=5,                          # shuffled KFold, or a splitter
       random_state=0,
       nsamples=50,                   # passed to each fold explainer
   )
   results = cfe(X, y)
   print(results.conf_int().summary())                 # also with groups=...
   results.conf_int(averaging="scpi")

Each fold explainer draws from its own stream, spawned from ``random_state``;
a list of seeds, one per fold of a splitter, sets them directly.
The test sets must partition the rows (``KFold``, ``StratifiedKFold`` or
``GroupKFold`` with ``cv_groups``). A binary classifier is explained through
``predict_proba(X)[:, 1]``, the probability of its second class. With
``FlowExplainer`` a flow is trained in each fold unless ``flow_model`` is
passed, for example a flow trained on an auxiliary sample; flows trained on
each fold define unrelated latent coordinates, so their pooled results hold
original-space fields only. The benchmark of the replication materials uses
``CrossFitExplainer`` for DFI-OT, DFI-EOT and FDFI. This replaces the ``Crossfitting`` wrapper of earlier
versions, which fitted the transformation on all rows. Contributions of
other importance methods are tested the same way after
``ExplanationResults.from_contributions(ueifs, n_folds=K)``.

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
