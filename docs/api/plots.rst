Plotting Functions
==================

Overview
--------

The ``fdfi.plots`` module provides static Matplotlib visualizations for FDFI
diagnostics and results. All functions return Matplotlib objects and accept
``show=False`` for tests, scripts, and documentation builds.

Pass a result object to retain its labels. A named feature matrix must match
the result's column order. Explicit ``feature_names`` override display labels.
For ``summary_plot``, ``dependence_plot`` and ``waterfall_plot``, a feature
frame must match the result's ``evaluation_index`` in order when available.
``waterfall_plot`` selects a row of a result or matrix with ``row``: an
integer position, or a label of the evaluation index (integers are always
positions, as with ``iloc``). A named row Series passed to it must identify
the selected row. ``summary_bar`` also takes the result of ``conf_int()``,
whose scores, standard errors and feature or group names it plots.
Use the original evaluation frame or the tested rows in input order for
cross-fitted results. An array on either side uses row positions.

Plots use the CPI averaging. For SCPI pass ``averaging="scpi"`` to the
array getters and to ``results.conf_int()``. Latent diagnostics use
coordinate labels.

.. code-block:: python

   results = explainer(X_test)
   ci = results.conf_int(alpha=0.05, target="X")
   summary_bar(results, show=False)
   summary_plot(results, features=X_test, show=False)
   confidence_interval_plot(ci, show=False)
   diagnostics_plot(explainer.diagnostics, show=False)
   waterfall_plot(results, features=X_test, row=0, show=False)
   dependence_plot(0, results, X_test, show=False)
   force_plot(0.0, results, show=False)  # mean across rows
   force_plot(0.0, results, features=X_test, row=0, show=False)  # one row

For the explicit array examples below, define display labels with
``feature_names = [f"X{i}" for i in range(X_test.shape[1])]``.

Global Importance
-----------------

.. autofunction:: fdfi.plots.summary_bar

``summary_bar`` is the public global bar-chart API for aggregate arrays such as
``results.get_phi_X()`` and ``results.get_phi_Z()``. It sorts features by absolute
importance, sanitizes missing or infinite standard errors, supports optional
feature-color mappings, and returns the sorted table used for plotting.

Summary Plot
------------

.. autofunction:: fdfi.plots.summary_plot

``summary_plot`` draws a SHAP-like dot summary for 2D per-sample attribution
arrays such as ``results.get_ueifs_X()`` or ``results.get_ueifs_Z()``. For 1D aggregate
arrays, it delegates to ``summary_bar``.

Single-Explanation Views
------------------------

.. autofunction:: fdfi.plots.waterfall_plot

.. autofunction:: fdfi.plots.force_plot

Use these for one row of per-sample UEIFs:

.. code-block:: python

   waterfall_plot(results.get_ueifs_X()[0], feature_names=feature_names, show=False)
   force_plot(0.0, results.get_ueifs_X()[0], feature_names=feature_names, show=False)

Dependence Plot
---------------

.. autofunction:: fdfi.plots.dependence_plot

``dependence_plot`` accepts integer or string feature identifiers and can color
points by an interaction feature:

.. code-block:: python

   dependence_plot(
       "X0",
       results.get_ueifs_X(),
       X_test,
       feature_names=feature_names,
       interaction_index="X1",
       show=False,
   )

Feature Correlation
-------------------

.. autofunction:: fdfi.plots.correlation_heatmap

The heatmap uses Pearson correlation and hierarchical clustering based on
``1 - abs(correlation)`` to reveal correlated feature blocks in the background
data.

Inference and Diagnostics
-------------------------

.. autofunction:: fdfi.plots.confidence_interval_plot

``confidence_interval_plot`` accepts result objects returned by ``conf_int()``,
including feature-level and grouped outputs.

**One-sided confidence intervals** (added in 0.0.8)

When ``conf_int()`` is called with ``alternative='greater'`` or
``alternative='less'``, the plot automatically renders the open bound as a
short stub with a native Matplotlib limit-indicator caret (► or ◄), following
the forest-plot truncation convention.  Axis limits exclude the infinite bound;
a corner annotation and one-sided hint are added to the default x-label and
title.  New styling kwargs: ``stub_fraction`` (default ``0.06``),
``show_alternative_note`` (default ``True``), ``note_fontsize`` (default ``8``),
``marker`` (default ``'o'``).

.. code-block:: python

   from fdfi.plots import confidence_interval_plot

   ci_two = results.conf_int(alpha=0.05, alternative="two-sided")
   ci_gt  = results.conf_int(alpha=0.05, alternative="greater")

   confidence_interval_plot(ci_two, feature_names=feature_names, show=False)
   confidence_interval_plot(ci_gt,  feature_names=feature_names, show=False)

.. autofunction:: fdfi.plots.diagnostics_plot

``diagnostics_plot`` accepts the shared diagnostics dictionaries exposed by
``OTExplainer``, ``EOTExplainer``, and ``FlowExplainer``.
