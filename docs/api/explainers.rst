Explainers
==========

Overview
--------

The ``fdfi.explainers`` module provides classes for computing flow-disentangled
feature importance.  Three explainer variants are implemented —
``OTExplainer`` (Gaussian OT), ``EOTExplainer`` (entropic OT), and
``FlowExplainer`` (normalizing flows).  All three are model-agnostic: they wrap any callable
``f(X) -> y``, so they apply equally to tree ensembles, linear models, and
arbitrary black boxes.

Input contract
--------------

``data`` and evaluation ``X`` accept numeric arrays and pandas DataFrames.
Their widths must agree. Named columns must match in order. For a Series
response, match the frame's index. Each result captures its own feature
names. The ``model_input`` keyword takes ``"auto"`` (default), ``"array"`` or
``"dataframe"``. See :doc:`../user_guide/named_inputs` for prediction input
selection, validation and the three-sample example. Latent coordinates are
labelled ``Z0``, ``Z1``, ... or by the ``latent_names`` keyword, never by
feature names, since they are not paired one to one with features.

Shared Methods
--------------

The following methods are available on all working explainer classes
(``OTExplainer``, ``EOTExplainer``, ``FlowExplainer``):

``__call__(X_test)``
    Compute per-sample UEIFs and aggregate them to ``phi_X`` / ``phi_Z`` plus
    standard errors. Returns an ``ExplanationResults`` with
    ``get_*()`` accessors, ``summary_frame()``, the per-sample UEIFs
    (``get_ueifs_X()``, ``get_ueifs_Z()``), and the inference method
    ``conf_int()`` described below.

``diagnose(X_orig=None, Z_full=None, report_title='')``
    (Re-)compute latent independence (dCor) and distribution fidelity (MMD)
    diagnostics.

Result objects
--------------

Inference is a method of the results of each call, so results from
different calls are analysed separately, and one result can be analysed
with different settings:

.. code-block:: python

   r1 = explainer(X1, y=y1)
   r2 = explainer(X2, y=y2)               # r1 is unchanged

   r1.conf_int().get_score()
   r1.conf_int(alpha=0.1, alternative="greater")
   r1.conf_int(groups={"x0x1": [0, 1], "x2": [2]})
   print(r2.conf_int(multitest_method="fdr_bh").summary())

``results.conf_int(alpha=0.05, alternative='two-sided', margin_method='relative', margin_fraction=0.01, multitest_method=None, ...)``
    Compute confidence intervals and p-values from the estimates and
    per-sample UEIFs held by ``results``. Returns a ``ConfIntResults`` with
    ``get_*()`` accessors, ``summary_frame()`` and ``significant()`` methods, and
    the settings used in the dictionary ``settings``. See
    :doc:`../user_guide/statistical_inference` for detailed usage.

``ci.summary()``
    Return the results ``ci`` of ``conf_int()`` as a formatted table, without
    computing them again. ``print()`` shows the importances, standard errors,
    intervals and tests, and ``as_text()``, ``as_latex()`` and ``as_html()``
    export the table. ``ci.summary().settings`` is the dictionary of settings,
    and ``ci.summary().table`` the results as a pandas data frame.

Result containers are plain classes. Read values through methods such as
``results.get_phi_X()``, ``results.get_se_Z()``, ``ci.get_score()`` and
``ci.get_pvalue()``. ``ci.get_ci()`` returns the ``(lower, upper)`` arrays,
``ci.get_ci_lower()`` and ``ci.get_ci_upper()`` one of them.
Every explainer scores the counterfactual predictions with both averagings
over the replacement draws, from the same draws: ``'cpi'`` applies the loss
to each draw and averages (normalized CPI), and ``'scpi'`` averages the
counterfactual predictions and then applies the loss (Sobol-CPI). The
getters, ``summary_frame()`` and ``conf_int()`` take ``averaging='cpi'``
(the default) or ``'scpi'``:

.. code-block:: python

   results = explainer(X_test, y=y_test)
   results.get_phi_X(), results.get_phi_X(averaging="scpi")
   results.conf_int(alternative="greater")                     # CPI
   results.conf_int(alternative="greater", averaging="scpi")   # SCPI

``ci.names`` lists original labels (or indices), latent coordinates or group names. ``ci.settings`` holds
the settings with a single value: ``explainer``, ``averaging``, ``target``,
``alpha``, ``alternative``, ``multitest_method``, ``margin``,
``margin_method`` (the rule that set the margin), ``margin_quantile``,
``margin_fraction``, ``var_floor_method``, ``var_floor_c``,
``var_floor_quantile`` and
``threshold_null`` (``None`` without ``groups``). ``ci.get_pvalue_adj()``
returns ``None`` without multiple testing. Other getters raise ``KeyError``
for unavailable fields.
Calling ``summary_frame()`` requires pandas. Export CSV with ``ci.summary().table.to_csv()``.

.. autoclass:: fdfi.results.ExplanationResults
   :members:
   :show-inheritance:

.. autoclass:: fdfi.results.ConfIntResults
   :members:
   :show-inheritance:

.. autoclass:: fdfi.results.FeatureImportanceSummary
   :members:

Loss Functions
--------------

The importance score is defined through a per-sample loss ``L(y_true, y_pred)``.
All working explainers accept a ``loss`` argument (default: squared error). They
compute both resampling functionals defined below, CPI and SCPI; choose one with
the ``averaging`` argument of ``results.conf_int()`` and of the getters.

- **Regression losses:** ``'squared_error'`` (``'l2'``/``'mse'``),
  ``'absolute_error'`` (``'l1'``/``'mae'``), ``'huber'``, ``'pinball'``.
- **Classification losses:** ``'log_loss'`` (``'bce'``/``'cross_entropy'``),
  ``'brier'``, ``'zero_one'`` — the model must output a probability ``P(y=1)``.
- **Custom:** any callable ``loss(y_true, y_pred)`` returning the per-sample loss.

Passing true labels ``y`` at call time (``explainer(X_test, y=y_test)``) uses the
loss-difference (DFI) form. If ``y`` is omitted, a label-free form referencing the
model's own prediction is used (prediction shift for regression losses; a Bregman
divergence such as KL for proper scoring rules). Non-proper losses like
``'zero_one'`` requires ``y``. Both Brier and log loss accept
soft probability references for label-free divergence. The direct
``zero_one`` function requires binary labels and thresholds finite scores.

.. code-block:: python

   from fdfi.explainers import OTExplainer

   # Binary classification with log loss (model must output probabilities)
   def prob_model(X):
       return clf.predict_proba(X)[:, 1]

   explainer = OTExplainer(prob_model, X_background, loss="log_loss")
   results = explainer(X_test, y=y_test)

.. automodule:: fdfi.losses
   :members: resolve_loss, available_losses, squared_error, absolute_error, huber, pinball, log_loss, brier, zero_one

Base Explainer
--------------

.. autoclass:: fdfi.explainers.Explainer
   :members:
   :special-members: __init__, __call__
   :show-inheritance:

Gaussian Optimal Transport (OTExplainer)
----------------------------------------

The ``OTExplainer`` implements Gaussian optimal-transport DFI (Disentangled 
Feature Importance) without cross-fitting. This is the recommended starting 
point for most use cases.

.. autoclass:: fdfi.explainers.OTExplainer
   :members:
   :special-members: __init__, __call__
   :show-inheritance:

**Example:**

.. code-block:: python

   import numpy as np
   from fdfi.explainers import OTExplainer

   # Create model and data
   def model(X):
       return X[:, 0] + 2 * X[:, 1]

   X_background = np.random.randn(100, 10)
   X_test = np.random.randn(10, 10)

   # Create explainer and compute importance
   explainer = OTExplainer(model, data=X_background, nsamples=50)
   results = explainer(X_test)

   print("Feature importance (X-space):", results.get_phi_X())
   print("Standard errors:", results.get_se_X())

   # Compute confidence intervals with FDR control (Benjamini-Hochberg)
   ci = results.conf_int(multitest_method='fdr_bh', alpha=0.05)
   print("Significant features after FDR control:", ci.significant())
   print("Adjusted p-values:", ci.get_pvalue_adj())

Entropic Optimal Transport (EOTExplainer)
-----------------------------------------

The ``EOTExplainer`` couples the whitened features with ``N(0, I)`` by the
closed-form Gaussian entropic OT coupling.  It supports a fixed or adaptive
epsilon and the CPI or SCPI scores.

.. autoclass:: fdfi.explainers.EOTExplainer
   :members:
   :special-members: __init__, __call__
   :show-inheritance:

**Example with advanced options:**

.. code-block:: python

   from fdfi.explainers import EOTExplainer

   explainer = EOTExplainer(
       model.predict,
       X_background,
       auto_epsilon=True,           # Adaptive regularization
       n_eta=10,                    # Coupling draws for the latent regression
   )
   results = explainer(X_test)

Shared Disentanglement Diagnostics
----------------------------------

``OTExplainer``, ``EOTExplainer``, and ``FlowExplainer`` expose a shared
diagnostics interface via:

- ``explainer.diagnostics`` (computed at setup by default)
- ``explainer.diagnose(...)`` (recompute manually)

The diagnostics dictionary contains:

- ``latent_independence_dcor`` (pairwise dCor matrix)
- ``latent_independence_median`` and ``latent_independence_label``
- ``distribution_fidelity_mmd`` and ``distribution_fidelity_label``

.. code-block:: python

   diag = explainer.diagnostics
   # or: diag = explainer.diagnose()
   print(diag["latent_independence_median"], diag["latent_independence_label"])
   print(diag["distribution_fidelity_mmd"], diag["distribution_fidelity_label"])

Flow-Based DFI (FlowExplainer)
------------------------------

The ``FlowExplainer`` implements Flow-Disentangled Feature Importance using 
normalizing flows. It supports both CPI (Conditional Permutation Importance) 
and SCPI (Sobol-CPI), using the definitions in the FDFI paper:

- **CPI**: Average per-resample loss differences and multiply by one half:
  :math:`\tfrac12\mathbb{E}_b[L(Y,f(\tilde X_b))-L(Y,f(X))]`,
  plus the orthogonalizing term
  :math:`\big(Y-f(X)\big)\big(f(X)-\mathbb{E}_b[f(\tilde X_b)]\big)` with
  outcomes and the squared-error or Brier loss.
- **SCPI**: Average the counterfactual predictions before applying the loss:
  :math:`L(Y,\mathbb{E}_b[f(\tilde X_b)])-L(Y,f(X))`.

Both use the configurable ``loss`` (default squared error). For the same finite
Monte Carlo draws and squared-error loss,
:math:`2\widehat\phi^{CPI}=\widehat\phi^{SCPI}+\mathrm{Var}_b[f(\tilde X_b)]+2\big(Y-f(X)\big)\big(f(X)-\mathbb{E}_b[f(\tilde X_b)]\big)`,
without the last term in the label-free form.
With an exact disentangling map and a Bayes predictor, CPI and infinite-resample
SCPI estimate the same population importance. Conventional CPI in the broader
CPI literature omits the one-half normalization and is therefore twice the
package's CPI.

.. autoclass:: fdfi.explainers.FlowExplainer
   :members:
   :special-members: __init__, __call__
   :show-inheritance:

**Example:**

.. code-block:: python

   from fdfi.explainers import FlowExplainer

   explainer = FlowExplainer(
       model.predict,
       X_background,
       fit_flow=True,           # Fit normalizing flow during init
       num_steps=200,           # Flow training iterations
       nsamples=50,             # Monte Carlo samples
       random_state=42,
   )
   results = explainer(X_test)

   print("Z-space importance (CPI):", results.get_phi_Z())
   print("Z-space importance (SCPI):", results.get_phi_Z(averaging="scpi"))
   ci = results.conf_int(alpha=0.05, target="Z")

**Using external flow models:**

.. code-block:: python

   from fdfi.explainers import FlowExplainer
   from fdfi.models import FlowMatchingModel

   # Train flow externally
   flow = FlowMatchingModel(X_background, dim=X_background.shape[1])
   flow.fit(num_steps=500, verbose='final')

   # Use in explainer
   explainer = FlowExplainer(model.predict, X_background, fit_flow=False)
   explainer.set_flow(flow)
   results = explainer(X_test)

DFIExplainer Alias
------------------

``DFIExplainer`` is an alias for ``OTExplainer`` for backward compatibility:

.. data:: fdfi.explainers.DFIExplainer

   Alias for :class:`OTExplainer`.

Cross-Fitted Inference (CrossFitExplainer)
------------------------------------------

``CrossFitExplainer`` fits the model, the transformation and the
resampling pool on the training rows of each fold and explains the held-out
rows; see :ref:`cross-fitting`.

.. autoclass:: fdfi.explainers.CrossFitExplainer
   :members:
   :special-members: __call__

Group Importance
----------------

The results of all explainer classes support group-level feature importance
via the ``groups`` argument of ``results.conf_int()``, which aggregates the
per-sample UEIFs held by the results to group-level importance, standard
errors, and p-values.

Groups can be specified as:

- A ``dict`` mapping group names to lists of feature indices or feature
  names.
- A vector of group labels, one per feature: a ``numpy`` array or a list
  in feature order, or a ``pandas.Series`` indexed by the feature names.
- A binary ``pandas.DataFrame`` (features × groups) — features may belong
  to multiple groups.

**Example — dict input:**

.. code-block:: python

   from fdfi.explainers import OTExplainer

   explainer = OTExplainer(model.predict, X_background, nsamples=50)
   results = explainer(X_test)

   groups = {"signal": [0, 1, 2], "noise": [3, 4, 5, 6, 7, 8, 9]}
   res = results.conf_int(groups=groups)

   for name, imp, se, p in zip(
       res.names, res.get_score(), res.get_se(), res.get_pvalue()
   ):
       print(f"{name}: importance={imp:.4f}  se={se:.4f}  p={p:.4f}")

**Example — pandas DataFrame (overlapping groups):**

.. code-block:: python

   import pandas as pd

   # Features can belong to multiple groups
   df_groups = pd.DataFrame({
       "group_A": [1, 1, 0, 0, 0],
       "group_B": [0, 1, 1, 0, 0],   # feature 1 in both A and B
       "group_C": [0, 0, 0, 1, 1],
   })
   res = results.conf_int(groups=df_groups)

