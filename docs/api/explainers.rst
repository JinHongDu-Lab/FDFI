Explainers
==========

Overview
--------

The ``fdfi.explainers`` module provides classes for computing flow-disentangled
feature importance.  Three explainer variants are implemented —
``OTExplainer`` (Gaussian OT), ``EOTExplainer`` (entropic OT), and
``FlowExplainer`` (normalizing flows) — plus the ``Crossfitting`` wrapper for
cross-fitted inference.  All three are model-agnostic: they wrap any callable
``f(X) -> y``, so they apply equally to tree ensembles, linear models, and
arbitrary black boxes.

Input contract
--------------

``data`` and evaluation ``X`` accept numeric arrays and pandas DataFrames.
Their widths must agree. Named columns must match in order. For a Series
response, match the frame's index. Each result captures its own feature
names. The ``model_input`` keyword takes ``"auto"`` (default), ``"array"`` or
``"dataframe"``. See :doc:`../user_guide/named_inputs` for prediction input
selection, validation and the three-sample example.

Shared Methods
--------------

The following methods are available on all working explainer classes
(``OTExplainer``, ``EOTExplainer``, ``FlowExplainer``, ``Crossfitting``):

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
``results.method`` records the importance method (``'cpi'`` or ``'scpi'``).
For FlowExplainer with ``method='both'`` the results hold both: fields
without a suffix are CPI, and the SCPI fields have the suffix ``_scpi``
(``get_phi_X()`` and ``get_phi_X_scpi()``, ``get_ueifs_X()`` and
``get_ueifs_X_scpi()``, and so on). ``conf_int()`` then tests CPI, and
``conf_int_scpi()``, with the same arguments, SCPI:

.. code-block:: python

   rb = FlowExplainer(model, X_train, method="both")(X_test)
   rb.conf_int(alternative="greater")                   # CPI
   rb.conf_int_scpi(alternative="greater")              # SCPI

``ci.names`` lists original labels (or indices), latent coordinates or group names. ``ci.settings`` holds
the settings with a single value: ``explainer``, ``method``, ``target``,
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
All working explainers accept a ``loss`` argument (default: squared error) and a
``method`` argument (``'cpi'`` or ``'scpi'``) selecting the resampling
functional defined below.

- **Regression losses:** ``'squared_error'`` (``'l2'``/``'mse'``),
  ``'absolute_error'`` (``'l1'``/``'mae'``), ``'huber'``, ``'pinball'``.
- **Classification losses:** ``'log_loss'`` (``'bce'``/``'cross_entropy'``),
  ``'brier'``, ``'zero_one'`` — the model must output a probability ``P(y=1)``.
- **Custom:** any callable ``loss(y_true, y_pred)`` returning the per-sample loss.

Passing true labels ``y`` at call time (``explainer(X_test, y=y_test)``) uses the
loss-difference (DFI) form. If ``y`` is omitted, a label-free form referencing the
model's own prediction is used (prediction shift for regression losses; a Bregman
divergence such as KL for proper scoring rules). Non-proper losses like
``'zero_one'`` should be used with ``y``. Both Brier and log loss accept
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
       method="scpi",               # One coupling draw per replicate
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

**Example with CPI (default):**

.. code-block:: python

   from fdfi.explainers import FlowExplainer

   explainer = FlowExplainer(
       model.predict,
       X_background,
       fit_flow=True,           # Fit normalizing flow during init
       method='cpi',            # CPI (default)
       num_steps=200,           # Flow training iterations
       nsamples=50,             # Monte Carlo samples
       random_state=42,
   )
   results = explainer(X_test)

   print("Z-space importance (CPI):", results.get_phi_Z())
   print("Confidence intervals:")
   ci = results.conf_int(alpha=0.05, target="Z")

**Example with SCPI (Sobol-CPI):**

.. code-block:: python

   from fdfi.explainers import FlowExplainer

   explainer = FlowExplainer(
       model.predict,
       X_background,
       fit_flow=True,
       method='scpi',           # SCPI (Sobol-CPI)
       num_steps=200,
       nsamples=50,
   )
   results = explainer(X_test)

   print("Importance (SCPI):", results.get_phi_Z())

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

Cross-Fitting (Crossfitting)
----------------------------

The ``Crossfitting`` class wraps any of the above explainers and performs
K-fold cross-fitting so that the disentanglement map is never evaluated on
its own training data.  This yields valid standard errors and confidence
intervals even when the sample size is small.

.. autoclass:: fdfi.explainers.Crossfitting
   :members:
   :special-members: __init__, __call__
   :show-inheritance:

**Example — cross-fitted OTExplainer (default KFold):**

.. code-block:: python

   from fdfi.explainers import Crossfitting, OTExplainer

   cf = Crossfitting(
       model.predict,
       data=X_background,
       explainer_class=OTExplainer,
       cv=5,                    # 5-fold KFold (default)
       nsamples=50,
       random_state=42,
   )
   results = cf()               # cross-fit on X_background
   ci = results.conf_int(alpha=0.05)
   print(ci.summary())

**Example — using a custom sklearn splitter:**

.. code-block:: python

   from sklearn.model_selection import StratifiedKFold, ShuffleSplit
   from fdfi.explainers import Crossfitting, EOTExplainer

   # Stratified K-Fold (preserves class balance)
   cf = Crossfitting(
       model.predict, X_background,
       explainer_class=EOTExplainer,
       cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
       y=y_train,               # required for stratification
       nsamples=50,
   )
   results = cf()

   # ShuffleSplit (random train/test splits)
   cf = Crossfitting(
       model.predict, X_background,
       explainer_class=OTExplainer,
       cv=ShuffleSplit(n_splits=10, test_size=0.2, random_state=0),
   )
   results = cf()

**Ensemble prediction on new data:**

.. code-block:: python

   # After cross-fitting, predict on unseen data
   results_new = cf(X_test)     # averages across all fold explainers

.. warning::

   ``results = cf()`` holds the held-out per-sample UEIFs (``get_ueifs_X()``,
   ``get_ueifs_Z()``) pooled over ``results.n_folds`` folds. Their standard
   error uses ``sqrt(n (K - 1) / K)``, and ``get_phi_X()`` sets the estimate
   of a feature with a negative mean to 0, so do not compute inference from
   them directly: use ``results.conf_int()``, or
   ``fdfi.inference.conf_int(results.get_ueifs_X(), groups=np.arange(d),
   n_folds=results.n_folds)`` (each feature its own group, so that, as in
   ``Crossfitting``, a feature with a negative mean is set to 0).

   ``results_new = cf(X_test)`` keeps only the averaged estimates and pooled
   standard errors of the fold explainers, so ``get_ueifs_X()``,
   ``get_ueifs_Z()`` and ``results_new.conf_int(groups=...)`` raise
   ``ValueError``; feature-level ``conf_int()`` works.

Group Importance
----------------

The results of all explainer classes support group-level feature importance
via the ``groups`` argument of ``results.conf_int()``, which aggregates the
per-sample UEIFs held by the results to group-level importance, standard
errors, and p-values. The results of ``Crossfitting`` on new data
(``cf(X_new)``) hold no per-sample UEIFs and support feature-level
inference only.

Groups can be specified as:

- A ``dict`` mapping group names to lists of feature indices.
- A 1-D ``numpy`` array of group labels (one per feature).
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

**Example — with Crossfitting:**

.. code-block:: python

   from fdfi.explainers import Crossfitting, OTExplainer

   cf = Crossfitting(model.predict, X_background, cv=5, nsamples=50)
   results = cf()  # cross-fit first
   res = results.conf_int(groups={"signal": [0, 1, 2], "noise": [3, 4]})
