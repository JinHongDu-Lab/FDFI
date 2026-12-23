Frequently Asked Questions
==========================

General Questions
-----------------

What does DFI stand for?
~~~~~~~~~~~~~~~~~~~~~~~~

**D**\ isentangled **F**\ eature **I**\ mportance. It's a framework for
computing feature importance by mapping correlated features to a latent space
where they are independent, measuring importance there, and mapping the result
back.  Three variants are implemented, differing only in how that map is built:
Gaussian OT (:class:`~fdfi.explainers.OTExplainer`), entropic OT
(:class:`~fdfi.explainers.EOTExplainer`), and normalizing flows
(:class:`~fdfi.explainers.FlowExplainer`).  See :doc:`choosing_explainer`.

How is DFI different from SHAP?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

SHAP uses Shapley values from game theory, computing the average marginal 
contribution of each feature across all possible feature orderings. DFI uses 
**optimal transport** to create counterfactual distributions, specifically:

1. Transform to an uncorrelated representation (Z-space)
2. Replace each feature with an independent sample
3. Measure the change in model output

Both measure feature importance but use different mathematical frameworks.

When should I use DFI vs SHAP?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use DFI when:

- You have continuous or mixed-type data
- You want built-in confidence intervals and p-values
- You prefer an OT-based interpretation

Use SHAP when:

- You need exact Shapley values
- You're using tree models (TreeSHAP is very fast)
- You want the game-theoretic interpretation

Explainer Questions
-------------------

Which explainer should I start with?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Start with **OTExplainer**. It's fast, stable, and works well for most 
continuous data problems.

.. code-block:: python

   from fdfi.explainers import OTExplainer
   explainer = OTExplainer(model.predict, data=X_train, nsamples=50)
   results = explainer(X_test)

How do I handle categorical features?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The explainers whiten the features and use the quadratic cost, so every
feature is treated as continuous.  Binary or ordinal features can be included
as numeric columns, but the Gaussian disentangling map is then only an
approximation.  Nominal features with several levels should be encoded before
fitting the model and the explainer; reporting their importance as a group
(``conf_int(groups=...)``) aggregates the encoded columns.  There is no built-in Gower or mixed-type cost.

Statistical Inference Questions
-------------------------------

How do I get confidence intervals?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the ``conf_int()`` method after computing importance:

.. code-block:: python

   results = explainer(X_test)
   ci = results.conf_int(alpha=0.05, alternative="two-sided")

   print("Estimates:", ci.get_score())
   print("CI Lower:", ci.get_ci_lower())
   print("CI Upper:", ci.get_ci_upper())
   print("P-values:", ci.get_pvalue())

What is the variance floor?
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The **variance floor** is added to the squared standard errors so that tests
against a margin at or near zero do not overstate the significance of
features with near-zero importance, whose raw standard errors can be
spuriously small. With ``var_floor_method='mixture'``, a
:class:`~fdfi.utils.TwoComponentMixture` is fitted to the raw standard errors
and the upper quantile of the *smaller* (noise) component is the floor. The
default relative margin keeps the null away from zero and uses no floor,
unless the total importance is not significantly positive.

.. code-block:: python

   ci = results.conf_int(
       margin_method="fixed", margin=0.0,
       var_floor_method="mixture",
       var_floor_quantile=0.90,     # quantile of the noise component
   )

What is the practical margin?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The **margin** is a threshold for practical significance. Instead of testing
:math:`H_0: \phi_j = 0`, ``conf_int()`` tests :math:`H_0: \phi_j \leq m`. By
default :math:`m` is 1% of the total importance (``margin_method='relative'``,
``margin_fraction=0.01``); a margin on the scale of the importance can be
fixed instead.

.. code-block:: python

   ci = results.conf_int(margin_fraction=0.05, alternative="greater")  # 5% of the total
   ci = results.conf_int(
       margin=0.01,  # Only significant if importance > 0.01
       margin_method="fixed",  # otherwise margin is ignored
       alternative="greater",
   )

How do I run a one-sided test?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``alternative='greater'`` (or ``'less'``) to :meth:`~fdfi.results.ExplanationResults.conf_int`.
The resulting CI has an open bound (``+inf`` or ``-inf``), and
:func:`~fdfi.plots.confidence_interval_plot` renders it automatically with a
caret stub.

.. code-block:: python

   ci = results.conf_int(alpha=0.05, alternative="greater")
   from fdfi.plots import confidence_interval_plot
   confidence_interval_plot(ci, feature_names=feature_names)

See :doc:`statistical_inference` for a full discussion of one-sided tests,
variance floors, and FDR correction.

How do I correct for multiple testing?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``multitest_method`` to :meth:`~fdfi.results.ExplanationResults.conf_int`:

.. code-block:: python

   ci = results.conf_int(alpha=0.05, multitest_method="fdr_bh")
   # ci.get_pvalue_adj() contains Benjamini-Hochberg adjusted p-values
   # ci.get_reject_null() reflects the adjusted decision

Performance Questions
---------------------

How can I speed up explanation?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Reduce nsamples** (but increases variance):

   .. code-block:: python

      explainer = OTExplainer(model, data=X, nsamples=20)

2. **Use subset of background data**:

   .. code-block:: python

      from fdfi.utils import sample_background
      X_bg = sample_background(X_train, n_samples=100)
      explainer = OTExplainer(model, data=X_bg)

3. **Use a cheaper explainer**: ``OTExplainer`` has a closed-form transport map
   and is faster than ``EOTExplainer`` (several coupling draws per
   evaluation) or ``FlowExplainer`` (flow training).

Why is EOTExplainer slower than OTExplainer?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both use closed-form Gaussian maps, but the entropic coupling is random, so
EOTExplainer averages the model over draws from the coupling.  For the squared
error the CPI averaging uses two draws per counterfactual replicate, about
twice as many model evaluations as OTExplainer, and ``n_eta`` draws for other
losses. The SCPI averaging reuses the first draw, so computing both adds
little.

Troubleshooting
---------------

I get "Flow matching requires torch" error
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only ``FlowExplainer`` requires PyTorch.  Install the flow dependencies:

.. code-block:: bash

   pip install -e ".[flow]"

Or switch to ``OTExplainer`` / ``EOTExplainer``, which never import torch.

My confidence intervals are all negative to positive
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This happens when the standard errors are large relative to the estimates. 
Try:

1. Increase ``nsamples`` for lower variance
2. Use more test samples
3. Your features may genuinely have low importance

I get NaN or infinite values
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check for:

1. NaN values in your data
2. Model returning NaN for some inputs
3. Very large or small feature values (consider standardizing)
