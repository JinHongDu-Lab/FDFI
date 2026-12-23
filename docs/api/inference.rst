Inference
=========

Overview
--------

The ``fdfi.inference`` module holds the Wald intervals and tests behind
:meth:`~fdfi.results.ExplanationResults.conf_int`, the single entry point for
inference. Contributions computed outside the explainers of this package,
for example by another importance method, become results with
:meth:`~fdfi.results.ExplanationResults.from_contributions` and are tested
with the same method:

.. code-block:: python

   from fdfi.results import ExplanationResults

   # ueifs: (n, d) held-out contributions pooled over two folds
   results = ExplanationResults.from_contributions(ueifs, n_folds=2)
   ci = results.conf_int(alternative="greater", margin_method="fixed")
   ci.summary_frame()

A contribution DataFrame supplies feature names and row labels. Use finite
contributions with at least two rows and the number of folds the rows were
held out from. For cross-fitting with the explainers of this package, use
:class:`~fdfi.explainers.CrossFitExplainer`. See
:doc:`../user_guide/named_inputs` for group membership and ordering.

Functions
---------

.. automethod:: fdfi.results.ExplanationResults.from_contributions
   :no-index:

.. autofunction:: fdfi.inference.wald_inference

.. autofunction:: fdfi.inference.relative_margin

.. autofunction:: fdfi.inference.group_contributions
