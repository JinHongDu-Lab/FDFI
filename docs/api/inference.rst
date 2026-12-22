Inference
=========

Overview
--------

The ``fdfi.inference`` module holds the Wald intervals and tests behind
:meth:`~fdfi.results.ExplanationResults.conf_int`. :func:`~fdfi.inference.conf_int`
applies the same tests to per-observation contributions computed outside an
explainer, for example in a user-written cross-fitting loop:

.. code-block:: python

   from fdfi.inference import conf_int

   # ueifs: (n, d) held-out contributions pooled over two folds
   ci = conf_int(ueifs, n_folds=2, alternative="greater", margin_method="fixed")
   ci.summary_frame()

A contribution DataFrame supplies labels for ``ci.names``. Use finite
contributions with at least two rows, a positive integer ``n_folds``, a
boolean ``threshold_null`` and an ``alpha`` strictly between zero and one.
Use the fold count associated with the contributions. A disjoint K-fold
partition has at most as many folds as observations. A repeated random
splitter can produce more splits than distinct held-out rows. The matrix
alone cannot identify the splitting scheme or validate its statistical
assumptions. See :doc:`../user_guide/named_inputs` for group membership and
ordering.

Functions
---------

.. autofunction:: fdfi.inference.conf_int

.. autofunction:: fdfi.inference.wald_inference

.. autofunction:: fdfi.inference.relative_margin

.. autofunction:: fdfi.inference.group_contributions
