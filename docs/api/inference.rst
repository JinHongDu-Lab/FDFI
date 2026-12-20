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

Functions
---------

.. autofunction:: fdfi.inference.conf_int

.. autofunction:: fdfi.inference.wald_inference
