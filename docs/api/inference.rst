Inference
=========

Overview
--------

The ``fdfi.inference`` module holds the Wald intervals and tests behind
:meth:`~fdfi.results.ExplanationResults.infer`. :func:`~fdfi.inference.infer`
applies the same tests to per-observation contributions computed outside an
explainer, for example in a user-written cross-fitting loop:

.. code-block:: python

   from fdfi.inference import infer

   # ueifs: (n, d) held-out contributions pooled over two folds
   ci = infer(ueifs, n_folds=2, alternative="greater", margin_method="fixed")
   ci.summary_frame()

Functions
---------

.. autofunction:: fdfi.inference.infer

.. autofunction:: fdfi.inference.wald_inference
