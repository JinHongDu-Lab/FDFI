Named inputs and held-out evaluation
====================================

Which observations play each role?
----------------------------------

The **training** rows fit the predictor and any preprocessing. The **background**
rows passed as ``data=`` fit the Gaussian map or train the flow, unless an external
flow is supplied. The **evaluation** rows passed to ``explainer(X, y=y)`` determine
which observations contribute to the reported importance. Only the features
must match. The three sample sizes can differ.

The example below uses 150 training, 90 background and 60 evaluation rows.
It estimates feature importance for the fitted predictor on unseen
observations while keeping the reference sample fixed. The same explainer
can then compare cohorts without refitting the map. Omitting ``y`` measures changes in predictions.
With ``y``, the score uses the evaluation responses. For squared error and
Brier loss, response-aware CPI includes an orthogonalizing term. With a
noisy EOT coupling, CPI also corrects for Monte Carlo variance in these
losses. See :doc:`concepts` for the definitions. The two calls draw fresh
Monte Carlo samples.

.. literalinclude:: ../../examples/held_out.py
   :language: python
   :start-at: import numpy
   :end-before: if __name__

Run ``python examples/held_out.py`` from an installed checkout for OT and EOT,
or add ``--flow`` with the flow extra installed. The short flow fit illustrates
the interface. Check diagnostics before interpreting a fitted map.

Full-data descriptions may reuse observations. Holding out evaluation rows
reduces reuse but does not by itself establish valid inference. In particular,
the replacement rule matters. With ``resample`` the pool consists of encoded
background rows. With ``permutation`` the explainer permutes evaluation
coordinates. With ``normal`` it draws standard normal values. Flow's
``condperm`` fits a conditional regression to the evaluation coordinates and
permutes residuals. None of these calls refits the background transformation.

Data frames, arrays and prediction functions
-----------------------------------------------

Use nonempty, finite numeric matrices. An OT or EOT background needs at least
two rows. One evaluation row is valid for estimation. Its standard errors are
undefined and inference needs at least two observations. Supply a one-dimensional
response with one value per row. A pandas Series must have the same index in
the same order as the evaluation frame. Binary losses need labels 0 or 1 and
probabilities in [0, 1].

* Named frames require unique, nonmissing column labels in the same order.
  Explicit feature names must also be unique and nonmissing. Missing,
  extra, renamed or reordered columns raise an error. When an array is mixed
  with a frame, array columns are positional. The caller is responsible for
  their order. An evaluation-only schema belongs to that result.
* By default, a bound predictor such as ``rf.predict`` with
  ``feature_names_in_`` receives data frames for baseline and counterfactual
  predictions. Other callables receive arrays. For a wrapper that selects
  columns by name, pass a named background and ``model_input="dataframe"``.
  Use ``model_input="array"`` to request arrays explicitly. The predictor must
  return one finite scalar per row, of shape ``(n,)`` or ``(n, 1)``.
* ``results.feature_names`` stores the original labels as a tuple when available.
  ``results.summary_frame()``, ``ci = results.conf_int()``, ``ci.names`` and
  ``ci.summary().table`` use them. Export with ``ci.summary().table.to_csv()``.
  Group results use group names. Latent coordinates use ``Z0``, ``Z1``, etc.
  Plotting and table calls can override display names with ``feature_names=``.
* ``results.evaluation_index`` records the row labels of the contribution
  matrix when the evaluation input is a frame. When pairing contributions
  with a frame, keep the same index and order. A unique, stable observation
  identifier makes this check informative. Identical duplicate labels or a
  reset index can conceal a row swap. Unlabelled arrays are positional.
* For label-free Brier and log losses the reference is a probability in
  [0, 1]. When supplied, observed binary responses must be 0 or 1. Use
  ``zero_one`` with observed binary labels.
* A group dictionary maps each name to distinct features, given by
  zero-based indices or, with named input, by feature names, e.g.
  ``{"vitals": ["LB", "AC"]}``. With ``target="Z"``, groups name latent
  coordinates by ``Z0``, ``Z1``, ... (or by the ``latent_names`` given to the
  explainer) or by position, not by feature names: latent coordinates are
  not paired one to one with features. Indices and names may be mixed,
  and overlap between groups is allowed. A label vector gives one group
  label per coordinate: a NumPy array or a list in feature order, or a
  pandas Series indexed by the feature names. A binary membership frame has
  one row per coordinate and at least one member per group. A Series or
  frame with a default zero-based index is positional; with named input, a
  named index is aligned by feature name, in any order.
* Use ``target="X"`` or ``"Z"``, and ``0 < alpha < 1``. Inference quantiles
  are also interior probabilities. A fixed variance floor with
  ``var_floor_c <= 0`` disables stabilization. A one-sided interval has one
  infinite bound. See :doc:`statistical_inference` for the test definition.
