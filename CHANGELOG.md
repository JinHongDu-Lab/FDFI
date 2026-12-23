# Changelog

## [0.3.0] - Unreleased
### Changed
- **Inference is a method of the results object**: ``results.conf_int()``
  replaces ``explainer.conf_int()``. The old method used the results saved by
  the explainer's last call, so calling the explainer on new data silently
  changed the inference for earlier results.
  ``results.conf_int(...)`` now uses only the values held by ``results``, can
  be called repeatedly with different settings (e.g. significance levels,
  groups or margins), and is not affected by later calls. The results also
  hold the per-sample pseudo outcomes (UEIFs), read with ``get_ueifs_X()`` and
  ``get_ueifs_Z()``, which group inference uses. **Breaking:**
  ``explainer.conf_int()``, ``explainer.summary()`` and the deprecated
  ``explainer.group_importance()`` were removed; replace
  ``explainer(X); explainer.conf_int(...)`` with
  ``results = explainer(X); results.conf_int(...)``.
- **Every explainer computes both averagings**: CPI (apply the loss to each
  replacement draw, then average) and SCPI (average the counterfactual
  predictions, then apply the loss) are computed from the same draws in one
  call, at little extra cost. The getters, ``summary_frame()`` and
  ``conf_int()`` take ``averaging='cpi'`` (the default) or ``'scpi'``, and
  the summary table names it (``Method: OTExplainer (CPI)``);
  ``results.averagings`` lists the averagings held. With the same seed, the
  values of each averaging equal those of 0.2.1 with ``method='cpi'`` or
  ``method='scpi'``. **Breaking:** the constructor argument ``method`` was
  removed (passing it raises ``TypeError``); replace ``method='scpi'`` with
  ``averaging='scpi'`` in the getters and ``conf_int()``. The explainers and
  their calls refuse ``averaging``, which they would otherwise ignore.
- **``ConfIntResults`` holds all inference results**: one value per feature or
  group is read with the ``get_*()`` methods, and the settings with a single
  value are in the dictionary ``ci.settings`` (``explainer``, ``averaging``,
  ``target``, ``alpha``, ``alternative``, ``multitest_method``, ``margin``,
  ``margin_method``, the rule that set the margin, ``margin_quantile``,
  ``margin_fraction``, ``var_floor_method``, ``var_floor_c``,
  ``var_floor_quantile`` and, for
  groups, ``threshold_null``). **Breaking:** replace
  ``get_groups()`` with ``names``, and ``get_alternative()``,
  ``get_multitest_method()``, ``get_margin()``, ``get_margin_method()`` and
  the attributes ``alpha`` and ``target`` with ``ci.settings[...]``.
- **``ci.summary()`` formats the results of ``conf_int()``** without computing
  them again: ``print(results.conf_int(...).summary())`` shows the table,
  ``as_text()``, ``as_latex()`` and ``as_html()`` export it, and Jupyter
  displays it as HTML. ``ci.summary().settings`` and ``ci.summary().table``
  give the settings and the results behind the table. It replaces ``explainer.summary(...)``, which printed
  the table, or returned it as a string with ``print_output=False``.
- **Breaking:** ``to_frame()`` of both result objects was renamed
  ``summary_frame()``, as in statsmodels.
- **Breaking:** the arrays returned by the getters of both result objects
  are read-only, so that a result cannot be changed after it is created; use
  ``np.array(results.get_phi_X())`` for a writable copy. The explainer
  attributes ``ueifs_X`` and ``ueifs_Z`` were removed; use
  ``results.get_ueifs_X()`` and ``results.get_ueifs_Z()``. ``ConfIntResults``
  is created by ``results.conf_int()``; its
  constructor now takes ``(data, settings)`` instead of
  ``(data, alpha=, target=)``.
- **Breaking:** ``ExplanationResults.importance()`` and ``top_features()`` were
  removed; use ``get_phi_X()`` or ``get_phi_Z()``, and
  ``summary_frame(sort=True)`` for the features ordered by importance.
- **Inference output states its null hypothesis**: ``conf_int()`` tests
  ``H0: phi <= m`` and its intervals are for ``phi``, but the output did not
  show ``m`` beside them, so an interval above 0 with ``p = 0.5`` looked
  contradictory when ``m`` was chosen from the estimates. The summary table
  now states ``H0``, the value of ``m`` and the rule that set it, and the
  decision rule; it gives the z-statistic against ``m`` and marks with
  ``(m)`` the unit whose estimate is ``m`` under the gap rule (its
  z-statistic is 0). The printed ``ConfIntResults`` states ``H0`` too.
- **Relative margin by default**: ``conf_int()`` now tests
  ``H0: phi_u <= c * total`` (``margin_method='relative'``,
  ``margin_fraction=0.01``): a unit is significant when it carries more than
  1% of the total importance, the sum of the estimates of all features with
  negative estimates set to zero. The test is the Wald test of the contrast
  ``psi_u - c * psi_total`` of the per-observation contributions, so its
  standard error includes the sampling error of ``m``, and its null boundary
  lies away from zero, where the influence function does not degenerate.
  It replaces the automatic margin chosen from the estimates, which could be
  the estimate of a tested unit (``z = 0``, ``p = 0.5`` despite an interval
  above 0). **Breaking:** default decisions change; pass
  ``margin_method='auto'`` and ``var_floor_method='mixture'`` for the
  0.2.1 defaults.
- **Variance floor only where needed**: the new default
  ``var_floor_method='auto'`` uses no floor with the relative margin and the
  mixture floor with the other margins; ``'none'`` turns the floor off. When
  the total importance is not significantly positive at level ``alpha``, the
  relative margin is itself near zero, so ``'auto'`` uses the mixture floor
  there too and the summary says so.
- The user guide and FAQ examples of the variance floor used argument names
  that do not exist (``variance_floor_q``, ``variance_floor_method``); they
  now use ``var_floor_quantile`` and ``var_floor_method``.
- A nonzero ``margin`` with a ``margin_method`` other than ``'fixed'`` is
  ignored, as before, but now raises a ``UserWarning`` that says so.
- One-sided (``'greater'``) p-values use the normal survival function, so
  they stay accurate far in the tail instead of rounding to 0.

### Removed
- **``Crossfitting``**: the wrapper refitted the model and the resampling
  pool in each fold but fitted the transformation on all rows, so it was not
  full cross-fitting. It is replaced by ``CrossFitExplainer`` (see Added).
  **Breaking:** ``fdfi.Crossfitting`` and ``fdfi.explainers.Crossfitting``
  no longer exist.

### Added
- Numeric DataFrames and aligned response Series for OT, EOT and Flow. Feature names follow each result into tables, summaries and
  plots. Bound predictors with ``feature_names_in_`` receive named
  inputs. Set ``model_input="dataframe"`` for a name-dependent wrapper.
- A runnable example in ``examples/held_out.py`` separates model training,
  transformation fitting and evaluation, with and without responses.
- Input checks for feature schemas, responses, predictions, settings, losses,
  inference groups and plots. Reordered columns and misaligned response indices
  now raise errors. Overlapping groups and one-sided intervals remain supported.
  Plots still accept missing feature values and contributions, as before.
- ``import fdfi`` makes ``fdfi.inference`` available.
- ``CrossFitExplainer(estimator, explainer_class=OTExplainer, cv=5)``: in
  each fold it fits a clone of the estimator and builds the explainer
  (transformation and resampling pool) on the training rows, with its own
  random stream (or a seed per fold), and explains the held-out rows. Its
  results hold both averagings for all rows, and ``conf_int()`` uses the
  cross-fitted scale ``sqrt(n (K - 1) / K)``. The test sets must partition
  the rows. A binary classifier is explained through
  ``predict_proba(X)[:, 1]``, compared by the loss with the indicator of
  its second class (any numeric label coding). Latent-space results are kept only when the
  latent coordinates agree across folds (OT, EOT, or Flow with a shared
  ``flow_model``). OT and EOT warn when a training fold has no more rows than
  features.
- Groups in ``conf_int()`` can name their features:
  ``groups={"vitals": ["LB", "AC"]}``, also mixed with column indices
  (integers are always positions). A
  vector of group labels may be a list or a pandas Series indexed by the
  feature names, and a membership frame indexed by the feature names is
  aligned by name in any order; an index ``0..d-1`` that is also the integer
  feature names in another order is refused as ambiguous. With
  ``target="Z"``, groups use the latent
  labels ``Z0``, ``Z1``, ... or positions, not feature names, since latent
  coordinates are not paired one to one with features.
- ``latent_names`` keyword of the explainers and ``CrossFitExplainer``:
  labels of the latent coordinates in results, latent-space groups and the
  diagnostics plot.
- ``waterfall_plot(results, row=...)`` accepts a label of the evaluation
  index as well as a position; ``summary_bar()`` accepts the result of
  ``conf_int()``.
- ``force_plot(base_value, results, row=...)`` plots one observation, selected
  as in ``waterfall_plot``; without ``row`` it still averages over the rows,
  but feature values for its labels now require ``row``, so that one
  observation's values no longer label the averaged contributions. A ``row``
  given with a single vector of contributions raises an error instead of being
  ignored.
- ``OTExplainer``, ``EOTExplainer``, ``FlowExplainer`` and
  ``CrossFitExplainer`` are available from the top-level package
  (``from fdfi import OTExplainer``) as well as from ``fdfi.explainers``.
- ``fdfi.inference`` holds the Wald inference behind ``results.conf_int()``.
  ``ExplanationResults.from_contributions(ueifs, n_folds=K)`` turns
  per-observation contributions computed outside the explainers, for example
  by another importance method, into results whose ``conf_int()`` applies
  the same tests.

### Fixed
- A unit with zero standard error has an infinite z-score, with the sign of its
  distance from the margin, and is ranked by it. It had z = 0, the value of a
  unit at the margin.
- ``sampling_method='permutation'`` with one explained row, and ``'condperm'``
  with the default permuter and no more rows than features, raise an error; the
  counterfactuals equalled the rows, so every score was zero.
- ``diagnose(X_orig=...)`` refuses a frame with other columns or another order.
- Explainers copy their background data, so that editing the caller's array
  later does not change the scores.
- ``FlowExplainer.fit_flow(X)`` refuses data whose features differ from those
  of the explainer, and an array keeps the known feature names.
- ``ci.summary()`` and ``confidence_interval_plot(ci)`` on a
  ``ConfIntResults`` built without the settings of ``conf_int()`` raise a
  ``ValueError`` naming the missing settings instead of a ``KeyError``
  (``margin_fraction`` is needed only for the relative margin, and
  ``explainer`` is optional).
- An explainer with ``loss="zero_one"`` and no ``y`` raises a ``ValueError``
  saying that the loss needs the observed labels; label-free importance is not
  meaningful for this discontinuous loss.
- Check evaluation row labels before pairing contributions with feature
  frames.
- Reject missing or duplicate feature names, invalid Brier probabilities and
  nonbinary zero-one labels. Preserve soft probability references for
  Brier and log loss.
- Avoid integer wraparound in regression losses and handle reversed
  feature matrices when converting to PyTorch tensors.
- ``FlowExplainer.set_flow()`` and ``fit_flow()`` no longer re-encode the
  data for diagnostics when ``compute_diagnostics=False``.
- The flow Jacobian no longer triggers PyTorch's warning about converting a
  tensor that requires grad; the values are unchanged.
- The ``TwoComponentMixture`` docstring no longer raises a ``SyntaxWarning``
  (invalid escape sequence) when ``fdfi.utils`` is first compiled.
- ``as_latex()`` escapes a backslash in a label as ``\textbackslash{}``
  (its braces were escaped as well), as well as ``<``, ``>`` and ``|``, which
  print as other characters in the default font encoding, and ``[`` and ``*``,
  which LaTeX read as options of a line break at the start of a row.

### Replication
- The benchmark cross-fits DFI-OT, DFI-EOT and FDFI with
  ``CrossFitExplainer`` (one seed per fold, the auxiliary flow passed as
  ``flow_model``; one call gives both averagings, and its recorded time
  includes the fold forests) and computes the tests of every method with
  ``ExplanationResults.from_contributions(...).conf_int()`` (fixed
  margin 0, one-sided, fixed variance floor of Appendix B) instead of its own
  function, and sets the FDFI resampling pool with ``set_flow()``; the numbers
  are unchanged. The forests are fitted in parallel (with the shard's
  threads in ``rerun_parallel.py``) and predict serially.
- The FDFI rows of the benchmark (Figures 1 and B.1) and the DFI-OT, DFI-EOT
  and FDFI times of Figure 2 were recomputed with fdfi 0.3.0 and Python
  3.13.18 on the machine of the reported results, whose GPU software had
  changed since the earlier run. The AUC, power and Type-I error of FDFI are
  unchanged; the mean times are 2-14% lower.
- The bootstrap intervals of the benchmark summaries (the shaded bands of
  Figures 1 and B.1) now all use one fixed seed. Each interval had a seed set
  by the position of its rows in the results table, so ``run_benchmark.py
  --rerun`` and ``rerun_parallel.py``, which collect the rows in different
  orders, gave slightly different bands. The intervals were recomputed from the
  saved results; the band edges move by at most 0.012, and the curves are
  unchanged.
- ``rerun_parallel.py``: ``benchmark --families`` and ``runtime --methods``
  run only the given methods. ``merge`` keeps the order and the exact values of
  the rows it does not replace.
- ``case_studies.py`` no longer suppresses warnings. Both case studies keep
  their data in pandas data frames (case study 1 explains ``rf.predict``),
  so feature names reach the results, tables and plots without being passed
  again, and their feature groups are matched by feature name.
- The replication README states that the simulated covariates, drawn with
  NumPy's ``multivariate_normal``, are reproduced exactly on Linux x86-64 (the
  platform of the reported results) and differ on other platforms.
- The replication environment uses Python 3.13.18 instead of 3.10.19, with
  the same versions of all other packages. ``requirements-lock.txt`` lists the
  environment in which the case studies and the benchmark were rerun with it
  on the machine of the reported results.
- The bundled source archive is ``fdfi-0.3.0.tar.gz``, whose interface the
  scripts use; the shipped simulation results were computed with fdfi 0.2.1
  (FDFI and the times of OT, EOT and FDFI with 0.3.0), and 0.3.0 gives the
  same benchmark numbers.

### Supported Python versions
- fdfi requires Python 3.11 or later (Python 3.8, 3.9 and 3.10 have reached end
  of life); the tests run on Python 3.11 to 3.14.

## [0.2.1] - 2026-11-29
### Fixed
- **Gaussian EOT coupling**: ``EOTExplainer`` used the scale
  ``sqrt(1+eps)/(1+eps/2)``, which is not the entropic OT solution. The
  Gaussian coupling between ``N(0, I)`` marginals with quadratic cost has
  cross-covariance ``s = (sqrt(eps^2 + 16) - eps)/4`` and conditional variance
  ``1 - s^2`` (``fdfi.explainers.eot.gaussian_eot_scale``).
- **EOT latent features** are drawn from the coupling, so they have the
  ``N(0, I)`` marginal, and the latent regression is the average of the model
  over ``n_eta`` backward draws instead of the model at the barycentric map.
  ``Crossfitting`` uses the same construction.
- **CPI first-order bias**: with outcomes and the squared error,
  ``method='cpi'`` adds the orthogonalizing term ``(y - ŷ)(ŷ - E_b[ŷ_b])`` so
  that its expectation no longer depends on the regression error at first
  order. This applies to all explainers.
- **Gap margin with unbiased null scores**: null scores now take either sign.
  The ``'gap'`` rule used a floor of 1% of the smallest positive score, which
  always created a 100x jump at the first positive score and split the null
  cluster. With negative scores the floor is now the magnitude of the most
  negative score, and the margin is clipped at zero, as for the
  ``'mixture'`` rule.
- **Crossfitting draws per fold**: every fold explainer received the same
  ``random_state``, so ``EOTExplainer`` gave rows in different folds identical
  coupling noise and counterfactual draws, and the standard errors were too
  small.  Each fold now draws from its own seed, spawned from
  ``random_state``, whose default is now 0, so cross-fitted results are
  reproducible by default.
- **Repeated calls reused the same draws**: every call of ``OTExplainer``,
  ``EOTExplainer`` or ``FlowExplainer`` restarted the counterfactual and
  coupling streams from ``random_state``, so scoring a test set in equal-size
  chunks gave correlated per-sample scores and too small pooled standard
  errors.  Each call now draws from a new stream spawned from
  ``random_state``; a sequence of calls stays reproducible.
- **Significance below the margin**: with ``alternative='two-sided'`` and a
  positive margin, ``conf_int()`` rejected the null for scores significantly
  *below* the margin, so ``summary()`` and ``significant()`` reported
  practically null features as significant. Both ``'two-sided'`` and
  ``'greater'`` now test ``H0: phi <= margin`` and reject only when the
  interval lies above the margin; the two-sided p-value is
  ``min(1, 2 * P(Z > zscore))``.
- ``Crossfitting(...)(X_new, y=y_new)`` ignored ``y``; the outcomes are now
  passed to every fold explainer.
- ``EOTExplainer(auto_epsilon=True)`` chooses epsilon from a subsample with a
  fixed seed, so it depends on the data only and all ``Crossfitting`` folds
  share it.
- ``EOTExplainer(n_jobs=1)`` calls the model on the calling thread, so
  thread-local settings such as ``torch.no_grad()`` apply.
- The FAQ described Gower-distance options for ``EOTExplainer`` that do not
  exist, and the user guide and API page listed nonexistent ``target``,
  ``stochastic_transport`` and ``cost_metric`` options.
- **Result objects shared arrays with the explainer**: changing an array
  returned by a getter in place changed every later ``conf_int()``. The
  result objects now hold read-only copies.
- **Cross-fitted group standard errors** used ``sqrt(n)`` while feature-level
  ones used ``sqrt(n (K-1)/K)``, so group intervals were narrower. Both now use
  the cross-fitting scale.
- ``Crossfitting(...)(X_new)`` left the per-sample scores of the cross-fitted
  run in place, so ``conf_int(groups=...)`` silently described the original
  data. Group inference now raises an error after scoring new data.
- ``OTExplainer`` and ``EOTExplainer`` failed for a single feature, and a
  single explained observation gave a zero standard error and significant
  features; it now gives ``NaN`` standard errors and ``conf_int()`` raises.
- NaN scores no longer break the ``'gap'`` and ``'mixture'`` margins.
- ``OTExplainer`` validates ``method`` at construction, ``FlowExplainer``
  validates ``jacobian_mode`` (a misspelling silently used ``'average'``), and
  ``confidence_interval_plot`` raises a ``TypeError`` for a plain ``dict``.
- The ``Crossfitting`` docstring said the disentangling map is fitted on each
  training fold; it is fitted on the full data, and only the predictor and the
  resampling pool are fold-specific.

### Added
- ``EOTExplainer(n_eta=10)``: coupling draws for the CPI baseline.  For the
  squared error, ``method='cpi'`` uses two coupling draws per counterfactual
  replicate and removes the Monte Carlo bias of the baseline and the
  replicates; other losses use ``n_eta`` draws per replicate.
- ``EOTExplainer(n_jobs=1)``: features scored in parallel threads, with
  results independent of ``n_jobs``. It speeds up models that predict on a
  single core; models that already use all cores gain little.

### Changed
- ``Crossfitting`` obtains each fold's per-sample scores and training-fold
  resampling pool through the explainers' shared ``_ueifs`` and ``_set_pool``
  methods, and ``FlowExplainer`` computes its scores through the shared
  aggregation; explainers without them are no longer accepted.
- **Migration:** EOT scores computed with ``epsilon > 0`` change; at
  ``epsilon = 0`` the coupling is the Gaussian OT map. Attributed importance
  follows the barycentric projection, so for standardized features
  ``sum(phi_X) = s^2 * sum(phi_Z)``.
- ``EOTExplainer(method='scpi')`` uses one joint draw of the latent coordinate
  and coupling noise per counterfactual replicate, and evaluates the baseline
  on the same coupling draws, so their noise cancels up to an
  ``O(1/nsamples)`` bias, which can be large for models that are nonlinear in
  the coupling noise.

## [0.2.0]
Not released separately; these changes are part of 0.2.1.

### Changed
- **Result objects.** Calling an explainer now returns an `ExplanationResults`
  object and `conf_int()` returns a `ConfIntResults` object instead of a plain
  `dict`. Read values with getters such as `results.get_phi_X()`,
  `ci.get_pvalue()` and `ci.get_ci()`; the objects also provide `to_frame()`,
  `top_features()` / `significant()` and an informative printed summary.
  **Breaking:** key access such as `results["phi_X"]` raises `TypeError`, and
  `confidence_interval_plot` accepts only a `ConfIntResults`.
- **`summary()` no longer returns the table when printing.** With the default
  `print_output=True` it prints the table and returns `None`, so the table is no
  longer displayed twice in Jupyter/IPython. Use `print_output=False` to obtain
  the string.

### Added
- Informative `__repr__` / `__str__` for all explainer classes (`OTExplainer`,
  `EOTExplainer`, `FlowExplainer`, `Crossfitting`) and result classes.

### Fixed
- Return type annotation of `OTExplainer.__call__` (was `np.ndarray`).
- API docs listed a non-existent `summary(feature_names=None)` signature.

## [0.1.0]
### Fixed
- **CPI/SCPI resampling definitions** now match the FDFI paper. ``method='cpi'``
  computes one half the average per-resample loss difference, while
  ``method='scpi'`` averages counterfactual predictions before applying the
  loss difference. Previously the method labels were reversed and the
  loss-first score omitted CPI's one-half normalization.
- Added exact formula tests and a Gaussian OT simulation test for the
  squared-loss population agreement of normalized CPI and SCPI.

### Changed
- **Migration:** with identical data and random draws, old ``method='cpi'`` is
  new ``method='scpi'``; old ``method='scpi'`` is twice new ``method='cpi'``.
  Estimator-dependent importance values, standard errors, intervals, and plots
  should be regenerated after upgrading.

## [0.0.10] - 2026-08-04
### Removed
- **`TreeExplainer`, `LinearExplainer`, and `KernelExplainer`**: these were placeholders whose `__call__` raised `NotImplementedError`, and they are gone from `fdfi.explainers` along with their API pages, user-guide sections, and tests. The three implemented variants (`OTExplainer`, `EOTExplainer`, `FlowExplainer`) are model-agnostic — they wrap any callable `f(X) -> y` — so tree ensembles, linear models, and arbitrary black boxes are already covered without a model-specific class. **Breaking:** code that imported these names now raises `ImportError` instead of failing later at call time.

### Fixed
- **Documentation that described parameters which do not exist**: `docs/user_guide/statistical_inference.rst` told users to call `OTExplainer(..., crossfit=True, n_folds=5)`. Neither parameter exists; both were absorbed by `**kwargs`, so users got no error and no cross-fitting. Rewritten to use the real `Crossfitting` wrapper. Three further examples constructed the unexported base `Explainer` with the internal `fit_flow` flag.
- **Math rendering**: `concepts.rst` used doubled backslashes inside `:math:` roles, so MathJax read `\\` as a line break and rendered the UEIF equation as garbled multi-line text; `api/explainers.rst` used `$...$` math, which is a MyST extension and is inert in reStructuredText. `choosing_explainer.rst` had a section heading with no underline, which filed four hyperparameter subsections under the wrong parent.
- **SCPI definition in the tutorials**: `flow_explainer.ipynb` defined SCPI as `Var_b[f(X̃)]`, contradicting `concepts.rst`, the 0.0.9 changelog, and the notebook's own output. Now stated in loss-general form with `phi_SCPI = phi_CPI + Var_b` as the Sobol connection.
- **Broken packaging extras**: the `docs` extra could not build the documentation (missing `myst-parser`, `nbsphinx`, `ipykernel`), and `all = ["dev", "flow", "docs"]` resolved to three unrelated PyPI distributions rather than this project's own extras. `docs` now also carries `xlrd`, needed to re-execute the CTG case study.
- UEIF is expanded consistently as "uncentered efficient influence function"; the FAQ no longer describes flow-based and entropic OT as the same method.

### Changed
- **Case Study 2 is now a Cardiotocography (CTG) analysis**, adapted from `examples/ctg_analysis_demo.ipynb` and restructured to parallel Case Study 1. It replaces the HIV Flow case study and demonstrates `FlowExplainer` on 21 collinear continuous features.
- All tutorial notebooks re-executed against the current package.
- `docs/conf.py` derives `release` from `fdfi.__version__` rather than a hardcoded literal, and sets `html_baseurl` for canonical links.
- Read the Docs URL added to `README.md` and `pyproject.toml`; the previous `Documentation` URL pointed back at the GitHub repository.

## [0.0.9] - 2026-07-13

> **Historical note:** The CPI/SCPI behavior described in this release section
> used the former, reversed method labels. Version 0.1.0 corrects the labels
> and CPI normalization to match the FDFI paper; use the 0.1.0 migration note
> above when comparing saved results.

### Added
- **Arbitrary loss functions**: importance can now be defined through any per-sample loss instead of only the squared-error (L2) residual difference. New `fdfi/losses.py` registry provides regression losses (`squared_error`/`l2`, `absolute_error`/`l1`, `huber`, `pinball`) and binary-classification losses (`log_loss`/`bce`, `brier`, `zero_one`), plus `resolve_loss()`/`available_losses()`. Custom callables `loss(y_true, y_pred)` are also accepted.
- **`loss` argument** on `OTExplainer`, `EOTExplainer`, `FlowExplainer`, and `Crossfitting` (default squared error → unchanged behaviour). Passing true labels `y` at call time uses the loss-difference (DFI) form; when `y` is omitted a label-free form is used that references the model's own prediction — the prediction shift for regression losses and a Bregman divergence (e.g. KL for log-loss) for proper scoring rules.
- **`method='cpi'|'scpi'`** now available on `OTExplainer` and `EOTExplainer` (previously only `FlowExplainer`), selecting the averaging order for the counterfactual prediction (CPI averages the prediction before the loss; SCPI averages the per-sample loss).
- New tests: `tests/test_losses.py` (registry/built-ins) and loss-integration tests in `tests/test_explainers.py` (L2 parity, regression/classification losses, CPI/SCPI, guards, cross-fitting).

### Changed
- `FlowExplainer` SCPI now follows the documented definition `E_b[L(Y, f(X̃_b))]` (for squared error, equal to CPI plus the prediction variance) rather than the raw prediction variance, making SCPI consistent across all explainers.
- Updated `docs/user_guide/concepts.rst`, `docs/user_guide/choosing_explainer.rst`, and `docs/api/explainers.rst` to document loss selection and the generalized CPI/SCPI formulas.

## [0.0.8] - 2026-06-30
### Added
- **One-sided confidence interval plots**: `confidence_interval_plot()` now detects `alternative='greater'` or `alternative='less'` in the `conf_int()` result dict and renders the open bound as a short stub with a native matplotlib limit-indicator caret (►/◄ via `xuplims`/`xlolims`), following the forest-plot truncation convention. Axis limits exclude the infinite bound; a corner annotation and one-sided hint are added to the default xlabel and title.
- New optional kwargs for `confidence_interval_plot()`: `stub_fraction` (default 0.06), `show_alternative_note` (default True), `note_fontsize` (default 8), `marker` (default 'o').
- Added 15 new tests in `TestCIPlotOneSided` covering smoke rendering, finite axis-limit checks, caret artist presence, backward compatibility, annotation toggle, label content, stub_fraction effect, unknown alternative validation, savepath, and max_display truncation.
- New tutorial section "Visualising One-Sided and Two-Sided Confidence Intervals" in `docs/tutorials/confidence_intervals.ipynb` with a 3-panel side-by-side comparison.

## [0.0.7] - 2026-05-26
### Added
- Working `fdfi.plots` visualizations for summary, waterfall, force, dependence, correlation heatmap, confidence interval, and diagnostics views.
- `summary_bar()` for sorted global FDFI bars with sanitized standard errors, optional group colors, and a returned sorted table.
- `correlation_heatmap()` with Pearson correlations, absolute-correlation hierarchical clustering, reordered feature names, and small-background warnings.
- Visualization tutorial and documentation examples covering `results["phi_X"]`, `results["se_X"]`, per-sample `ueifs_X`, `conf_int()` output, and explainer diagnostics.

### Changed
- Replaced placeholder plot tests with non-interactive Matplotlib `Agg` tests.
- Updated visualization documentation to remove stale "coming soon" language.

## [0.0.6] - 2026-05-17
### Added
- **`zscore` and `ranking` output fields**: `conf_int()` now always returns `zscore` (signed z-statistic `(score − margin) / se`) and `ranking` (integer rank by descending z-score, 1 = most important) for all targets and group modes.
- **`summary()` docstring**: full NumPy-style docstring added, documenting all forwarded `conf_int()` parameters including 0.0.5-introduced `groups` and `multitest_method`.
- **`Crossfitting` enhancements**: new `cv_kwargs` and `y_test` parameters; improved sklearn estimator detection; null-threshold logic in fold aggregation.
- **`FlowMatchingModel` improvements**: `dequantize_noise` parameter for binary data augmentation; `Jacobi_Batch` now uses a simpler sequential loop (one sample at a time via `Jacobi_N`).
- **Case study docs**: EOT FDFI case study notebook (`eot_case_study_sens50`) added to documentation under a new Case Studies section.
- **`docs/user_guide/concepts.rst`**: `conf_int()` return keys documented as a reference table.

### Fixed
- `Explainer` class docstring: corrected `from dfi import` → `from fdfi import`.
- `group_importance()` deprecation version tag corrected from `0.2.0` to `0.0.5`.
- `_format_summary()`: z-score now computed as `(score − margin) / se` (was `score / se`).
- `docs/conf.py` `release` field was stale at `0.0.4`; updated to match package version.
- `Crossfitting` docstring: RST bullet list in parameter description replaced with prose to fix Sphinx rendering error.
- `docs/tutorials/confidence_intervals.ipynb`: repaired two broken JSON cell boundaries.
- `MANIFEST.in`: exclude `docs/case_studies/data` and `docs/case_studies/results` from sdist.

## [0.0.5] - 2026-04-28
### Added
- **Multiple testing correction**: `conf_int()` and `summary()` now support a `multitest_method` parameter (mimicking `statsmodels`) for controlling FDR/FWER. Adjusted p-values are returned as `pvalue_adj`.
- **Unified Group Importance**: `conf_int()` now supports a `groups` argument to compute group-level feature importance with uncertainty, replacing the separate `group_importance()` logic (now deprecated).
  - Accepts groups as a `dict` of index lists, a 1-D label array, or a binary `pandas.DataFrame` indicator matrix (features may belong to multiple groups).
  - Optional null-feature thresholding (`threshold_null=True`) zeros out per-feature UEIFs with negative mean before aggregation.
- **Improved API Consistency**: Renamed `phi_hat` to `score` in `conf_int()` output for better clarity.
- Per-sample UEIFs (`ueifs_X`, `ueifs_Z`) are now stored as instance attributes after calling `OTExplainer`, `EOTExplainer`, and `FlowExplainer`, enabling downstream group aggregation.

## [0.0.4] - 2026-04-01
### Added
- **Crossfitting**: new cross-fitted DFI explainer for valid inference at small sample sizes. Wraps any explainer class (`OTExplainer`, `EOTExplainer`, `FlowExplainer`) and performs K-fold cross-fitting so that the disentanglement map is never evaluated on its own training data.
- Flexible `cv` parameter accepts an `int` (shorthand for `KFold`) or any scikit-learn splitter instance (`StratifiedKFold`, `ShuffleSplit`, `RepeatedKFold`, `GroupKFold`, custom, etc.).
- Optional `y` and `groups` parameters for stratified and group-aware splitters.
- Overlapping test set handling: splitters like `ShuffleSplit` and `RepeatedKFold` that assign samples to multiple test sets are handled by per-sample UEIF averaging.
- Ensemble prediction on new data: `cf(X_new)` averages importance from all fold explainers.
- `Crossfitting` inherits `conf_int()` and `summary()` from the base `Explainer` class.
- `Crossfitting` exported from `fdfi` top-level package.
- 17 new tests covering init, OT/EOT/Flow cross-fitting, all splitter types, conf_int, summary, and ensemble prediction.

## [0.0.3] - 2026-03-19
