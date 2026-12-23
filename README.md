# FDFI - Flow-Disentangled Feature Importance

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/fdfi?label=pypi&color=orange)](https://pypi.org/project/fdfi)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/fdfi?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=BRIGHTGREEN&left_text=downloads)](https://pepy.tech/projects/fdfi)
[![Documentation](https://readthedocs.org/projects/fdfi/badge/?version=latest)](https://fdfi.readthedocs.io/en/latest/)

A Python library for computing feature importance using disentangled methods, inspired by SHAP.

📖 **[Read the documentation](https://fdfi.readthedocs.io/en/latest/)**

Current version: `0.3.0`

## Overview

FDFI (Flow-Disentangled Feature Importance) is a Python module that provides interpretable machine learning explanations through disentangled feature importance methods. This package implements both OT-based DFI and flow-based FDFI methods.

## Features

- 🎯 **Three explainer variants**, all model-agnostic and sharing one API:
  `OTExplainer` (Gaussian OT), `EOTExplainer` (a Gaussian approximation to entropic OT), and `FlowExplainer` (flow matching)
- 🔁 **Cross-fitted inference**: `CrossFitExplainer` fits the model, the transformation and the resampling pool in each fold
- 📊 **Rich Visualizations**: Summary, waterfall, force, and dependence plots
- 🔧 **Easy to Use**: Simple API similar to SHAP
- 🧪 **Statistical Inference**: Confidence intervals and multiple testing correction (FDR/FWER)
- 🚀 **Extensible**: Built with modularity in mind for future enhancements

## Installation

### From PyPI

```bash
pip install fdfi
pip install "fdfi[flow]"
```

### From Source

```bash
git clone https://github.com/jinhongdu-lab/FDFI.git
cd FDFI
pip install -e .
```

### Dependencies

Use `pyproject.toml` extras:

```bash
pip install -e ".[dev]"
pip install -e ".[flow]"
```

## Named inputs and held-out evaluation

The development version accepts numeric pandas DataFrames and a response Series.
Use predictor training rows to fit the model, a background sample to fit the
transformation and evaluation rows to measure importance on unseen observations.
The samples can differ in size. Keeping the reference fixed makes it possible
to compare cohorts. A split alone does not guarantee valid inference.

```python
# After fitting rf on X_train and y_train
from fdfi.explainers import OTExplainer
from fdfi.plots import summary_bar

explainer = OTExplainer(rf.predict, data=X_background, nsamples=20, random_state=0)
results = explainer(X_eval, y=y_eval)
ci = results.conf_int()
print(ci.summary())
print(ci.summary().table.to_csv())
summary_bar(results, show=False)
```

Use unique, nonmissing column names in the same order and matching response
indices. When plotting a result with its evaluation frame, keep the row
labels in the original order.
Arrays are positional. A bound predictor with `feature_names_in_` receives
named frames. For a custom wrapper that needs columns, use a named background
and `model_input="dataframe"`. Other callables receive arrays by default.

The [complete example](examples/held_out.py) creates the data, fits the model
and runs both response-aware and label-free explanations. From the installed
checkout, run `python examples/held_out.py` for OT and EOT, or add `--flow` with
the flow extra installed. See the [input guide](docs/user_guide/named_inputs.rst)
for sampling, validation and group rules.

## Quick Start

```python
import numpy as np
from fdfi.explainers import OTExplainer

# Define your model
def model(X):
    return X.sum(axis=1)

# Create background data
X_background = np.random.randn(100, 10)

# Create an explainer
explainer = OTExplainer(model, data=X_background, nsamples=50)

# Explain test instances
X_test = np.random.randn(10, 10)
results = explainer(X_test)
print(results)
phi_X = results.get_phi_X()
se_X = results.get_se_X()
# With pandas installed: results.summary_frame(sort=True)

# Confidence intervals (post-hoc)
ci = results.conf_int(alpha=0.05, target="X", alternative="two-sided")
lower, upper = ci.get_ci()
pvalues = ci.get_pvalue()

# With multiple testing correction (e.g., FDR control)
ci_fdr = results.conf_int(multitest_method="fdr_bh")
ci_fdr.settings["margin"]           # settings of the inference (here the margin m)
ci_fdr.summary_frame()                   # results as a pandas DataFrame
print(ci_fdr.summary())             # formatted table
ci_fdr.summary().settings           # settings behind the table
ci_fdr.summary().table              # results in the table as a DataFrame
ci_fdr.summary().as_latex()         # also as_text(), as_html()
```

Inference is a method of the results of each call: `results.conf_int()` uses
only the values held by `results`, so it can be called repeatedly with
different settings, and calling the explainer on new data returns new results
without changing earlier ones.

Result objects expose their values through `get_*()` methods, such as
`results.get_phi_Z()`, `results.get_ueifs_X()` (per-sample pseudo outcomes),
`ci.get_score()`, and `ci.get_ranking()`.
Use `summary_frame()` for a pandas table (`results.summary_frame(sort=True)` puts the most
important features first) and `ci.significant()` for significant features or groups.

### Visualization

FDFI includes static Matplotlib plotting helpers for global scores,
per-observation contributions, confidence intervals, diagnostics, and feature correlation.

```python
from fdfi.plots import (
    confidence_interval_plot,
    correlation_heatmap,
    diagnostics_plot,
    summary_bar,
    summary_plot,
)

feature_names = [f"X{i}" for i in range(X_background.shape[1])]

# Background correlation structure
correlation_heatmap(X_background, feature_names, show=False)

# Global scores and standard errors from explainer output
summary_bar(results.get_phi_X(), results.get_se_X(), feature_names, show=False)

# Distribution of per-observation contributions
summary_plot(results.get_ueifs_X(), features=X_test, feature_names=feature_names, show=False)

# Inference and quality checks
confidence_interval_plot(ci, feature_names=feature_names, show=False)
diagnostics_plot(explainer.diagnostics, show=False)  # latent coordinates
```

### Confidence-interval defaults

By default, `conf_int()` uses:

- `margin_method="relative"` with `margin_fraction=0.01`: each unit is tested against `H0: phi <= m`, where `m` is 1% of the total importance (the sum of the estimates of all features). The standard error includes the sampling error of `m`, and the summary table states the null hypothesis and the margin.
- `var_floor_method="auto"`: no variance floor with the relative margin, whose null is away from zero when the total importance is significantly positive (otherwise the mixture floor), and the mixture floor with the other margins (`"fixed"`, or the exploratory `"gap"`, `"mixture"` and `"auto"`).
- `threshold_null=True`: used for group-level inference.

This improves stability for weak effects and avoids ad hoc thresholding in many use cases.
You can still override both methods explicitly if needed.

## EOT Options (Entropic OT)

`EOTExplainer` supports a fixed or adaptive epsilon, three sampling methods,
CPI or SCPI scores, and user-chosen losses:

```python
from fdfi.explainers import EOTExplainer

explainer = EOTExplainer(
    model.predict,
    X_background,
    epsilon=0.1,                 # or auto_epsilon=True to choose epsilon from the data
    n_eta=10,                    # coupling draws for the latent regression
    sampling_method="resample",  # 'resample', 'permutation', or 'normal'
    loss="squared_error",
)
results = explainer(X_test)
```

## Flow-DFI with FlowExplainer

`FlowExplainer` learns a nonlinear map by flow matching. Every explainer computes both averagings of the counterfactual losses, CPI (Conditional Permutation Importance) and SCPI (Sobol-CPI), from the same draws; choose one with `averaging="cpi"` (default) or `"scpi"` in `results.conf_int()` and the getters:

- **CPI**: Half the average per-resample loss difference:
  $\frac12 E_b[L(Y,f(\tilde X_b))-L(Y,f(X))]$.
- **SCPI**: Average counterfactual predictions before applying the loss:
  $L(Y,E_b[f(\tilde X_b)])-L(Y,f(X))$.

This is the normalization and naming used in the FDFI paper. Conventional CPI
without the factor $1/2$ is twice the package's CPI. Under squared-error loss,
an exact disentangling map, and a Bayes predictor, CPI and the infinite-resample
SCPI have the same population target. With the same finite resamples,
$2\,\widehat\phi^{CPI}=\widehat\phi^{SCPI}+\mathrm{Var}_b[f(\tilde X_b)]$.

```python
from fdfi.explainers import FlowExplainer

explainer = FlowExplainer(
    model.predict,
    X_background,
    fit_flow=True,
    num_steps=200,    # flow training steps
    nsamples=50,      # counterfactual samples
    sampling_method='resample',  # 'resample', 'permutation', 'normal', 'condperm'
)

results = explainer(X_test)
# results.get_phi_Z(): Z-space importance
# results.get_phi_X(): same as phi_Z (Z-space methods)

# Confidence intervals, CPI and SCPI
ci = results.conf_int(alpha=0.05, target="Z", alternative="two-sided")
ci_scpi = results.conf_int(alpha=0.05, target="Z", averaging="scpi")
```

### Explainer diagnostics

Disentangled explainers (`OTExplainer`, `EOTExplainer`, and `FlowExplainer`) report two diagnostics with qualitative labels (GOOD / MODERATE / POOR) using consistent `[FDFI][DIAG]` logging:

- **Latent independence (median dCor)** — lower is better (thresholds: <0.10 good, <0.25 moderate).
- **Distribution fidelity (MMD)** — lower is better (thresholds: <0.05 good, <0.15 moderate).

Example log:

```
[FDFI][DIAG] Flow Model Diagnostics
[FDFI][DIAG] Latent independence (median dCor): 0.0421 [GOOD]  → lower is better
[FDFI][DIAG] Distribution fidelity (MMD):       0.0187 [GOOD]  → lower is better
```

Access diagnostics directly:

```python
diag = explainer.diagnostics
print(diag["latent_independence_median"], diag["latent_independence_label"])
print(diag["distribution_fidelity_mmd"], diag["distribution_fidelity_label"])
```

For advanced users, flow models can be trained separately:

```python
from fdfi.models import FlowMatchingModel

# Train flow model externally
flow_model = FlowMatchingModel(X_background, dim=X_background.shape[1])
flow_model.fit(num_steps=500, verbose='final')

# Set pre-trained flow
explainer = FlowExplainer(model.predict, X_background, fit_flow=False)
explainer.set_flow(flow_model)
```

## Project Structure

```
FDFI/
├── fdfi/                  # Main package directory
│   ├── __init__.py       # Package initialization
│   ├── explainers.py     # Explainer classes
│   ├── losses.py         # Loss registry (regression + classification)
│   ├── models.py         # FlowMatchingModel for FlowExplainer
│   ├── plots.py          # Visualization functions
│   └── utils.py          # Utility functions
├── tests/                 # Test suite
├── docs/                  # Documentation & tutorials
│   ├── tutorials/        # Jupyter notebook tutorials
│   └── case_studies/     # Applied analyses: HIV-1 VRC01 neutralization, UCI CTG
├── pyproject.toml        # Package configuration
└── README.md            # This file
```

## Development Status

FDFI is under active research development. The package includes implemented
OT/EOT/Flow explainers, statistical inference helpers, diagnostics, plotting
utilities, tests, and documentation. Some advanced modeling components continue
to evolve as the methodology develops.

## Testing

Run the test suite:

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run tests with coverage
pytest --cov=fdfi --cov-report=html
```

## Documentation

Full documentation is hosted at **[fdfi.readthedocs.io](https://fdfi.readthedocs.io/en/latest/)**,
or build it locally:

```bash
pip install -e ".[docs]"
cd docs && python -m sphinx -b html . _build/html
open _build/html/index.html
```

Tutorial notebooks live in `docs/tutorials/`:
- [Quickstart Tutorial](docs/tutorials/quickstart.ipynb)
- [OT Explainer Tutorial](docs/tutorials/ot_explainer.ipynb)
- [EOT Explainer Tutorial](docs/tutorials/eot_explainer.ipynb)
- [Flow Explainer Tutorial](docs/tutorials/flow_explainer.ipynb)
- [Confidence Intervals](docs/tutorials/confidence_intervals.ipynb)
- [Visualization Tutorial](docs/tutorials/visualization.ipynb)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## References

FDFI is based on:
- Du, J.-H., Roeder, K., & Wasserman, L. (2025). Disentangled Feature Importance. *arXiv preprint arXiv:2507.00260*.
- Chen, X., Guo, Y., & Du, J.-H. (2026). Flow-Disentangled Feature Importance. In *The Thirteenth International Conference on Learning Representations (ICLR)*.

Related work:
- [SHAP](https://github.com/slundberg/shap): A game theoretic approach to explain machine learning models

## Citation

If you use FDFI in your research, please cite:

```bibtex
@software{dfi2026,
  title={FDFI: Python Library for Disentangled Feature Importance},
  author={FDFI Team},
  year={2026},
  url={https://pypi.org/project/fdfi/}
}

@article{du2025disentangled,
  title={Disentangled Feature Importance},
  author={Du, Jin-Hong and Roeder, Kathryn and Wasserman, Larry},
  journal={arXiv preprint arXiv:2507.00260},
  year={2025}
}

@inproceedings{chen2026flow,
  title={Flow-Disentangled Feature Importance},
  author={Chen, Xingshu and Guo, Yifeng and Du, Jin-Hong},
  booktitle={International Conference on Learning Representations},
  volume={2026},
  pages={57346--57388},
  year={2026}
}
```

## Contact

For questions and issues, please use the [GitHub issue tracker](https://github.com/jinhongdu-lab/FDFI/issues).
