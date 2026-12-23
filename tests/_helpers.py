"""Helpers shared by the tests."""

from fdfi.results import ExplanationResults


def conf_int(ueifs, n_folds=1, **kwargs):
    """Inference on an (n, d) array of contributions through the results object."""
    return ExplanationResults.from_contributions(ueifs, n_folds=n_folds).conf_int(**kwargs)
