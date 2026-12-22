"""
Explainer classes for DFI.

This subpackage contains the main explainer classes for computing
disentangled feature importance:

- :class:`Explainer` -- shared base class (inference, diagnostics, summaries).
- :class:`OTExplainer` -- Gaussian optimal-transport explainer.
- :class:`EOTExplainer` -- entropic optimal-transport explainer.
- :class:`FlowExplainer` -- normalizing-flow explainer.
"""

from .base import Explainer
from .ot import OTExplainer, DFIExplainer
from .eot import EOTExplainer
from .flow import FlowExplainer

__all__ = [
    "Explainer",
    "OTExplainer",
    "EOTExplainer",
    "FlowExplainer",
    "DFIExplainer",
]
