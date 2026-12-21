"""
Per-sample loss functions for feature-importance estimation.

DFI/CPI feature importance is defined through a loss ``L(y, ŷ)``.  For the
squared-error loss the importance reduces to the classic difference of L2
residuals; this module generalises that definition to arbitrary regression
and (binary) classification losses.

A loss is any callable ``loss(y_true, y_pred) -> np.ndarray`` that returns the
**per-sample** loss without reduction.  Inputs broadcast with NumPy semantics,
so a loss also accepts ``y_pred`` of shape ``(B, n)`` (Monte-Carlo replicates)
and ``y_true`` of shape ``(1, n)``, returning ``(B, n)``.

Built-in losses can be selected by string key via :func:`resolve_loss`, or a
custom callable (e.g. ``functools.partial(huber, delta=2.0)``) can be supplied
directly.
"""

from typing import Callable, Optional, Union

import numpy as np

from . import _validation as check

LossFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _inputs(y_true, y_pred):
    y = check.numeric(y_true, "y_true")
    p = check.numeric(y_pred, "y_pred")
    if not y.size or not p.size:
        raise ValueError("y_true and y_pred must be nonempty")
    try:
        np.broadcast_shapes(y.shape, p.shape)
    except ValueError as exc:
        raise ValueError(
            f"y_true and y_pred shapes must broadcast, got {y.shape} and {p.shape}"
        ) from exc
    return y, p


def _residual(y, p):
    # Subtract before squaring or taking absolute values. Native integer
    # arithmetic can wrap even when both inputs fit in their original dtype.
    if y.dtype.kind in "biu" and p.dtype.kind in "biu":
        if max(y.itemsize, p.itemsize) == 8:
            # Preserve small differences between large, adjacent 64-bit integers.
            return np.asarray(y.astype(object) - p.astype(object), dtype=float)
        return y.astype(float) - p.astype(float)
    return y - p


def squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Squared-error (L2) loss: ``(y_true - y_pred) ** 2``."""
    y, p = _inputs(y_true, y_pred)
    return _residual(y, p) ** 2


def absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Absolute-error (L1) loss: ``|y_true - y_pred|``."""
    y, p = _inputs(y_true, y_pred)
    return np.abs(_residual(y, p))


def huber(y_true: np.ndarray, y_pred: np.ndarray, delta: float = 1.0) -> np.ndarray:
    """
    Huber loss with threshold ``delta``.

    Quadratic for residuals ``|r| <= delta`` and linear beyond, giving
    robustness to outliers while remaining smooth at the origin.
    """
    check.real(delta, "delta", positive=True)
    r = absolute_error(y_true, y_pred)
    return np.where(r <= delta, 0.5 * r ** 2, delta * (r - 0.5 * delta))


def pinball(y_true: np.ndarray, y_pred: np.ndarray, quantile: float = 0.5) -> np.ndarray:
    """
    Pinball (quantile) loss for the given ``quantile`` in ``(0, 1)``.

    At ``quantile=0.5`` this is half the absolute error.
    """
    check.probability(quantile, "quantile")
    y, p = _inputs(y_true, y_pred)
    r = _residual(y, p)
    return np.maximum(quantile * r, (quantile - 1.0) * r)


def log_loss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Binary cross-entropy (log loss).

    ``y_true`` may be binary labels or soft probability references for
    label-free divergence. ``y_pred`` contains predicted
    probabilities ``P(y = 1)``; probabilities are clipped to
    ``[eps, 1 - eps]`` for numerical stability.
    """
    check.real(eps, "eps", positive=True)
    if eps >= 0.5:
        raise ValueError("eps must be smaller than 0.5")
    y, p = _inputs(y_true, y_pred)
    if ((y < 0) | (y > 1) | (p < 0) | (p > 1)).any():
        raise ValueError("log_loss requires y_true and y_pred in [0, 1]")
    p = np.clip(p, eps, 1.0 - eps)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def brier(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Brier score for binary probabilities: ``(y_true - y_pred) ** 2``.

    Both arguments must lie in [0, 1]. A soft reference is valid for
    label-free divergence. Explainers check observed labels separately.
    """
    y, p = _inputs(y_true, y_pred)
    for name, values in (("y_true", y), ("y_pred", p)):
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"brier requires {name} in [0, 1]")
    return _residual(y, p) ** 2


def zero_one(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    0-1 misclassification loss for binary labels and thresholded scores.

    ``y_pred`` is thresholded at ``threshold`` to obtain a hard label, which is
    compared with ``y_true``; returns ``1.0`` for a mistake and ``0.0``
    otherwise.  Non-differentiable — intended for reporting, not optimisation.
    """
    check.real(threshold, "threshold")
    y, p = _inputs(y_true, y_pred)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("zero_one requires binary y_true labels (0 or 1)")
    pred_label = (p >= threshold).astype(y.dtype)
    return (y != pred_label).astype(float)


_LOSS_REGISTRY: dict = {
    "squared_error": squared_error,
    "l2": squared_error,
    "mse": squared_error,
    "absolute_error": absolute_error,
    "l1": absolute_error,
    "mae": absolute_error,
    "huber": huber,
    "pinball": pinball,
    "quantile": pinball,
    "log_loss": log_loss,
    "cross_entropy": log_loss,
    "bce": log_loss,
    "brier": brier,
    "zero_one": zero_one,
}


def available_losses() -> list:
    """Return the sorted list of built-in loss keys accepted by :func:`resolve_loss`."""
    return sorted(_LOSS_REGISTRY)


def resolve_loss(loss: Optional[Union[str, LossFn]]) -> LossFn:
    """
    Resolve a loss specifier to a callable ``loss(y_true, y_pred) -> ndarray``.

    Parameters
    ----------
    loss : str, callable, or None
        - ``None`` → :func:`squared_error` (the DFI default).
        - ``str`` → a built-in key (see :func:`available_losses`); aliases such
          as ``'l2'``, ``'mse'``, ``'bce'`` are accepted (case-insensitive).
        - ``callable`` → returned unchanged.  Must accept ``(y_true, y_pred)``
          and return the per-sample loss.

    Returns
    -------
    callable
        The resolved per-sample loss function.

    Raises
    ------
    ValueError
        If ``loss`` is an unknown string key.
    """
    if loss is None:
        return squared_error
    if callable(loss):
        return loss
    try:
        return _LOSS_REGISTRY[loss.lower()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"Unknown loss {loss!r}; choose a callable or one of "
            f"{available_losses()}."
        )
