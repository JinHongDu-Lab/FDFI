"""Shared input checks. Keep pandas optional for array-only callers."""

from numbers import Integral, Real

import numpy as np


def integer(value, name, minimum=1, maximum=None):
    valid = isinstance(value, Integral) and not isinstance(value, bool)
    if not valid or value < minimum or (maximum is not None and value > maximum):
        bounds = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        raise ValueError(f"{name} must be an integer {bounds}, got {value!r}")


def real(value, name, minimum=None, *, positive=False):
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")


def probability(value, name):
    real(value, name)
    if not 0 < value < 1:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {value!r}")


def probabilities(values, message):
    """Clip to [0, 1] values that leave it by rounding only, such as a weighted
    average of probabilities; larger excesses raise ``message``."""
    if not ((values < 0) | (values > 1)).any():
        return values
    if ((values < -1e-6) | (values > 1 + 1e-6)).any():
        raise ValueError(message)
    return np.clip(values, 0, 1)


def boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean, got {value!r}")


def choice(value, name, options):
    if not isinstance(value, str) or value not in options:
        raise ValueError(f"{name} must be one of {options}, got {value!r}")


def numeric(values, name, *, finite=True):
    """Keep native numeric dtypes, including NumPy float32 and bool indicators.

    With ``finite=False``, NaN and infinite values are allowed (for plots).
    """
    try:
        arr = np.asarray(values)
        if arr.dtype.kind == "O" and hasattr(values, "to_numpy"):
            # Nullable pandas numerics and mixed boolean/numeric columns.
            from pandas.api.types import is_numeric_dtype

            dtypes = values.dtypes if arr.ndim == 2 else [values.dtype]
            if all(is_numeric_dtype(dt) and dt.kind != "c" for dt in dtypes):
                arr = values.to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric array") from exc
    if arr.dtype.kind not in "biuf":
        raise ValueError(
            f"{name} must contain real numeric values, got dtype {arr.dtype}"
        )
    if finite and not np.isfinite(arr).all():
        raise ValueError(
            f"{name} contains NaN or infinite values. Supply finite values."
        )
    # Reversed frames can expose negative strides, which PyTorch rejects.
    # Preserve the logical row order when a fresh evaluation uses such a view.
    return arr.copy() if any(stride < 0 for stride in arr.strides) else arr


def _missing_label(label):
    # Tuple labels may be keys of a pandas MultiIndex.
    if isinstance(label, tuple):
        return any(_missing_label(part) for part in label)
    if label is None:
        return True
    try:
        return bool(label != label)  # NaN and NaT
    except (TypeError, ValueError):
        return True  # pandas.NA has no boolean value


def columns(data, name="X"):
    if not hasattr(data, "columns"):
        return None
    if not data.columns.is_unique:
        raise ValueError(f"{name} has duplicate columns. Use unique feature names.")
    if any(_missing_label(label) for label in data.columns):
        raise ValueError(f"{name} has missing column names. Supply a name for each column.")
    return tuple(data.columns)


def matrix(data, name, *, width=None, min_rows=1):
    a = numeric(data, name)
    if a.ndim != 2 or a.shape[0] < min_rows or a.shape[1] < 1:
        raise ValueError(
            f"{name} must be a 2D matrix with at least {min_rows} row(s) "
            f"and 1 feature, got shape {a.shape}"
        )
    if width is not None and a.shape[1] != width:
        raise ValueError(
            f"{name} must contain {width} features to match the background data, "
            f"but received {a.shape[1]} features."
        )
    return a


def check_columns(actual, expected, name="X"):
    if actual is not None and expected is not None and actual != expected:
        raise ValueError(
            f"{name} columns must match the expected names and order. "
            f"Expected {expected!r}, got {actual!r}."
        )


def check_index(data, values, name):
    if hasattr(data, "columns") and hasattr(values, "iloc"):
        if not data.index.equals(values.index):
            raise ValueError(f"{name} index must match the rows of X in the same order")


def response(y, X, n, binary=False):
    if y is None:
        return None
    a = numeric(y, "y")
    if a.shape != (n,):
        raise ValueError(
            f"y must have shape ({n},), one value per row of X, got {a.shape}"
        )
    check_index(X, y, "y")
    if binary and not np.isin(a, [0, 1]).all():
        raise ValueError("y must contain binary labels 0 or 1 for this loss")
    return a


def named_matrix(values, names):
    if names is None:
        return values
    import pandas as pd

    return pd.DataFrame(values, columns=list(names))


def sampling(nsamples, sampling_method, *, flow=False):
    integer(nsamples, "nsamples")
    options = ("resample", "permutation", "normal")
    choice(
        sampling_method, "sampling_method", options + ("condperm",) if flow else options
    )


def solver(method, rtol, atol, prefix=""):
    if not isinstance(method, str) or not method.strip():
        raise ValueError(
            f"{prefix}method must be a nonempty solver name, got {method!r}"
        )
    for value, name in [(rtol, "rtol"), (atol, "atol")]:
        real(value, prefix + name, minimum=0)
    if rtol == atol == 0:
        raise ValueError(f"{prefix}rtol and {prefix}atol cannot both be zero")


def labels(names, size):
    if names is None:
        return None
    if isinstance(names, (str, bytes)) or not hasattr(names, "__iter__"):
        raise ValueError("feature_names must be a sequence of labels")
    result = tuple(names)
    if len(result) != size:
        raise ValueError(
            f"feature_names must have one entry per feature or unit ({size}), "
            f"got {len(result)}"
        )
    try:
        unique_count = len(set(result))
    except TypeError as exc:
        raise ValueError("feature_names must contain hashable labels") from exc
    if unique_count != len(result):
        raise ValueError("feature_names must be unique. Remove duplicate labels.")
    if any(_missing_label(label) for label in result):
        raise ValueError("feature_names cannot contain missing labels")
    return result
