"""Exact finite-float32 split folding for sklearn's in-place affine scaling.

This module does not load or train models.  It turns the predicate

    z = float32(x)
    z -= float64(subtract)  # round back to float32 after this operation
    z /= float64(divide)    # round back to float32 after this operation
    z <= float64(threshold)

into ``x <= raw_cut`` for every *finite float32* x.  Unlike an algebraic
``threshold * divide + subtract``, this preserves both intermediate rounding
and overflow of sklearn's float32 in-place transforms.  Positive finite scales
make the transform monotonic, so an ordered-bit binary search is sufficient.

NaN imputation and feature masks must be applied/mapped by the caller.  The
returned cut is -inf if no finite float32 input satisfies the predicate and
+inf if every finite float32 input does.  Neither sentinel defines a policy
for infinite or NaN inputs; those require the caller's input-validity gate.

Version contract: sklearn 1.6.1 StandardScaler and sklearn 1.8.0 RobustScaler
use the float64 fitted arrays directly, matching the default behavior here.
sklearn 1.8.0 StandardScaler first casts those arrays to the input dtype.  For
that case, pass ``param.astype(np.float32).astype(np.float64)`` for both fitted
arrays.  The caller must obtain this rule from the source model's version.
"""

from __future__ import annotations

import numpy as np


_MIN_FINITE_KEY = np.int64(0x00800000)  # -float32_max
_MAX_FINITE_KEY = np.int64(0xFF7FFFFF)  # +float32_max
_SIGN = np.uint32(0x80000000)


def _ordered_key_to_float32(keys: np.ndarray) -> np.ndarray:
    """Decode increasing IEEE-754 order keys (negative zero precedes zero)."""
    keys = np.asarray(keys, dtype=np.uint32)
    bits = np.where(
        (keys & _SIGN) != 0,
        keys ^ _SIGN,
        np.bitwise_not(keys),
    ).astype(np.uint32, copy=False)
    return bits.view(np.float32)


def transform_float32(x, subtract=0.0, divide=1.0) -> np.ndarray:
    """Reproduce one sklearn float32 subtract/divide pair with float64 params.

    Arrays are explicitly broadcast before the in-place ufuncs.  This avoids
    scalar-promotion differences and preserves the float64 parameter values
    used by sklearn's fitted scaler arrays.
    """
    raw, sub, div = np.broadcast_arrays(
        np.asarray(x, dtype=np.float32),
        np.asarray(subtract, dtype=np.float64),
        np.asarray(divide, dtype=np.float64),
    )
    z = np.array(raw, dtype=np.float32, copy=True)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        np.subtract(z, sub, out=z)
        np.divide(z, div, out=z)
    return z


def fold_float32_splits(thresholds, subtract=0.0, divide=1.0) -> np.ndarray:
    """Return exact raw float32 split cuts for positive affine scaler steps.

    Parameters broadcast like NumPy arrays.  ``thresholds`` may contain
    infinities but cannot contain NaNs.  ``subtract`` must be finite and
    ``divide`` must be finite and strictly positive.  Returned dtype is always
    float32, with the broadcast shape (including a scalar 0-D shape).

    The binary search spans *all finite float32 bit patterns*, not sampled
    training points.  There are at most 32 iterations.  Correctness depends on
    the exact transform order in this module: subtract then divide, with a
    float32 write-back after each operation.  Multiple scalers, non-affine
    preprocessing, and float64 input pipelines require a different contract.
    For scalers that first cast parameters to float32, round both parameters
    to float32 before passing them here (see this module's version note).
    """
    threshold, sub, div = np.broadcast_arrays(
        np.asarray(thresholds, dtype=np.float64),
        np.asarray(subtract, dtype=np.float64),
        np.asarray(divide, dtype=np.float64),
    )
    if np.any(np.isnan(threshold)):
        raise ValueError("NaN split thresholds are not supported")
    if np.any(~np.isfinite(sub)):
        raise ValueError("subtract parameters must be finite")
    if np.any(~np.isfinite(div)) or np.any(div <= 0):
        raise ValueError("divide parameters must be finite and strictly positive")

    # lo is the greatest known satisfying key; hi the least known failing key.
    # The two exterior keys are logical sentinels, never evaluated as inputs.
    lo = np.full(threshold.shape, _MIN_FINITE_KEY - 1, dtype=np.int64)
    hi = np.full(threshold.shape, _MAX_FINITE_KEY + 1, dtype=np.int64)
    for _ in range(32):
        active = (hi - lo) > 1
        if not np.any(active):
            break
        mid = lo + (hi - lo) // 2
        safe_mid = np.clip(mid, _MIN_FINITE_KEY, _MAX_FINITE_KEY)
        x = _ordered_key_to_float32(safe_mid)
        z = transform_float32(x, sub, div)
        # Compare in float64 exactly as a sklearn tree comparing its float32
        # feature input against a saved double-precision threshold.
        satisfies = z.astype(np.float64) <= threshold
        lo = np.where(active & satisfies, mid, lo)
        hi = np.where(active & ~satisfies, mid, hi)

    if np.any((hi - lo) != 1):
        raise RuntimeError("Float32 split search did not converge in 32 steps")
    result = _ordered_key_to_float32(np.clip(lo, _MIN_FINITE_KEY, _MAX_FINITE_KEY))
    result = np.where(lo < _MIN_FINITE_KEY, np.float32(-np.inf), result)
    result = np.where(lo == _MAX_FINITE_KEY, np.float32(np.inf), result)
    return np.asarray(result, dtype=np.float32)


__all__ = ["fold_float32_splits", "transform_float32"]
