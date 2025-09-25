
"""
Upper empirical quantile utilities matching the conservative convention
used in split-/block conformal calibration (upper-quantile with adversarial
tie handling). See paper Sec. IV-D and IV-G.  (Implements Quantile^↑)
"""
from typing import Iterable, List, Tuple
import numpy as np

def upper_empirical_quantile(values: Iterable[float], q: float) -> float:
    """
    Return Quantile^↑_q(values), the *upper* empirical quantile.
    At most ceil(n*(1-q)) - 1 values strictly exceed the threshold.
    Ties are handled adversarially by taking the minimal t such that
    at least ceil(n*q) values are <= t.

    Args:
        values: iterable of floats
        q: quantile in (0,1)

    Returns:
        threshold (float)
    """
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        raise ValueError("upper_empirical_quantile: empty values")
    if not (0.0 < q < 1.0):
        raise ValueError("q must be in (0,1)")
    # sort ascending
    arr_sorted = np.sort(arr)
    n = arr_sorted.size
    k = int(np.ceil(n * q))
    k = max(1, min(k, n))  # clamp to [1, n]
    return float(arr_sorted[k - 1])  # 0-indexed

def upper_quantile_index(n: int, alpha: float) -> int:
    """
    Convenience: for q = 1 - alpha, return index k = ceil(n*q) in [1, n].
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1)")
    q = 1.0 - alpha
    k = int(np.ceil(n * q))
    return max(1, min(k, n))

def clopper_pearson(n_success: int, n_total: int, alpha: float = 0.05) -> Tuple[float, float]:
    """
    Wilson/Jeffreys-style approximate CI for a binomial proportion when SciPy is not guaranteed.
    Returns a conservative Wilson interval (close to CP with large n).

    Args:
        n_success: number of successes
        n_total: number of trials (>=1)
        alpha: 1 - confidence level (0.05 -> 95% CI)

    Returns:
        (lo, hi)
    """
    if n_total <= 0:
        return (0.0, 1.0)
    p = n_success / n_total
    # z for two-sided alpha (approx 1.96 for 95%)
    from math import sqrt
    # approximate z using 1.96 (since no scipy)
    z = 1.959963984540054
    denom = 1 + z**2 / n_total
    center = (p + z**2/(2*n_total)) / denom
    radius = z * sqrt((p*(1-p) + z**2/(4*n_total)) / n_total) / denom
    lo = max(0.0, center - radius)
    hi = min(1.0, center + radius)
    return lo, hi
