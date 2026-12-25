# By Aditeya Natarajan.
"""Statistics used in the report: Wilson intervals and the exact paired McNemar test."""
import numpy as np
from scipy.stats import binomtest


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    c, h = k / n + z * z / (2 * n), z * np.sqrt(k * (n - k) / n ** 3 + z * z / (4 * n * n))
    d = 1 + z * z / n
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def mcnemar(a, b):
    """Paired success flags. Returns (only a succeeded, only b succeeded, two-sided p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    x, y = int((a & ~b).sum()), int((b & ~a).sum())
    return x, y, 1.0 if x + y == 0 else binomtest(x, x + y).pvalue
