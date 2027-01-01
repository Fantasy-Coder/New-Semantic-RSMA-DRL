"""Shared math utility functions extracted from legacy probe scripts."""
import numpy as np


def sparse(x):
    z = np.sort(x)[::-1]
    th = (z.cumsum() - 1) / np.arange(1, len(x) + 1)
    return np.maximum(x - th[z > th][-1], 0)
