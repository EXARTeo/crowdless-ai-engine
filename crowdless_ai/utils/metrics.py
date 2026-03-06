"""
Metric helpers: Gini coefficient, flash-crowd detection, concentration.
"""
import numpy as np


def gini_coefficient(counts: np.ndarray) -> float:
    """
    Gini coefficient of visit distribution across venues.
    Returns 0 (perfect equality) to 1 (maximum inequality).
    """
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    counts = np.sort(counts)
    n = len(counts)
    index = np.arange(1, n + 1)
    return float((2 * (index * counts).sum()) / (n * total) - (n + 1) / n)


def flash_crowd_count(occupancies: np.ndarray, threshold: float = 80.0) -> int:
    """Number of venues whose occupancy exceeds the threshold."""
    return int((occupancies >= threshold).sum())


def top_k_concentration(visit_counts: np.ndarray, k: int = 5) -> float:
    """Fraction of total visits captured by the top-k venues (0.0–1.0)."""
    total = visit_counts.sum()
    if total == 0:
        return 0.0
    top_k = np.sort(visit_counts)[-k:].sum()
    return float(top_k / total)
