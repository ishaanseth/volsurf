"""Block-bootstrap intervals that resample whole days.

The circular block bootstrap follows ``stats.py`` of the author's nifty50-portfolio-construction study;
here the resampled unit is a day of sums, so days with more trades keep their weight.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

BLOCK_DAYS = 5
DRAWS = 10_000
SEED = 20261228


def block_index(n: int, block: int, draws: int, seed: int) -> np.ndarray:
    """Day indices of every resample, shape (draws, n): whole blocks of consecutive days, wrapping."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (draws, -(-n // block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def bootstrap(
    days: np.ndarray,
    stat: Callable[[np.ndarray], np.ndarray],
    *,
    block: int = BLOCK_DAYS,
    draws: int = DRAWS,
    seed: int = SEED,
    level: float = 0.95,
) -> dict[str, float]:
    """Percentile interval of ``stat`` for day-level rows ``days`` (days x columns).

    ``stat`` receives column sums, shape (..., columns), and returns one number per leading index.
    """
    n = len(days)
    if n < 2 * block:
        raise ValueError(f"{n} days are too few for blocks of {block}")
    draws_sum = np.concatenate(
        [days[idx].sum(axis=1) for idx in np.array_split(block_index(n, block, draws, seed), 20)]
    )
    values = stat(draws_sum)
    lo, hi = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return {
        "estimate": float(stat(days.sum(axis=0))),
        "lo": float(lo),
        "hi": float(hi),
        "se": float(values.std(ddof=1)),
        "level": level,
        "days": n,
        "block": block,
    }


def mean_of_days(sums: np.ndarray) -> np.ndarray:
    """Statistic for rows (1, x): the mean of x over days."""
    return sums[..., 1] / sums[..., 0]


def variance(n: np.ndarray, s: np.ndarray, ss: np.ndarray) -> np.ndarray:
    return ss / n - (s / n) ** 2


def log_variance_ratio(sums: np.ndarray) -> np.ndarray:
    """Statistic for rows (n, sum a, sum a^2, sum b, sum b^2): ln(Var a / Var b)."""
    n = sums[..., 0]
    return np.log(variance(n, sums[..., 1], sums[..., 2]) / variance(n, sums[..., 3], sums[..., 4]))


def day_sums(day: np.ndarray, columns: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Unique days and, per day, the count and the sum of each column."""
    u, inv = np.unique(day, return_inverse=True)
    out = [np.bincount(inv).astype(float)] + [np.bincount(inv, weights=c) for c in columns]
    return u, np.column_stack(out)
