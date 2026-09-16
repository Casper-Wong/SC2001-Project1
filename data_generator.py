"""
SC2001 Project 1 - Part (b): input data generation.

Generates arrays of increasing sizes (1,000 ... 10,000,000) filled with
random integers in the range [1, x], where x = MAX_VALUE.
"""

from __future__ import annotations

import random
from typing import Dict, List

# x : the largest integer allowed in a dataset.
MAX_VALUE = 10_000_000

# Sizes used for the "n varies" experiments: 1,000 -> 10,000,000
# (1-2-5 spacing so the points are evenly spread on a log axis).
DEFAULT_SIZES: List[int] = [
    1_000, 2_000, 5_000,
    10_000, 20_000, 50_000,
    100_000, 200_000, 500_000,
    1_000_000, 2_000_000, 5_000_000,
    10_000_000,
]


def generate_dataset(n: int, max_value: int = MAX_VALUE, seed: int | None = None) -> List[int]:
    """
    Return a list of n random integers, each uniformly drawn from [1, max_value].

    Passing a `seed` makes the dataset reproducible, which lets every
    algorithm / every value of S be tested on exactly the same input.
    """
    rng = random.Random(seed)
    return [rng.randint(1, max_value) for _ in range(n)]


def generate_all(sizes: List[int] = DEFAULT_SIZES,
                 max_value: int = MAX_VALUE,
                 seed: int = 2001) -> Dict[int, List[int]]:
    """Generate one dataset for every size in `sizes` (one seed per size)."""
    return {n: generate_dataset(n, max_value, seed + n) for n in sizes}


if __name__ == "__main__":
    for n in (1_000, 10_000):
        d = generate_dataset(n, seed=42)
        print(f"n={n:>8,}  first 10 = {d[:10]}  min={min(d)}  max={max(d):,}")
