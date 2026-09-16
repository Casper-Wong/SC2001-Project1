"""
Unit tests for hybrid_sort.py   (run with:  python -m pytest  or  python test_sorting.py)
"""

import math
import random

from hybrid_sort import hybrid_merge_sort, insertion_sort, merge_sort, theoretical_hybrid


def _random_cases(count=300, max_len=200, seed=0):
    rng = random.Random(seed)
    yield []
    yield [7]
    yield [2, 1]
    yield [3, 3, 3, 3]
    yield list(range(100))            # already sorted
    yield list(range(100, 0, -1))     # reverse sorted
    for _ in range(count):
        yield [rng.randint(1, 30) for _ in range(rng.randint(0, max_len))]


def test_insertion_sort_sorts():
    for data in _random_cases():
        arr = data.copy()
        insertion_sort(arr)
        assert arr == sorted(data)


def test_insertion_sort_comparison_bounds():
    # sorted input: exactly n-1 comparisons; reverse: n(n-1)/2
    n = 50
    arr = list(range(n))
    assert insertion_sort(arr) == n - 1
    arr = list(range(n, 0, -1))
    assert insertion_sort(arr) == n * (n - 1) // 2


def test_hybrid_sorts_for_all_S():
    for data in _random_cases():
        for S in (1, 2, 3, 4, 7, 16, 64, 10_000):
            arr = data.copy()
            hybrid_merge_sort(arr, S)
            assert arr == sorted(data), (S, data)


def test_merge_sort_sorts():
    for data in _random_cases():
        arr = data.copy()
        merge_sort(arr)
        assert arr == sorted(data)


def test_hybrid_S1_equals_merge_sort():
    # With S = 1 the hybrid never uses insertion sort, so the comparison
    # counts must be identical to the original merge sort.
    rng = random.Random(1)
    for _ in range(20):
        data = [rng.randint(1, 1000) for _ in range(rng.randint(1, 500))]
        assert hybrid_merge_sort(data.copy(), 1) == merge_sort(data.copy())


def test_hybrid_large_S_equals_insertion_sort():
    rng = random.Random(2)
    data = [rng.randint(1, 1000) for _ in range(300)]
    assert hybrid_merge_sort(data.copy(), 300) == insertion_sort(data.copy())


def test_merge_sort_worst_case_bound():
    rng = random.Random(3)
    for n in (100, 1000, 4096):
        data = [rng.randint(1, 10**6) for _ in range(n)]
        c = merge_sort(data)
        assert c <= n * math.log2(n) - n + 1 + 1e-9
        assert c >= n * math.log2(n) / 2          # loose lower bound


def test_theory_close_to_empirical():
    rng = random.Random(4)
    n, S = 100_000, 8
    data = [rng.randint(1, 10**7) for _ in range(n)]
    c = hybrid_merge_sort(data, S)
    t = theoretical_hybrid(n, S)
    assert abs(c - t) / t < 0.10                  # within 10 %


def test_stability():
    # Equal keys must keep their original order (we merge with '<=').
    data = [(k, i) for i, k in enumerate([3, 1, 2, 1, 3, 2, 1])]
    arr = data.copy()
    hybrid_merge_sort(arr, 3)
    assert arr == sorted(data, key=lambda t: t[0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("all tests passed")
