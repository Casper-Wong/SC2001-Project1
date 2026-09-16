"""
SC2001 Project 1 - Sorting algorithms.

This module implements:
    * insertion_sort        - Insertion Sort on a sub-array (used for small sub-arrays)
    * hybrid_merge_sort     - Merge Sort that switches to Insertion Sort once the
                              sub-array size is <= S   (Part (a))
    * merge_sort            - The original (lecture) Merge Sort            (Part (d))

Every function sorts the list IN PLACE and returns the number of
**key comparisons** performed, i.e. the number of times two array
elements were compared with each other.  Index / loop-control
comparisons are NOT counted, only comparisons between keys.
"""

from __future__ import annotations

import sys
from typing import List

# Merge sort recurses log2(n) levels deep only (~24 for n = 10 million),
# but we raise the limit a little to be safe.
sys.setrecursionlimit(max(sys.getrecursionlimit(), 10_000))


# --------------------------------------------------------------------------- #
#  Insertion Sort
# --------------------------------------------------------------------------- #
def insertion_sort(arr: List[int], left: int = 0, right: int | None = None) -> int:
    """
    Sort arr[left..right] (inclusive) in place using Insertion Sort.

    Returns the number of key comparisons performed.
    """
    if right is None:
        right = len(arr) - 1

    comparisons = 0
    for i in range(left + 1, right + 1):
        key = arr[i]
        j = i - 1
        # Shift larger elements one position to the right.
        while j >= left:
            comparisons += 1          # key comparison: arr[j] vs key
            if arr[j] > key:
                arr[j + 1] = arr[j]
                j -= 1
            else:
                break                 # found the insertion point
        arr[j + 1] = key
    return comparisons


# --------------------------------------------------------------------------- #
#  Merge step (shared by both merge-sort variants)
# --------------------------------------------------------------------------- #
def _merge(arr: List[int], left: int, mid: int, right: int, tmp: List[int]) -> int:
    """
    Merge the two sorted runs arr[left..mid] and arr[mid+1..right] in place,
    using `tmp` as scratch space.

    Returns the number of key comparisons performed.
    """
    i, j, k = left, mid + 1, left
    comparisons = 0

    while i <= mid and j <= right:
        comparisons += 1              # key comparison: arr[i] vs arr[j]
        if arr[i] <= arr[j]:          # '<=' keeps the sort stable
            tmp[k] = arr[i]
            i += 1
        else:
            tmp[k] = arr[j]
            j += 1
        k += 1

    # Copy whatever is left over (no comparisons needed here).
    if i <= mid:
        tmp[k : k + (mid - i + 1)] = arr[i : mid + 1]
    elif j <= right:
        tmp[k : k + (right - j + 1)] = arr[j : right + 1]

    # Write the merged run back into arr.
    arr[left : right + 1] = tmp[left : right + 1]
    return comparisons


# --------------------------------------------------------------------------- #
#  (a) Hybrid Merge Sort + Insertion Sort
# --------------------------------------------------------------------------- #
def _hybrid_rec(arr: List[int], left: int, right: int, S: int, tmp: List[int]) -> int:
    size = right - left + 1
    if size <= 1:
        return 0
    if size <= S:
        # Small sub-array -> switch to Insertion Sort.
        return insertion_sort(arr, left, right)

    mid = (left + right) // 2
    comparisons = _hybrid_rec(arr, left, mid, S, tmp)
    comparisons += _hybrid_rec(arr, mid + 1, right, S, tmp)
    comparisons += _merge(arr, left, mid, right, tmp)
    return comparisons


def hybrid_merge_sort(arr: List[int], S: int) -> int:
    """
    Hybrid sort: Merge Sort that switches to Insertion Sort as soon as the
    size of a sub-array in a recursive call is <= S.

    Sorts `arr` in place and returns the number of key comparisons.
    """
    if S < 1:
        raise ValueError("Threshold S must be >= 1")
    n = len(arr)
    if n <= 1:
        return 0
    tmp = [0] * n
    return _hybrid_rec(arr, 0, n - 1, S, tmp)


# --------------------------------------------------------------------------- #
#  (d) Original Merge Sort (as taught in lecture)
# --------------------------------------------------------------------------- #
def _merge_sort_rec(arr: List[int], left: int, right: int, tmp: List[int]) -> int:
    if left >= right:                 # 0 or 1 element -> already sorted
        return 0
    mid = (left + right) // 2
    comparisons = _merge_sort_rec(arr, left, mid, tmp)
    comparisons += _merge_sort_rec(arr, mid + 1, right, tmp)
    comparisons += _merge(arr, left, mid, right, tmp)
    return comparisons


def merge_sort(arr: List[int]) -> int:
    """
    Original Merge Sort: keeps recursing until sub-arrays have size 1.

    Sorts `arr` in place and returns the number of key comparisons.
    """
    n = len(arr)
    if n <= 1:
        return 0
    tmp = [0] * n
    return _merge_sort_rec(arr, 0, n - 1, tmp)


# --------------------------------------------------------------------------- #
#  Theoretical estimates (used for comparison with empirical results)
# --------------------------------------------------------------------------- #
def theoretical_merge_sort(n: int) -> float:
    """
    Expected key comparisons of the original merge sort on random input.

    Each merge of two runs of total length m costs between m/2 and m-1
    comparisons; for random data it is close to m - 2.  Summed over
    the ~log2(n) levels this gives roughly  n*log2(n) - n.
    Upper bound (worst case) is  n*log2(n) - n + 1.
    """
    import math
    if n <= 1:
        return 0.0
    return n * math.log2(n) - n + 1


def theoretical_hybrid(n: int, S: int) -> float:
    """
    Expected key comparisons of the hybrid algorithm on random input.

      * Merge phase   : the recursion stops after about log2(n/S) levels,
                        each level costs about n comparisons
                            ->  n * log2(n / S)
      * Insertion phase: n/S sub-arrays of size S, each costs about
                         S(S-1)/4 comparisons on average
                            ->  (n/S) * S(S-1)/4  =  n(S-1)/4

      Total  ~  n*log2(n/S) + n(S-1)/4
    """
    import math
    if n <= 1:
        return 0.0
    if S >= n:
        return n * (n - 1) / 4
    return n * math.log2(n / S) + n * (S - 1) / 4


# ---- exact average-case recurrence ---------------------------------------- #
def _expected_insertion(m: int) -> float:
    """
    Expected comparisons of insertion sort on m random distinct keys.
    Inserting into i sorted keys costs  i/2 + 1 - 1/(i+1)  on average.
    """
    return sum(i / 2 + 1 - 1 / (i + 1) for i in range(1, m))


def _expected_merge(a: int, b: int) -> float:
    """Expected comparisons to merge two random sorted runs of lengths a and b."""
    return a + b - a / (b + 1) - b / (a + 1)


def expected_hybrid(n: int, S: int) -> float:
    """
    Average-case key comparisons of the hybrid algorithm, computed exactly by
    following the recursion tree the code actually produces:

        T(m) = E[insertion sort on m keys]              if m <= S
        T(m) = T(ceil(m/2)) + T(floor(m/2)) + E[merge]  otherwise

    Only O(log n) distinct sub-array sizes occur, so this is instant.
    """
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def T(m: int) -> float:
        if m <= 1:
            return 0.0
        if m <= S:
            return _expected_insertion(m)
        a = (m + 1) // 2          # left half  = arr[left..mid]
        b = m - a                 # right half = arr[mid+1..right]
        return T(a) + T(b) + _expected_merge(a, b)

    return T(n)


def expected_merge_sort(n: int) -> float:
    """Average-case key comparisons of the original merge sort (S = 1)."""
    return expected_hybrid(n, 1)


if __name__ == "__main__":
    # Tiny self-check
    import random

    data = [random.randint(1, 100) for _ in range(20)]
    a, b, c = data.copy(), data.copy(), data.copy()
    print("input          :", data)
    print("insertion sort :", insertion_sort(a), "comparisons ->", a)
    print("hybrid  (S=4)  :", hybrid_merge_sort(b, 4), "comparisons ->", b)
    print("merge sort     :", merge_sort(c), "comparisons ->", c)
    assert a == b == c == sorted(data)
    print("all sorted correctly")
