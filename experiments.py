"""
SC2001 Project 1 - Experiment runner  (Parts (b), (c) and (d)).

Usage (from the project folder, in the VS Code terminal):

    python experiments.py verify              # sanity-check the algorithms
    python experiments.py c1  [--S 10]        # (c)(i)   fixed S, vary n
    python experiments.py c2  [--n 1000000]   # (c)(ii)  fixed n, vary S
    python experiments.py c3                  # (c)(iii) find optimal S
    python experiments.py d   [--S 6]         # (d)      hybrid vs original on 10 million
    python experiments.py all                 # run everything in order

Add  --quick  to any command to use smaller sizes (handy while developing).

Every experiment writes a CSV table and a PNG plot into the  results/  folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")                     # write PNG files, no GUI window needed
import matplotlib.pyplot as plt           # noqa: E402

from data_generator import DEFAULT_SIZES, MAX_VALUE, generate_dataset   # noqa: E402
from hybrid_sort import (                                              # noqa: E402
    expected_hybrid,
    expected_merge_sort,
    hybrid_merge_sort,
    merge_sort,
    theoretical_hybrid,
    theoretical_merge_sort,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OPTIMAL_S_FILE = os.path.join(RESULTS_DIR, "optimal_S.json")

SEED = 2001                       # base seed -> reproducible datasets
DEFAULT_S_FOR_C1 = 10             # fixed threshold used in (c)(i)
DEFAULT_N_FOR_C2 = 1_000_000      # fixed input size used in (c)(ii)
S_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32,
            40, 48, 56, 64, 80, 96, 128]
C3_SIZES = [1_000, 10_000, 100_000, 1_000_000]
PART_D_SIZE = 10_000_000


# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #
def _ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _write_csv(name: str, header: Sequence[str], rows: Sequence[Sequence]) -> str:
    _ensure_results_dir()
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def _save_fig(fig, name: str) -> str:
    _ensure_results_dir()
    path = os.path.join(RESULTS_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _timed_hybrid(data: List[int], S: int, repeats: int = 1):
    """Run the hybrid sort `repeats` times on copies of `data`.
    Returns (comparisons, best CPU seconds, best wall seconds)."""
    best_cpu = best_wall = float("inf")
    comps = 0
    for _ in range(repeats):
        arr = data.copy()
        c0, w0 = time.process_time(), time.perf_counter()
        comps = hybrid_merge_sort(arr, S)
        cpu, wall = time.process_time() - c0, time.perf_counter() - w0
        best_cpu, best_wall = min(best_cpu, cpu), min(best_wall, wall)
    return comps, best_cpu, best_wall


def _timed_merge(data: List[int], repeats: int = 1):
    best_cpu = best_wall = float("inf")
    comps = 0
    for _ in range(repeats):
        arr = data.copy()
        c0, w0 = time.process_time(), time.perf_counter()
        comps = merge_sort(arr)
        cpu, wall = time.process_time() - c0, time.perf_counter() - w0
        best_cpu, best_wall = min(best_cpu, cpu), min(best_wall, wall)
    return comps, best_cpu, best_wall


def _load_optimal_S(default: int) -> int:
    """Use the S found by experiment (c)(iii) if it has been run, else `default`."""
    if os.path.exists(OPTIMAL_S_FILE):
        with open(OPTIMAL_S_FILE) as f:
            return int(json.load(f)["recommended_S"])
    return default


# --------------------------------------------------------------------------- #
#  verify : correctness check of all three algorithms
# --------------------------------------------------------------------------- #
def run_verify(args) -> None:
    import random

    print("Verifying correctness of insertion / hybrid / original merge sort ...")
    rng = random.Random(123)
    cases = [[], [1], [2, 1], [5, 5, 5], list(range(50)), list(range(50, 0, -1))]
    for _ in range(200):
        n = rng.randint(0, 300)
        cases.append([rng.randint(1, 50) for _ in range(n)])

    for data in cases:
        expected = sorted(data)
        for S in (1, 2, 3, 5, 8, 16, 1000):
            arr = data.copy()
            hybrid_merge_sort(arr, S)
            assert arr == expected, f"hybrid sort failed (S={S}) on {data}"
        arr = data.copy()
        merge_sort(arr)
        assert arr == expected, f"merge sort failed on {data}"

    # Comparison counts must respect the known bounds.
    n = 4096
    data = generate_dataset(n, MAX_VALUE, seed=7)
    arr = data.copy()
    c = merge_sort(arr)
    upper = n * math.log2(n) - n + 1
    assert c <= upper, "merge sort exceeded worst-case comparison bound"
    print(f"  merge sort  n={n}: {c:,} comparisons  (worst-case bound {upper:,.0f})")
    arr = data.copy()
    c = hybrid_merge_sort(arr, 1)
    assert arr == sorted(data)
    print(f"  hybrid S=1  n={n}: {c:,} comparisons  (identical to merge sort: "
          f"{c == merge_sort(data.copy())})")
    print("All checks passed.")


# --------------------------------------------------------------------------- #
#  (c)(i) : S fixed, vary n
# --------------------------------------------------------------------------- #
def run_c1(args) -> None:
    S = args.S if args.S is not None else DEFAULT_S_FOR_C1
    sizes = [n for n in DEFAULT_SIZES if n <= (1_000_000 if args.quick else 10_000_000)]

    print(f"\n=== (c)(i)  S fixed = {S},  n varies {sizes[0]:,} .. {sizes[-1]:,} ===")
    print(f"{'n':>12} {'comparisons':>16} {'avg-case exact':>16} {'simple theory':>16} "
          f"{'cmp/(n log2 n)':>15} {'CPU (s)':>9}")
    rows = []
    for n in sizes:
        data = generate_dataset(n, MAX_VALUE, seed=SEED + n)
        comps, cpu, wall = _timed_hybrid(data, S)
        exact = expected_hybrid(n, S)
        theory = theoretical_hybrid(n, S)
        nlogn = n * math.log2(n)
        rows.append([n, S, comps, round(exact), round(theory), round(nlogn),
                     comps / nlogn, cpu, wall])
        print(f"{n:>12,} {comps:>16,} {exact:>16,.0f} {theory:>16,.0f} "
              f"{comps / nlogn:>15.4f} {cpu:>9.2f}", flush=True)

    csv_path = _write_csv("c1_fixed_S_vary_n.csv",
                          ["n", "S", "comparisons", "expected_avg_case", "simple_theory",
                           "n_log2_n", "ratio_cmp_over_nlogn", "cpu_seconds", "wall_seconds"],
                          rows)

    ns = [r[0] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.loglog(ns, [r[2] for r in rows], "o-", label=f"Empirical (hybrid, S={S})")
    ax1.loglog(ns, [r[3] for r in rows], "x--", label="Average-case recurrence")
    ax1.loglog(ns, [r[4] for r in rows], "s:", label="Simple model: n·log2(n/S) + n(S-1)/4")
    ax1.loglog(ns, [r[5] for r in rows], ":", color="gray", label="n·log2 n")
    ax1.set_xlabel("input size n")
    ax1.set_ylabel("key comparisons")
    ax1.set_title(f"(c)(i) Key comparisons vs n  (S = {S})")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.semilogx(ns, [r[6] for r in rows], "o-")
    ax2.set_xlabel("input size n")
    ax2.set_ylabel("comparisons / (n·log2 n)")
    ax2.set_title("Ratio to n·log2 n  (flat  ⇒  Θ(n log n))")
    ax2.grid(True, which="both", alpha=0.3)
    png_path = _save_fig(fig, "c1_fixed_S_vary_n.png")
    print(f"saved  {csv_path}\nsaved  {png_path}")


# --------------------------------------------------------------------------- #
#  (c)(ii) : n fixed, vary S
# --------------------------------------------------------------------------- #
def run_c2(args) -> None:
    n = args.n if args.n is not None else (100_000 if args.quick else DEFAULT_N_FOR_C2)
    repeats = 3 if n <= 100_000 else 1

    print(f"\n=== (c)(ii)  n fixed = {n:,},  S varies {S_VALUES[0]} .. {S_VALUES[-1]} ===")
    print(f"{'S':>5} {'comparisons':>16} {'avg-case exact':>16} {'simple theory':>16} {'CPU (s)':>9}")
    data = generate_dataset(n, MAX_VALUE, seed=SEED + n)   # same data for every S
    rows = []
    for S in S_VALUES:
        comps, cpu, wall = _timed_hybrid(data, S, repeats)
        exact = expected_hybrid(n, S)
        theory = theoretical_hybrid(n, S)
        rows.append([n, S, comps, round(exact), round(theory), cpu, wall])
        print(f"{S:>5} {comps:>16,} {exact:>16,.0f} {theory:>16,.0f} {cpu:>9.3f}", flush=True)

    csv_path = _write_csv("c2_fixed_n_vary_S.csv",
                          ["n", "S", "comparisons", "expected_avg_case", "simple_theory",
                           "cpu_seconds", "wall_seconds"], rows)

    Ss = [r[1] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(Ss, [r[2] for r in rows], "o-", label="Empirical")
    ax1.plot(Ss, [r[3] for r in rows], "x--", label="Average-case recurrence")
    ax1.plot(Ss, [r[4] for r in rows], "s:", label="Simple model: n·log2(n/S) + n(S-1)/4")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("threshold S")
    ax1.set_ylabel("key comparisons")
    ax1.set_title(f"(c)(ii) Key comparisons vs S  (n = {n:,})")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.plot(Ss, [r[5] for r in rows], "o-", color="tab:red")
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("threshold S")
    ax2.set_ylabel("CPU time (s)")
    ax2.set_title(f"CPU time vs S  (n = {n:,})")
    ax2.grid(True, which="both", alpha=0.3)
    png_path = _save_fig(fig, "c2_fixed_n_vary_S.png")

    best_cmp = min(rows, key=lambda r: r[2])
    best_cpu = min(rows, key=lambda r: r[5])
    print(f"fewest comparisons at S = {best_cmp[1]}   |   fastest CPU time at S = {best_cpu[1]}")
    print(f"saved  {csv_path}\nsaved  {png_path}")


# --------------------------------------------------------------------------- #
#  (c)(iii) : determine the optimal S using several input sizes
# --------------------------------------------------------------------------- #
def run_c3(args) -> None:
    sizes = [n for n in C3_SIZES if n <= (100_000 if args.quick else 1_000_000)]
    print(f"\n=== (c)(iii)  optimal S  using n in {sizes} ===")

    results: Dict[int, List[List]] = {}
    rows = []
    for n in sizes:
        data = generate_dataset(n, MAX_VALUE, seed=SEED + n)
        repeats = 5 if n <= 10_000 else (3 if n <= 100_000 else 1)
        results[n] = []
        print(f"\n  n = {n:,}   (best of {repeats} run(s) per S)")
        print(f"  {'S':>5} {'comparisons':>16} {'cmp/n':>9} {'CPU (s)':>9}")
        for S in S_VALUES:
            comps, cpu, wall = _timed_hybrid(data, S, repeats)
            results[n].append([S, comps, cpu, wall])
            rows.append([n, S, comps, cpu, wall])
            print(f"  {S:>5} {comps:>16,} {comps / n:>9.3f} {cpu:>9.4f}", flush=True)

    csv_path = _write_csv("c3_optimal_S.csv",
                          ["n", "S", "comparisons", "cpu_seconds", "wall_seconds"], rows)

    # ---- pick the best S for each n -------------------------------------
    print(f"\n  {'n':>12} {'S (fewest comparisons)':>24} {'S (fastest CPU)':>18}")
    summary = []
    for n in sizes:
        by_cmp = min(results[n], key=lambda r: r[1])[0]
        by_cpu = min(results[n], key=lambda r: r[2])[0]
        summary.append((n, by_cmp, by_cpu))
        print(f"  {n:>12,} {by_cmp:>24} {by_cpu:>18}")

    # Overall recommendation: the S whose CPU time (normalised to the best
    # time for that n) is smallest on average across all sizes.
    mean_norm_cpu = {}
    for S_idx, S in enumerate(S_VALUES):
        vals = []
        for n in sizes:
            best = min(r[2] for r in results[n])
            vals.append(results[n][S_idx][2] / best)
        mean_norm_cpu[S] = sum(vals) / len(vals)
    recommended_S = min(mean_norm_cpu, key=mean_norm_cpu.get)

    mean_norm_cmp = {}
    for S_idx, S in enumerate(S_VALUES):
        vals = []
        for n in sizes:
            best = min(r[1] for r in results[n])
            vals.append(results[n][S_idx][1] / best)
        mean_norm_cmp[S] = sum(vals) / len(vals)
    recommended_S_cmp = min(mean_norm_cmp, key=mean_norm_cmp.get)

    print(f"\n  Theory: the simple model n·log2(n/S) + n(S-1)/4 is minimised at "
          f"S = 4/ln2 ≈ 5.8; the exact average-case recurrence shows the count is\n"
          f"  almost flat for S <= 8 (insertion sort on <= 8 keys costs about the same\n"
          f"  as merging them) and then grows linearly in S.  Note the 'staircase':\n"
          f"  sub-array sizes are n/2^k, so many S values give identical counts.")
    print(f"  Empirical: fewest comparisons overall at S = {recommended_S_cmp}, "
          f"fastest CPU time overall at S = {recommended_S}.")
    print(f"  >>> Recommended S (best CPU time) = {recommended_S}")

    _ensure_results_dir()
    with open(OPTIMAL_S_FILE, "w") as f:
        json.dump({"recommended_S": recommended_S,
                   "recommended_S_by_comparisons": recommended_S_cmp,
                   "per_size": [{"n": n, "S_fewest_comparisons": a, "S_fastest_cpu": b}
                                for n, a, b in summary]}, f, indent=2)

    # ---- plots ----------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for n in sizes:
        ax1.plot(S_VALUES, [r[1] / n for r in results[n]], "o-", label=f"n = {n:,}")
        best = min(r[2] for r in results[n])
        ax2.plot(S_VALUES, [r[2] / best for r in results[n]], "o-", label=f"n = {n:,}")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("threshold S")
    ax1.set_ylabel("key comparisons / n")
    ax1.set_title("(c)(iii) Comparisons per element vs S")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("threshold S")
    ax2.set_ylabel("CPU time / best CPU time for that n")
    ax2.set_title(f"Relative CPU time vs S  (recommended S = {recommended_S})")
    ax2.axvline(recommended_S, color="k", linestyle="--", alpha=0.5)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()
    png_path = _save_fig(fig, "c3_optimal_S.png")
    print(f"saved  {csv_path}\nsaved  {png_path}\nsaved  {OPTIMAL_S_FILE}")


# --------------------------------------------------------------------------- #
#  (d) : hybrid (optimal S) vs original merge sort on 10 million integers
# --------------------------------------------------------------------------- #
def run_d(args) -> None:
    n = 1_000_000 if args.quick else PART_D_SIZE
    S = args.S if args.S is not None else _load_optimal_S(default=DEFAULT_S_FOR_C1)

    print(f"\n=== (d)  hybrid (S = {S}) vs original merge sort,  n = {n:,} ===")
    print("generating data ...", flush=True)
    data = generate_dataset(n, MAX_VALUE, seed=SEED + n)

    print("running original merge sort ...", flush=True)
    m_comps, m_cpu, m_wall = _timed_merge(data)
    print(f"  done: {m_comps:,} comparisons, CPU {m_cpu:.2f}s", flush=True)

    print(f"running hybrid merge sort (S = {S}) ...", flush=True)
    h_comps, h_cpu, h_wall = _timed_hybrid(data, S)
    print(f"  done: {h_comps:,} comparisons, CPU {h_cpu:.2f}s", flush=True)

    rows = [["original merge sort", n, "-", m_comps, round(expected_merge_sort(n)),
             round(theoretical_merge_sort(n)), m_cpu, m_wall],
            [f"hybrid (S={S})", n, S, h_comps, round(expected_hybrid(n, S)),
             round(theoretical_hybrid(n, S)), h_cpu, h_wall]]
    csv_path = _write_csv("d_hybrid_vs_mergesort.csv",
                          ["algorithm", "n", "S", "comparisons", "expected_avg_case",
                           "simple_theory", "cpu_seconds", "wall_seconds"], rows)

    print(f"\n  {'algorithm':<22} {'comparisons':>16} {'avg-case exact':>16} "
          f"{'simple theory':>16} {'CPU (s)':>9} {'wall (s)':>9}")
    for r in rows:
        print(f"  {r[0]:<22} {r[3]:>16,} {r[4]:>16,} {r[5]:>16,} {r[6]:>9.2f} {r[7]:>9.2f}")
    cmp_pct = (h_comps / m_comps - 1) * 100
    cpu_pct = (h_cpu / m_cpu - 1) * 100
    print(f"\n  comparisons: hybrid / original = {h_comps / m_comps:.4f}   "
          f"(hybrid does {abs(cmp_pct):.2f}% {'more' if cmp_pct > 0 else 'fewer'} comparisons)")
    print(f"  CPU time   : hybrid / original = {h_cpu / m_cpu:.4f}   "
          f"(hybrid is {abs(cpu_pct):.2f}% {'slower' if cpu_pct > 0 else 'faster'})")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = ["Original\nmerge sort", f"Hybrid\n(S = {S})"]
    ax1.bar(labels, [m_comps, h_comps], color=["tab:blue", "tab:orange"])
    ax1.set_ylabel("key comparisons")
    ax1.set_title(f"(d) Key comparisons, n = {n:,}")
    for i, v in enumerate([m_comps, h_comps]):
        ax1.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax2.bar(labels, [m_cpu, h_cpu], color=["tab:blue", "tab:orange"])
    ax2.set_ylabel("CPU time (s)")
    ax2.set_title(f"(d) CPU time, n = {n:,}")
    for i, v in enumerate([m_cpu, h_cpu]):
        ax2.text(i, v, f"{v:.2f}s", ha="center", va="bottom", fontsize=8)
    png_path = _save_fig(fig, "d_hybrid_vs_mergesort.png")
    print(f"saved  {csv_path}\nsaved  {png_path}")


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="SC2001 Project 1 experiments")
    p.add_argument("part", choices=["verify", "c1", "c2", "c3", "d", "all"],
                   help="which experiment to run")
    p.add_argument("--S", type=int, default=None, help="threshold S (c1, d)")
    p.add_argument("--n", type=int, default=None, help="fixed input size (c2)")
    p.add_argument("--quick", action="store_true",
                   help="use smaller inputs so everything finishes quickly")
    args = p.parse_args()

    t0 = time.perf_counter()
    if args.part == "verify":
        run_verify(args)
    elif args.part == "c1":
        run_c1(args)
    elif args.part == "c2":
        run_c2(args)
    elif args.part == "c3":
        run_c3(args)
    elif args.part == "d":
        run_d(args)
    else:
        run_verify(args)
        run_c1(args)
        run_c2(args)
        run_c3(args)
        run_d(args)
    print(f"\ntotal elapsed: {time.perf_counter() - t0:,.1f}s")


if __name__ == "__main__":
    main()
