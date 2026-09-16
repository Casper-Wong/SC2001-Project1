# SC2001 Project 1 – Integration of Merge Sort & Insertion Sort

Hybrid sorting algorithm: Merge Sort that switches to Insertion Sort once a
sub-array has size `<= S`.  Everything is written in plain Python 3; the only
third-party dependency is `matplotlib` (for the plots).

## Project layout

| File | Purpose |
|------|---------|
| `hybrid_sort.py`    | **(a)** `hybrid_merge_sort(arr, S)`, plus `insertion_sort`, the original `merge_sort` **(d)** and the theoretical formulas. All sort in place and **return the number of key comparisons**. |
| `data_generator.py` | **(b)** `generate_dataset(n, x, seed)` – random integers in `[1, x]`, sizes 1,000 … 10,000,000. |
| `experiments.py`    | **(c)** and **(d)** – runs the experiments, prints tables, writes CSV + PNG into `results/`. |
| `test_sorting.py`   | Unit tests (correctness, comparison-count bounds, stability). |
| `results/`          | Created automatically. CSV tables, PNG plots and `optimal_S.json`. |

## Setup in VS Code

1. Open this folder in VS Code (`File ▸ Open Folder…`).
2. Open a terminal (`` Ctrl+` ``) and install matplotlib if needed:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the experiments from the terminal, **or** press `F5` / use
   *Run ▸ Start Debugging* and pick one of the pre-made launch configurations
   (`.vscode/launch.json`).

## Running

```bash
python experiments.py verify          # sanity check the three algorithms
python experiments.py c1 --S 10       # (c)(i)   S fixed, n = 1,000 … 10,000,000
python experiments.py c2 --n 1000000  # (c)(ii)  n fixed, S = 1 … 128
python experiments.py c3              # (c)(iii) find the optimal S (writes results/optimal_S.json)
python experiments.py d               # (d)      hybrid (optimal S) vs original merge sort, n = 10,000,000
python experiments.py all             # everything, in order
```

Add `--quick` to any command to cap sizes at 1,000,000 while developing.
Run `python test_sorting.py` (or `pytest`) for the unit tests.

Pure-Python merge sort on 10 million integers takes on the order of a minute
or two per algorithm, so the full `all` run takes roughly 10–15 minutes.

## What is counted as a key comparison?

Only comparisons **between two array elements**:

* Insertion sort – every `arr[j] > key` test.
* Merge step – every `arr[i] <= arr[j]` test. Copying the leftover tail of a
  run costs no comparisons.

Loop-control and index comparisons are not counted.

## Theoretical analysis (used in the plots)

* **Original merge sort**: at most `n·log2(n) − n + 1` comparisons, i.e. Θ(n log n).
* **Hybrid**: recursion stops after ≈ `log2(n/S)` levels, each costing ≈ `n`
  comparisons in the merge step; then `n/S` blocks of size `S` are insertion
  sorted at ≈ `S(S−1)/4` comparisons each (average case).

  ```
  W(n, S) ≈ n·log2(n/S) + n(S−1)/4
  ```

  * With `S` fixed, `W = Θ(n log n)` – (c)(i) shows `comparisons / (n log2 n)` is flat.
  * With `n` fixed, the merge term falls like `−n·log2 S` while the insertion
    term rises like `n·S/4`. Setting `dW/dS = 0` gives `S = 4/ln 2 ≈ 5.8`, so
    this simple model predicts the **fewest comparisons** around `S ≈ 5–6`.
* **Exact average case** (`hybrid_sort.expected_hybrid`): the plots also show a
  tighter curve obtained by walking the real recursion tree with the known
  average-case costs – merging runs of length `a`, `b` costs
  `a + b − a/(b+1) − b/(a+1)` and inserting into `i` sorted keys costs
  `i/2 + 1 − 1/(i+1)`.  This shows the comparison count is essentially flat for
  `S ≤ 8` and then grows linearly in `S`.  Because sub-array sizes are `n/2^k`,
  the count is a *staircase* in `S`: e.g. `S = 5, 6, 7, 8` all give identical
  results.
* The **fastest CPU time** is usually at a larger `S` (≈ 10–20 in Python)
  because insertion sort has far less per-call overhead than recursive merge
  calls; (c)(iii) measures both and `results/optimal_S.json` records the
  recommendation, which part (d) then uses automatically.

## Configuration knobs

* `data_generator.MAX_VALUE` – the value `x` (largest integer in a dataset), default 10,000,000.
* `experiments.S_VALUES`, `C3_SIZES`, `DEFAULT_S_FOR_C1`, `DEFAULT_N_FOR_C2` – experiment grids.
* `experiments.SEED` – datasets are seeded so every algorithm / every `S` sees identical input.
