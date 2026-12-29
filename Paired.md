# Compare two CPU modes on one patch

Run the commands from this repository's root on x86-64 Linux. The benchmark uses a new Python process for each correction. It alternates which mode runs first and verifies every output before publishing a timing summary.

## Test the benchmark without CT data

With Python 3.12, NumPy and tifffile installed, run

```bash
python -B tests/paired.py
```

The test generates tiny arrays, TIFFs and reports in a temporary directory. A stand-in for the correction command exercises the harness using the real [compare.py](compare.py). It checks process isolation, order, peak memory accounting, successful cleanup and deliberate failures. The tests require no SurfNet checkout, model weights, network access or scan. Their timings have no bearing on inference speed.

## Run a paired comparison

Follow [Usage.md](Usage.md) to set up SurfNet, check your inputs and set `PYTHONPATH`, `CASE` and `WEIGHTS`. Choose a fresh output directory outside the input tree. Leave the input files unchanged throughout the run.

```bash
python -B paired.py --data "$CASE" --weights "$WEIGHTS" \
  --baseline reference --candidate fast --pairs 2 --threads 5 \
  --out ../pair-reference-fast
```

Two pairs launch four corrections in the order reference, fast, fast, reference. Select `--first candidate` to reverse the starting order. An even number of pairs balances both orders. A single pair works as a smoke test. An odd pair count sets `balanced_order` to false.

Both options accept `reference`, `fast`, `compact` or `sparse`. Select different modes. Comparing compact with sparse holds the input packing path constant while changing the message kernel.

```bash
python -B paired.py --data "$CASE" --weights "$WEIGHTS" \
  --baseline compact --candidate sparse --pairs 2 --threads 5 \
  --out ../pair-compact-sparse --keep-runs
```

The script uses the adjacent `correct.py` and `compare.py`. Use `--repo DIR` to point both the benchmark and its test at a different trusted checkout. Pin the parent with Linux `taskset` if needed. Workers inherit its CPU affinity. The benchmark sets OpenMP and MKL threads to the requested count, OpenBLAS to one and Python's hash seed to zero. The CLI sets PyTorch threads. Its native message kernel uses up to nine threads.

## What gets checked

- Every report must show the requested mode, thread count, both CT levels and a positive correction time within the measured process duration. Compact and sparse runs must use the packer with zero packing fallbacks. Sparse runs must also record native sparse allocation.
- The runner checks the form of every SHA-256 digest, the sorted CT block list and its combined digest. It rejects invalid integer counts, including counts of targeted or retained cells above the number of solve cells. Input and output fingerprints, block lists, decision counts and reported PyTorch and NumPy versions must agree with the first run.
- Within each pair, `compare.py` compares all five arrays, three decoded coordinate TIFFs, metadata and report fields. Subsequent baselines must also match the first baseline.
- After all timed launches and exact comparisons, the runner uses the first baseline to check for errors shared by every run. It recomputes the fingerprints of the known, solve and valid masks and of all three numerical outputs. It checks the decoded TIFFs against the raw XYZ grid at float32 precision. The correction command remains responsible for reading the original draft, checkpoint and CT chunks. The harness does not independently reread those inputs.
- A failed command, inconsistency or comparison error stops the series with a nonzero exit code. No verified summary is written. Check the local logs and rerun into a new directory after diagnosing the cause. The comparison tests numerical agreement. It cannot verify the ground truth of the surface.

## Check a new summary without a scan

After the first example above, run these commands from the repository root with Python 3.12. They use only the standard library. The second runs the checker tests on generated series and the two published comparisons.

```bash
python3 -B benchmarks/validate_pair.py --summary ../pair-reference-fast/summary.json
python3 -B tests/summary.py
```

The [checker](benchmarks/validate_pair.py) reads only the selected JSON file. It accepts all four modes in distinct pairs, either starting order and any positive pair count. It checks the schema 1 fields, reported verification flag, thread count, alternating order, balance flag and per-run measurements. It recomputes timing sums, median peak worker RSS and all timing ratios. An odd count produces an imbalance notice. A malformed or inconsistent summary exits with a nonzero status.

A successful check establishes internal consistency. It cannot authenticate the recorded measurements or confirm that the original outputs matched. The default command without `--summary` also checks the fingerprints of the two published series. A positional filename selects a copy of one of those published series.

## Read and share the results

`summary.json` contains mode names, thread count, run order, verification status, numerical measurements and aggregates. The outer `pairs` array follows pair order. Each inner array follows execution order. The summary omits paths, identifiers, weights, CT addresses, hashes, masks, coordinates and input metadata. Review it before sharing.

| Field per run | Measurement |
| --- | --- |
| `wall_s` | Elapsed seconds from immediately before launching the Python worker until it exits. Includes the measurement wrapper, imports, validation, native compilation, model loading, correction, export and shutdown. |
| `solver_s` | Seconds inside the CLI's timed solver call, copied from the verified report. |
| `cpu_s` | Worker user plus system CPU seconds through the return of `correct.py`, summed across worker threads. Child processes such as the compiler are excluded. |
| `peak_rss_kib` | Linux high-water mark in KiB from `getrusage(RUSAGE_SELF)` in that worker after the CLI returns, before interpreter shutdown. Includes imported libraries, model and tensors. It excludes other workers and compiler processes. |

For each timing metric in `baseline_over_candidate`, `ratio_of_sums` divides the total baseline seconds by the total candidate seconds. A ratio above one means the candidate took less time. Also inspect the median and range of within-pair ratios and the individual runs. The median peak RSS in `totals` is per mode. Comparison processes and report checks by the harness are outside the timed interval.

There is no warm-up or cache flush. Each worker recompiles the native modules it uses. Files can remain in the operating system cache. Repeated measurements on one patch show runtime variation on that system. They provide no independent evidence about other patches. Record CPU model, software versions, compiler, affinity and competing workloads separately when reporting results.

**Keep the `private/` directory private.** It contains the full command logs and correction outputs, including geometry and source metadata. Successful runs remove it by default. `--keep-runs` preserves it for inspection. Failed runs also retain it for diagnostics. Share only the reviewed summary, never the entire output directory.
