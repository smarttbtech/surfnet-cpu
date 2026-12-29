# What the measurements cover

Run `python3 report.py` from this directory. The script checks cohort sizes, paired mismatch counts, run order and the working-array comparisons. The CSV files are numerical records from experiments using the kernels in this repository. Recomputing aggregates from tables is separate from collecting new timings on your own CT data.

- [patches.csv](patches.csv) records A (reference) and B (fast) in the order shown. Wall times are seconds. CPU times sum work across threads. The main and transfer groups use six distinct locations. The two PHerc. 211 locations are on one sheet. The stock comparison repeats W057 T0 with upstream scheduling. Starts include any targeted re-solve. The v25_match column describes an earlier comparison available on the PHerc. 139 locations only.
- [Checks.csv](Checks.csv) gives per-arm counts, the number of distinct digest values and overlap with other timed cases. Measurements on a shared host include contention. [Stock.csv](Stock.csv) counts requested queries and blocks in the scheduling control. Seven unavailable prefetch blocks lay outside the interpolation support, which was checked for 18,814,616 active queries per arm.
- [process.csv](process.csv) records the first complete six-command sequence. A prior sequence stopped in its first compact process after two commands (74.26 s reference and 30.17 s fast). A second stopped in its first reference process during another job. The complete sequence began after that job. Every command uses a new process. Files may stay cached. The compact path ran 36 times per command with zero fallbacks.
- [solver.csv](solver.csv) reports a warm-up pair and six measured pairs on each of two previously studied inputs, with three logical CPUs and alternating order. Times in ns include the Python solver wrapper. V25 denotes the dense fast path and V31 the sparse operator. All three returned fields matched the reference hashes on every solve. A smaller time difference on the refine call is within observed variability.
- [peak.csv](peak.csv) shows a separate fresh-process check, four workers per trace and mode. Each worker builds both kernels, loads one capture and reads Linux VmHWM before and immediately after solving. Values are KiB. The high-water mark includes Python and input tensors. Child compiler processes and the full correction pipeline are outside its scope.

Dense working arrays use 56 × cells × labels + 16 × cells bytes. Sparse sizes sum vector capacities after planning and allocation. This excludes caller-owned arrays, stack variables, transient resizing and allocator overhead. Both captures had 14,400 active cells out of 16,384. Repeated inputs are useful for comparing implementations but provide no independent accuracy evidence.

For a new paired run, use [the CLI](../Usage.md) with identical input, environment and CPU affinity, alternate execution order across cases, record the correction times and run [compare.py](../compare.py). The original CT files and trained weights are not part of this distribution.

## Check on the released adapter

We ran each mode on W057 T0 after separating the adapter from the research driver and adding the input checks. Each mode used the same five logical CPUs, 37 input blocks, 4,800 anchors and 1,600 targets. All five map arrays, three decoded TIFFs, metadata, input hashes, output hashes and block lists matched the reference. The reference itself matched the earlier driver. Both compact and sparse mode used 36 packed calls and zero packing fallbacks. The last sparse pass reserved 10,398,976 bytes for its working vectors.

Correction-only times in run order were 29.41 s fast, 27.43 s sparse, 80.10 s reference and 28.57 s compact. This was a single compatibility check with other processes active. It is excluded from all benchmark ratios.

## Sparse mode on a second papyrus

We also ran the released sparse mode on the two PHerc. 211 cases with four logical CPUs. These are one-sided extensions on one sheet. Each uses 1,600 anchors and 1,600 target locations. The input files encode the original 9.362 µm voxel size and the level-one voxel-centre offset of 4.681 µm. No CT samples were rescaled. The adapter matched all six input fingerprints and the three archived reference output hashes on each case. We compared the unrounded arrays directly with their archived counterparts and the decoded coordinate TIFFs with the float32 export.

| Case | CT blocks | Targeted re-solves, cells | Draft retained, cells | Compact calls | Packing fallbacks |
|---|---:|---:|---:|---:|---:|
| L0 | 22 | 1,344 | 808 | 60 | 0 |
| L1 | 20 | 1,236 | 860 | 60 | 0 |

This tests compatibility on a different input geometry. The large retained counts illustrate a limit of the original solver on long extensions. Exact numerical agreement preserves that limitation. The two locations were already used in the dense timing comparison and are not independent evidence of surface quality.

## Alternating reference and sparse processes

Run this command from the repository root with Python 3.12. It uses only the standard library.

```bash
python3 -B benchmarks/validate_pair.py --self-test
```

The [independent checker](validate_pair.py) validates the four recorded observations in each case, recomputes all aggregates and rejects seven deliberately inconsistent copies per case in memory. It checks the arithmetic of the published examples. To measure your own data or check actual arrays and surfaces, use the [paired runner](../Paired.md) instead.

### PHerc. 139 · W057 T0

The [paired runner](../Paired.md) measured two pairs on W057 T0 using the released CLI. The [machine-readable summary](w057-sparse.json) preserves the order and full precision. The modes ran sequentially, with one fresh process per correction. Both compared equal within each pair. The two reference runs also matched across pairs. All four runs used the same 37 CT blocks.

| Pair and order | Reference wall time | Sparse wall time | Reference / sparse |
|---|---:|---:|---:|
| 1 · reference first | 70.844 s | 26.958 s | 2.628× |
| 2 · sparse first | 65.734 s | 24.570 s | 2.675× |
| Total | 136.578 s | 51.528 s | 2.651× |

Wall time includes starting Python, validation, compilation, loading the model, solving, writing results and shutdown. It excludes later comparisons. The two solver intervals alone totalled 129.371 and 42.397 seconds. Median peak worker RSS was 1,508,898 KiB for reference and 1,314,756 KiB for sparse. These worker measurements include libraries and tensors and exclude child processes such as the compiler.

We used five logical CPUs on a shared AMD EPYC 9V74 host with Python 3.12.16, PyTorch 2.8.0+cpu, NumPy 2.3.5, tifffile 2026.12.12 and g++ 14.2.0. Other tasks could run concurrently. We did not flush caches. Both pairs reuse a single patch. This run measures the combined effect of packing and the sparse kernel. Keep it separate from the six-patch dense comparison and the isolated solver memory measurements.

To repeat this protocol on a registered case, set up the [required inputs](../Usage.md) and choose five logical CPUs available on your machine. The CPU numbers below reproduce the affinity of this run.

```bash
taskset -c 3,4,6,7,8 python -B paired.py --data "$CASE" --weights "$WEIGHTS" \
  --baseline reference --candidate sparse --pairs 2 --threads 5 --out ../pair-reference-sparse
```

### PHerc. 211 · small extension

The [second series](211-small.json) uses another registered patch on PHerc. 211. It extends a 20 × 20 group of 400 anchors by 400 targets. All four runs used eight CT blocks. Each performed a targeted second solve on 232 cells and retained the draft at ten locations. The exported fields matched across modes. We compared the direct CLI outputs before any experimental postprocessing.

| Pair and order | Reference wall time | Sparse wall time | Reference / sparse |
|---|---:|---:|---:|
| 1 · sparse first | 49.484 s | 28.978 s | 1.708× |
| 2 · reference first | 46.704 s | 25.679 s | 1.819× |
| Total | 96.188 s | 54.657 s | 1.760× |

The solver intervals totalled 90.218 and 44.351 seconds, a ratio of 2.034×. The median peak worker RSS fell from 1,459,884 to 1,288,510 KiB. We used the same shared host and software stack as W057 T0, with four logical CPUs. There was no cache flush or dedicated host. Other work could overlap a run.

The two series differ in patch size, number of threads, starting mode and targeted re-solving. Report each ratio separately. Each series has two repeated measurements per mode on one input. These runs check implementation agreement and runtime. They do not measure distance from a correct surface.

```bash
MALLOC_ARENA_MAX=2 taskset -c 3-6 python -B paired.py --data "$CASE" --weights "$WEIGHTS" \
  --baseline reference --candidate sparse --pairs 2 --threads 4 --first candidate --out ../pair-small
```
