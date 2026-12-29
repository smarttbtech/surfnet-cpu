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
