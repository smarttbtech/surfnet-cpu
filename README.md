# SurfNet CPU

Correct a proposed papyrus surface on a Linux CPU and export the result as a `tifxyz` grid. This independent adapter accelerates two operations in [Mihajlo Nestorović’s SurfNet](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) with C++ and OpenMP. It preserves the model, solver settings and random seed.

**Two papyri, six registered patches.** We measured correction times of **215.62 seconds versus 590.62** on four PHerc. 139 patches and **122.83 versus 292.62** on two PHerc. 211 patches. The saved output fields matched bit for bit in every pair. The benefit is less waiting between a surface proposal and its inspection. The tool does not detect ink.

[Installation and input format](Usage.md) · [Paired benchmark](Paired.md) · [Measured data](benchmarks/) · [Comparison script](compare.py) · [MIT license](LICENSE)

## Verify the numbers first

From this repository’s root, recompute the published summaries with Python 3.12. These two commands need only the standard library. The second runs seven negative checks per case.

```bash
python3 -B benchmarks/report.py
python3 -B benchmarks/validate_pair.py --self-test
```

## Try it without a scan

Use Linux x86-64, Python 3.12 and g++ with OpenMP. From this repository's root, place the pinned upstream sources in a new sibling directory. The tests generate their own inputs and need no model weights.

```bash
git clone https://github.com/nestorvfx/RectoLocalScrollSolvers.git ../surfnet-upstream
git -C ../surfnet-upstream checkout --detach 54435f432b755469c4214105037507f667dd18f9
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export PYTHONPATH="$(cd ../surfnet-upstream && pwd)"
python -B -m tests
```

The generated tests compare the native operators with their PyTorch counterparts. They also exercise the paired runner using a small stand-in for the command. To inspect the input layout, run `python -B -m tests.generate ../format-check`. This creates a small artificial grid and noise volume solely for checking the file format.

## Run on your own patch

Supply a registered mesh, two masks, two aligned OME-Zarr v2 levels and the [base checkpoint](https://huggingface.co/nestorvfx/surfnet). See [Usage.md](Usage.md) for the exact spacing, orientation and file names. The current CLI supports small patches at 9.362 µm per level-zero voxel. Model weights and scan files stay outside this repository.

```bash
export CASE=/path/to/registered-case WEIGHTS=/path/to/surfnet_base.pt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
python -B correct.py --data "$CASE" --weights "$WEIGHTS" --check-only
python -B correct.py --data "$CASE" --weights "$WEIGHTS" --mode fast --out ../fast
python -B correct.py --data "$CASE" --weights "$WEIGHTS" --mode reference --out ../reference
python -B compare.py ../reference ../fast
```

Each output directory must be new. For equivalent runs the comparison reports a match for the maps, decoded coordinate images, metadata and sampled CT blocks. If a required block is missing, the CLI stops. Inspect the result against the original CT before using it downstream.

To see how far one run moved the draft, use `python -B geometry.py --data "$CASE" --run ../fast`. This [local check](Usage.md#measure-changes-from-the-draft) verifies the anchors and reports target displacement, edge length changes, triangle area changes and normal rotations. It cannot measure accuracy without a reference surface. For local inspection, add `--cell-csv ../review.csv --top 10` to locate the largest changes. Use `--min-cell-distance 2` with that file to avoid shared grid points within each list. Add `--relative-edges` for a scale-independent check of all six edge and diagonal lengths of each complete cell. It can reveal a planar shear even when area and normal rotation are unchanged. Keep the file private.

## Where the time went

![Paired CPU times in seconds on all six patches](benchmarks/timings.svg)

| Data | Mode pair | Patches | Threads | Reference | Fast | Ratio |
|---|---|---:|---:|---:|---:|---:|
| PHerc. 139 | Primary | 4 | 5 | 590.62 s | 215.62 s | 2.74× |
| PHerc. 139 | Excluding one restarted pair | 3 | 5 | 363.67 s | 140.53 s | 2.59× |
| PHerc. 211 | Separate transfer | 2 | 4 | 292.62 s | 122.83 s | 2.38× |
| PHerc. 139 | Upstream scheduling control | 1 | 5 | 79.73 s | 33.85 s | 2.36× |

These are ratios of summed correction times on one shared AMD EPYC 9V74 host. The cases overlap across rows. The primary and transfer experiments use a common local reader for the exact trilinear support. The reference uses upstream PyTorch message passing and sampling. Fast mode fuses message passes, reuses their buffers and reads just the voxel neighborhoods needed for each interpolation. A separate control kept the upstream volume scheduler on one primary case.

All 114 paired field checks matched across the six cases. Some fields share values. One interrupted W059 T0 fast run was restarted. Other jobs overlapped some runs. [Individual timings](benchmarks/patches.csv), [overlap and counts](benchmarks/Checks.csv) and [scheduling checks](benchmarks/Stock.csv) show these limitations. The comparison starts with a draft grid and includes targeted re-solving. It excludes model loading, native compilation, draft generation and export.

On W057 T0 we also [timed complete commands](benchmarks/process.csv) from process start through exit, including compilation and export. The means of two runs per mode were 77.98 seconds for reference, 34.34 for fast and 32.32 for compact. Compact mode packs valid depth profiles before network evaluation. These timings used the research driver behind this release. The released CLI takes external inputs and adds validation. Timings are workload-specific and a fresh run on external data will differ.

## Lower memory for the message solver

Optional `--mode sparse` also limits message storage to active cells and encodes runs of equal rounded interpolation weights. In two recorded calls it reduced the large working arrays by 46.82% and 38.24% against the accelerated dense implementation. Median peak worker memory fell from 404.28 to 338.31 MiB and from 259.25 to 245.89 MiB. These are isolated solver calls. Full inference also needs model, volume and tensor storage.

## From process start through export

We also timed the released CLI with the [paired runner](Paired.md) on two patches. Each row totals two fresh processes per mode, reversing their order in the second pair. This includes compilation, model loading, correction, export and shutdown. The runner compared the five saved arrays, three decoded coordinate TIFFs and metadata within and across pairs.

| Case | Targets | Threads | Reference | Sparse | Wall ratio | Median peak worker RSS change |
|---|---:|---:|---:|---:|---:|---:|
| [PHerc. 139 · W057 T0](benchmarks/w057-sparse.json) | 1,600 | 5 | 136.58 s | 51.53 s | 2.65× | −12.87% |
| [PHerc. 211 · small extension](benchmarks/211-small.json) | 400 | 4 | 96.19 s | 54.66 s | 1.76× | −11.74% |

The first case reuses a location from the six-patch study. The small extension is an additional location with 232 targeted re-solves. Different grid sizes, thread counts and solver paths make the ratios specific to each row. Both tests compare the full reference and sparse modes, including the CT and packing changes. Worker RSS excludes compiler processes. The [standalone checker](benchmarks/validate_pair.py) recomputes both comparisons. To check a new [paired run](Paired.md) with the standard library, use `python3 -B benchmarks/validate_pair.py --summary path/to/summary.json`. This checks the arithmetic and run order. It cannot authenticate the original observations.

See the [measurement notes](benchmarks/README.md) for definitions and caveats. The releases retain the C++ kernels measured in these comparisons. Bitwise agreement on these inputs does not establish accuracy on new surfaces, general speedups, or readable text.

## Credit and feedback

The upstream model and original implementation are by Mihajlo Nestorović. See the [upstream MIT notice](LICENSE.upstream). The timing experiments used data from G. Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Obtain and use data and weights under their respective terms. This repository distributes CPU code, tests, documentation and numerical measurements.

For reproducible feedback, include CPU model, software versions, thread count, grid dimensions, mode, elapsed times and whether the comparison passed. Keep scans, weights, output files, coordinates and private metadata out of public issues.
