# Running the CPU adapter

Use a dedicated Python process on x86-64 Linux. The adapter corrects an existing surface patch registered to a local CT volume. You supply your own SurfNet checkout. The generated checks run without a checkpoint or scan. A correction run also needs the base checkpoint and registered input files.

## Set up the environment

Run all commands from this repository's root. The tested toolchain uses Python 3.12, PyTorch 2.8.0+cpu and g++ with C++17 and OpenMP. Native modules build in a temporary directory on each run. Allow execution there or set `TMPDIR` to a suitable directory.

Use a separate, unmodified [RectoLocalScrollSolvers source tree](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) by Mihajlo Nestorović at commit `54435f432b755469c4214105037507f667dd18f9`. Set `UPSTREAM` to the directory containing `surfnet/`. The adapter checks the Python sources against [compatibility.py](compatibility.py). Preserve LF line endings. An installed package with a different revision can cause a source check to fail.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export UPSTREAM=/path/to/RectoLocalScrollSolvers
export PYTHONPATH="$UPSTREAM"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
python -B -m tests
```

Installation may require internet access. Tests and inference use local files only. Run without Python's `-O` flag. Use trusted inputs and a trusted build environment. The accelerated paths temporarily replace functions in the current process. Avoid concurrent calls within one interpreter.

## Inspect a generated input

```bash
python -B -m tests.generate ../format-check
```

The command creates a new directory, checks its metadata and reads all nine generated chunks. It writes about 18 MiB of random noise, a 12 × 12 planar grid, 127 fixed anchors, 16 targets and one invalid cell. This is a file-format demonstration only. The noise at each resolution is independent and has no physical interpretation. See [the generator](tests/inputs.py) for the exact layout.

The test suite checks the registered layout and rejection of missing blocks, bad masks, incorrect coarse registration and out-of-volume sampling. It compares both depth stacks, interpolation and chunk keys, 100 dense belief propagation cases, both 13-channel tensor layouts and 72 sparse cases with upstream calculations. These are single-thread component checks. They do not run the neural network or measure reconstruction quality.

## Prepare a real case

Create a directory with these four entries. Use only inputs you have permission to process.

| Entry | Requirements |
| --- | --- |
| `draft.tifxyz/` | Matching 2D floating-point `x.tif`, `y.tif`, `z.tif` arrays. Prefer uncompressed TIFFs unless you have installed a compatible decoder. Each dimension must be 2–256 cells. Positions are positive XYZ coordinates in level-0 voxels. Encode invalid cells as the full triple `(-1, -1, -1)`. If present, `meta.json` must agree with these units and pitch. |
| `known.png` | Fixed anchors. Each coordinate must be exactly representable in float32. |
| `solve.png` | Cells to correct. Both masks must match the grid, use PNG mode `1` or `L` with values 0, 1 or 255, contain at least one active cell, have no overlap and together cover all valid cells. Nonzero means active. |
| `volume.zarr/` | Local OME-Zarr v2, ZYX uint8, C order, 128³ chunks, zero fill, no filters. Store every required block, including all-zero blocks. For compressed blocks, install `numcodecs` with the appropriate codec. |

The mesh must already have the SurfNet grid spacing. The runner checks each measured step against the nominal 47.46 µm using `abs(47.46 / step_um - 1) <= 0.05`. Every target must touch a complete grid quadrilateral and lie within 40 grid steps of a fixed anchor.

Orient the draft before inference. SurfNet uses the row tangent crossed with the column tangent, pointing toward the scroll axis on the recto side. This runner supplies no axis. Transposing the grid reverses the normal. The input check rejects undefined target normals but cannot tell which side is recto.

Declare one multiscale image in `volume.zarr/.zattrs` with three spatial axes named `z`, `y`, `x` in micrometres. The first two datasets must have the following effective transforms, with scale before translation.

| Directory | Spacing on each axis | Voxel-centre offset on each axis | Array shape |
| --- | ---: | ---: | --- |
| `0/` | 9.362 µm | 0 µm | Full resolution |
| `1/` | 18.724 µm | 4.681 µm | Half of each dimension, rounded up |

Leave room for full depth profiles, including all eight interpolation corners at both levels. Cropping requires consistent coordinates, origins and alignment between levels. The runner performs no registration. It checks declared geometry and detects missing blocks on access. It cannot detect physical gaps encoded as ordinary voxel values. Each sampling request must fit its cache of 64 fine or 42 coarse chunks. The reader rejects oversized requests before loading any chunks for that request. Memory for the model and intermediate tensors is additional.

## Check and correct a registered patch

Obtain the original [SurfNet base checkpoint](https://huggingface.co/nestorvfx/surfnet/tree/main) separately under its applicable terms. The required `surfnet_base.pt` SHA-256 is `eb46929fd0c478637d169e9eaa4ecd5f6e4926e44756787fb07b94dd5900ddb0`.

```bash
CASE=/path/to/registered-case
WEIGHTS=/path/to/surfnet_base.pt
python -B correct.py --data "$CASE" --weights "$WEIGHTS" --check-only
python -B correct.py --data "$CASE" --weights "$WEIGHTS" --threads 5 \
  --mode compact --out ../result-compact
```

The preflight verifies the source revision, weight digest, registration, draft and masks. It skips model loading and CT block reads. Use a fresh output directory outside the input directory for each inference run. The same command accepts any of these modes.

| Mode | CPU implementation |
| --- | --- |
| `reference` | Upstream PyTorch solver and sampler with the same local, exact-stencil volume reader as the other modes. |
| `fast` (default) | Native CT interpolation, chunk planning and dense belief propagation for supported inputs. |
| `compact` | Adds the V26 depth-stack and channels-last input packing path to `fast`. |
| `sparse` | Uses the V31 sparse message kernel with the V26 compact path. Opt in explicitly. |

All modes use FP32, one view and the upstream FAST settings with targeted re-solving and draft retention. The default seed is 21 with four starts and up to eight further starts for targeted re-solving. The adapter accepts 1–16 PyTorch threads. The native message kernels use at most nine. Keep CPU, software, compiler and thread count fixed for exact comparisons. Unsupported tensor cases can fall back to upstream operations. A different machine or numerical library can change results.

## Verify the output

Keep individual run outputs private. They contain CT block addresses, surface grids and metadata copied from your input.

- `surface.tifxyz/` contains the corrected float32 grid. The writer reads it back and verifies the valid mask and fixed anchors.
- `maps.npz` contains `raw_xyz`, `move`, `spread`, `known` and `solve`. Read it with `numpy.load(path, allow_pickle=False)`.
- `report.json` records input and output fingerprints, sampled block digests, counts, versions and timing. The `seconds` field times the solver call, excluding startup, compilation and export. The `packed` and `fallback` fields count packing decisions. In sparse mode `last_sparse_bytes` reports vector capacity for the last native message call. Total process memory includes other allocations.

Run a second mode against the same case and compare the completed outputs. The comparison checks the reported hashes, thread and decision counts, all five arrays, all three decoded coordinate TIFFs and the metadata.

```bash
python -B correct.py --data "$CASE" --weights "$WEIGHTS" --threads 5 \
  --mode reference --out ../result-reference
python -B compare.py ../result-reference ../result-compact
```

Agreement checks numerical consistency. It cannot establish the true sheet position or support a claim about ink or readable text.

## Measure changes from the draft

Run this optional check on a completed result with NumPy, Pillow and tifffile. It needs only the original coordinate TIFFs, both input masks and the output directory.

```bash
python -B geometry.py --data "$CASE" --run ../result-compact
```

The check compares the draft and masks to the saved fingerprints, verifies the saved arrays and decoded output TIFFs, and requires exact agreement at every anchor before and after float32 export. A failed check exits with a nonzero status and no summary. These consistency checks cannot authenticate a run. They assume the 9.362 µm voxel pitch required by `correct.py` and skip metadata, CT and weights.

The JSON output gives counts, medians, linearly interpolated 95th percentiles and maxima. Distances are in µm. Measurements use the unrounded `raw_xyz` map and the original draft at identical grid indices.

- Target displacement is the straight-line 3D distance moved at each solve point, including zeros.
- Edge change is the absolute difference between the two 3D edge lengths. Each horizontal or vertical pair of valid neighbors counts once. Edges crossing from anchors to targets are separate from edges within the target region. Empty groups have count zero and null statistics.

The `target_cells` section checks local distortion. Each complete 2 × 2 cell with at least one target counts once. A missing corner excludes the whole cell. Splitting along each diagonal in turn gives four triangles so the check can catch a change visible under only one split.

- `max_abs_triangle_area_change_um2` summarizes the largest absolute triangle area change per cell, in µm². This is a local maximum, not the change in total surface area.
- `max_normal_turn_deg` summarizes the largest angle per cell between corresponding draft and output triangle normals, in degrees. The same corner ordering is used in each pair. A cell contributes if at least one pair can be compared. `normal_pairs_tested` counts usable pairs and `turn_over_90_cells` counts cells where at least one angle exceeds 90°. A large angle can reflect rotation of an intact patch. This check cannot prove or rule out folds or self-intersections.
- A triangle is treated as degenerate if twice its area in voxel units is at most 10⁻¹² times the larger of one and its longest squared edge length. Such triangles still contribute to area change. Their normals are excluded. The two degeneracy counters each count affected cells once and can overlap.

A group of targets can move together while preserving all its internal edge lengths. Inspect large boundary changes against the CT. Neither small nor large changes establish reconstruction accuracy. The command writes only aggregate JSON to standard output. Review even aggregate values before sharing.

### Locate cells for inspection

If a maximum looks unusual, request a private CSV to find the corresponding grid cells. Run this in the same environment as the aggregate check. Choose a new filename in a private directory outside the repository.

```bash
python -B geometry.py --data "$CASE" --run ../result-compact --cell-csv ../review.csv --top 10
```

By default the command creates no CSV. The optional file contains local grid indices. Keep it with the original data and out of public issues and commits. The JSON on standard output is unchanged. On the supported Linux setup the command creates an owner-only file and uses a hard link to place the complete file at the requested path. Its parent directory must exist and support hard links. An occupied path fails without replacement.

The file lists up to ten cells per metric by default. Choose a positive count with `--top`. The first list ranks by area change, the second by normal rotation, both largest first. Ties use ascending row then column. A cell can appear in both lists. A patch without complete target cells yields a header alone.

- `row` and `column` give the zero-based top-left corner of the 2 × 2 cell in the input grid. Use the input grid to map them to CT voxel coordinates. Check that cell and its neighbors against the original CT.
- `rank` starts at 1 for each metric. Both measurements use the same per-cell maxima as the JSON summary. Different triangles may give the two maxima.
- `draft_degenerate` and `result_degenerate` are 1 when any triangle in the cell meets the corresponding degeneracy criterion. An empty angle means no normal pair could be compared. Such cells qualify for the area list and the optional relative edge list described below.

### Spread inspections across the grid

A group of neighboring cells can occupy most of the list. To inspect more locations, add `--min-cell-distance 2` to the CSV command. Within each list the selected cells then share no grid points, even at their corners.

The option requires `--cell-csv` and a positive integer. Its default of 1 keeps the original ordering. The distance in grid steps is the larger of the absolute row and column differences between two top-left corners. It is measured across gaps too. It does not estimate distance in the CT volume.

The command visits each list in descending order and keeps the first cell. It skips any later cell closer than the requested distance to a retained cell in that list. A distance exactly equal to the minimum is allowed. Selection stops at `--top` or when no candidates remain. This greedy selection can return fewer cells and can omit large changes near stronger ones. Area and rotation are ranked independently. The same cell can still appear in both lists. The aggregate JSON always measures the entire eligible grid.

### Detect relative edge and diagonal changes

Add `--relative-edges` to include a unitless relative length measurement for every complete cell touching at least one target. It compares all four sides and both diagonals. For each pair, the score is the absolute length difference divided by the greater of the original and corrected lengths. When both lengths are zero the score is zero. When just one is zero the score is one. The maximum over the six pairs is used. A value of 0.25 means a length difference of one quarter of the longer length. This symmetric measure cannot distinguish stretching from shortening on its own.

```bash
python -B geometry.py --data "$CASE" --run ../result-compact --relative-edges
python -B geometry.py --data "$CASE" --run ../result-compact --cell-csv ../review-relative.csv --relative-edges --min-cell-distance 2
```

With this flag the JSON adds `target_cells.max_relative_edge_change` with the count, median, 95th percentile and maximum of the per-cell scores. The CSV adds a column of the same name and a third independent list with metric `relative_edge`. The top count, spacing and tie rules apply to that list too. A degenerate cell can still have relative edge changes even when its normal cannot be checked. Without the flag, the existing JSON and CSV formats stay unchanged.

Relative length checks can detect a planar shear that preserves triangle areas and normals, or emphasize large fractional changes in small cells. They also flag expansions and contractions, including small edges near collapse. Treat them as review priorities. They do not measure error against an independent papyrus surface and are not a test of correct layer assignment.

## Implementation and credit

The C++ kernels in `cpu25/kern.cpp`, `cpu25/sample.cpp`, `pack13.cpp` and `sparse.cpp` retain the measured sources and floating-point compiler flags. The release isolates the local volume reader, checks source compatibility, accepts explicit external paths and exposes sparse dispatch as a mode. It omits bundled examples, weight files, reference outputs and automatic downloads. The V25 message kernel mentioned in the sparse source is included as `cpu25/kern.cpp`.

The CPU adaptations follow SurfNet's interpolation, input construction and belief propagation. The upstream MIT notice is preserved in [LICENSE.upstream](LICENSE.upstream). The [project license](LICENSE) covers this project's contributions. Obtain datasets and weights separately under their own terms.

## Compare modes on your own patch

The [paired benchmark](Paired.md) alternates two modes, checks outputs and records end-to-end wall time, solver time, CPU time and peak worker memory. It also includes a small standalone test that runs without upstream sources or data.
