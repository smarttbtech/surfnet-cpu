# SurfNet CPU

**Correct a papyrus surface patch 2.4 to 2.7 times faster on an ordinary CPU, with bit-identical results.**

[SurfNet](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) by Mihajlo Nestorović corrects a proposed surface, for example from GrowPatch, so that it follows the right papyrus sheet. This adapter runs the same model with the same settings and seed, but does the message passing and the CT sampling in C++ with OpenMP. You wait less between proposing a surface and inspecting it, and you do not need a GPU.

| Machine | Data | Patches | Threads | SurfNet on CPU | This adapter | Speedup |
|---|---|---:|---:|---:|---:|---:|
| AMD EPYC 9V74 | PHerc. 139 | 4 | 5 | 590.62 s | 215.62 s | **2.74×** |
| AMD EPYC 9V74 | PHerc. 211 | 2 | 4 | 292.62 s | 122.83 s | **2.38×** |
| Intel Xeon 2.8 GHz | PHerc. 139 | 1 | 2 | 217.91 s | 82.35 s | **2.65×** |
| Intel Xeon 2.8 GHz | PHerc. 211 | 2 | 2 | 678.04 s | 269.59 s | **2.52×** |

Every output field matched bit for bit between the two versions. Both use the same local file reader. The EPYC rows time one correction call per patch and mode. One EPYC pair on PHerc. 139 was restarted; without it the speedup is 2.59×. The Xeon rows time complete commands from start to export, two runs per patch and mode in alternating order. [All measurements and their limits](benchmarks/README.md).

![Paired CPU times in seconds on the six EPYC patches](benchmarks/timings.svg)

## Try it without a scan

You need Linux x86-64, Python 3.12 and g++ with OpenMP. The tests generate their own data and take about a minute.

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

## Correct your own patch

You supply a `tifxyz` surface, two masks marking fixed and open cells, two OME-Zarr levels of the scan and the [SurfNet base checkpoint](https://huggingface.co/nestorvfx/surfnet). [Usage.md](Usage.md) gives the exact format.

```bash
export CASE=/path/to/patch WEIGHTS=/path/to/surfnet_base.pt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
python -B correct.py --data "$CASE" --weights "$WEIGHTS" --check-only
python -B correct.py --data "$CASE" --weights "$WEIGHTS" --out ../corrected
```

The result is a `tifxyz` surface you can open next to the scan. Add `--mode sparse` if memory is tight.

To measure the speedup on your own machine and check that the results are identical:

```bash
python -B paired.py --data "$CASE" --weights "$WEIGHTS" \
  --baseline reference --candidate fast --pairs 2 --threads 5 --out ../speed-check
```

## Limits

- It is as accurate as SurfNet, no more and no less. It does not detect ink.
- It handles small patches of up to 256 × 256 cells from scans at 9.362 µm.
- Speedups depend on patch, thread count and hardware.
- Results are identical on the same machine with the same thread count. A different CPU or thread count can change them slightly, as with SurfNet itself.

## More

[Input format, modes and geometry check](Usage.md) · [Speed comparison](Paired.md) · [Measurements](benchmarks/README.md)

## Credit

Model and original implementation: Mihajlo Nestorović ([MIT notice](LICENSE.upstream)). Scan data: G. Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Data and weights keep their own terms and are not included here. This adapter is [MIT licensed](LICENSE).

Timings from other machines are welcome as an issue. Please include CPU, thread count, patch size and the printed summary. Leave out scans, weights and coordinates.
