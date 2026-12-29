"""Measure alternating pairs of fresh SurfNet CPU processes on one registered case."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

MODES = ("reference", "fast", "compact", "sparse")
# Measure this worker after correct.py returns, before Python teardown. A parent's
# RUSAGE_CHILDREN is cumulative and can also reflect a larger compiler process.
WORKER = """
import os, resource, runpy, sys
record, script = sys.argv[1:3]
del sys.argv[:2]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
r = resource.getrusage(resource.RUSAGE_SELF)
with open(record, "x", encoding="ascii") as fp:
    print(r.ru_maxrss, r.ru_utime, r.ru_stime, file=fp)
"""


def check(condition, message):
    if not condition:
        raise ValueError(message)


def measure(root, mode, args, env):
    """Time one launch. Report validation, comparisons and progress printing are outside."""
    run = root / mode
    stats = root / (mode + ".usage")
    log = root / (mode + ".log")
    cmd = [
        sys.executable, "-B", "-c", WORKER, str(stats), str(args.repo / "correct.py"),
        "--mode", mode, "--threads", str(args.threads), "--data", str(args.data),
        "--weights", str(args.weights), "--out", str(run),
    ]
    with log.open("xb") as fp:
        start = time.perf_counter_ns()
        process = subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, env=env)
        wall = (time.perf_counter_ns() - start) / 1e9
    check(process.returncode == 0, f"{mode} exited with {process.returncode}. See {log}")
    rss, user, system = stats.read_text(encoding="ascii").split()
    rss, cpu = int(rss), float(user) + float(system)
    check(rss > 0 and math.isfinite(cpu) and cpu >= 0, "Invalid process usage record")
    secs, identity = read_report(run, mode, args.threads, wall)
    return dict(mode=mode, wall_s=wall, solver_s=secs, cpu_s=cpu, peak_rss_kib=rss), identity


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read_report(run, mode, threads, wall):
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    check(report["mode"] == mode and type(report["cpu_threads"]) is int
          and report["cpu_threads"] == threads, "Unexpected mode or thread count")
    secs = report["seconds"]
    check(type(secs) in (float, int) and 0 < secs <= wall, "Invalid correction time")
    for key in ("torch", "numpy"):
        check(isinstance(report[key], str) and report[key].strip(), f"Missing {key} version")
    for key in ("checked_anchors", "solve"):
        check(type(report[key]) is int and report[key] > 0, f"Invalid {key} count")
    for key in ("targeted", "kept"):
        check(type(report[key]) is int and 0 <= report[key] <= report["solve"],
              f"Invalid {key} count")
    if mode in ("compact", "sparse"):
        check(type(report["packed"]) is int and report["packed"] > 0
              and type(report["fallback"]) is int and report["fallback"] == 0,
              "Expected compact packing without fallback")
    else:
        check(report["packed"] is None and report["fallback"] is None, "Unexpected packer counts")
    if mode == "sparse":
        check(type(report["last_sparse_bytes"]) is int and report["last_sparse_bytes"] > 0,
              "Missing sparse dispatch")
    else:
        check(report["last_sparse_bytes"] is None, "Unexpected sparse dispatch")
    for key, names in (("input_hashes", {"P", "V", "K", "S", "ct", "model"}),
                       ("output_hashes", {"P_out", "move", "spread"})):
        hashes = report[key]
        check(isinstance(hashes, dict) and set(hashes) == names
              and all(is_digest(h) for h in hashes.values()), f"Invalid {key}")
    blocks = report["blocks"]
    check(isinstance(blocks, list) and all(
        isinstance(row, list) and len(row) == 5 and is_digest(row[4])
        and all(type(n) is int and n >= 0 for n in row[:4]) for row in blocks),
        "Invalid CT block records")
    addresses = [tuple(row[:4]) for row in blocks]
    check(addresses == sorted(set(addresses)) and {a[0] for a in addresses} == {0, 1},
          "Expected unique, sorted CT blocks at both levels")
    check(hashlib.sha256(json.dumps(blocks).encode()).hexdigest() == report["input_hashes"]["ct"],
          "Inconsistent CT block fingerprint")
    # Keep the full identity inside this process. No report strings enter the summary.
    identity = {k: report[k] for k in (
        "input_hashes", "blocks", "output_hashes", "checked_anchors", "solve",
        "targeted", "kept", "torch", "numpy",
    )}
    return secs, identity


def verify_saved(run, identity):
    """Check the common outputs against their own fingerprints after all timed launches."""
    import numpy as np
    import tifffile

    def digest(array):
        return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

    with np.load(run / "maps.npz", allow_pickle=False) as data:
        known, solve = data["known"], data["solve"]
        check(known.dtype == solve.dtype == np.bool_ and known.ndim == 2
              and known.shape == solve.shape and not (known & solve).any(), "Invalid saved masks")
        valid = known | solve
        for key, arr in (("K", known), ("S", solve), ("V", valid)):
            check(digest(arr) == identity["input_hashes"][key], f"Inconsistent {key} mask fingerprint")
        xyz = data["raw_xyz"]
        for key, arr in (("P_out", xyz), ("move", data["move"]), ("spread", data["spread"])):
            shape = valid.shape + ((3,) if key == "P_out" else ())
            check(arr.shape == shape and arr.dtype.kind == "f"
                  and np.isfinite(arr[valid if key == "P_out" else solve]).all(),
                  f"Invalid saved {key} array")
            check(digest(arr) == identity["output_hashes"][key], f"Inconsistent {key} fingerprint")
        for j, name in enumerate("xyz"):
            image = tifffile.imread(run / "surface.tifxyz" / (name + ".tif"))
            check(image.shape == valid.shape and image.dtype == np.float32
                  and np.array_equal(image[valid], xyz[..., j][valid].astype(np.float32))
                  and (image[~valid] == -1).all(), f"Inconsistent {name} TIFF")
    return known, solve, xyz


def verify(args, env, ref, other, log):
    command = [sys.executable, "-B", str(args.repo / "compare.py"), str(ref), str(other)]
    with log.open("xb") as fp:
        process = subprocess.run(command, env=env, stdout=fp, stderr=subprocess.STDOUT)
    check(process.returncode == 0, f"Output mismatch or comparison error. See {log}")


def summarize(args, pairs):
    a, b = args.baseline, args.candidate
    totals = {}
    ratios = {}
    for mode in (a, b):
        rows = [r for pair in pairs for r in pair if r["mode"] == mode]
        totals[mode] = {
            "sum_wall_s": math.fsum(r["wall_s"] for r in rows),
            "sum_solver_s": math.fsum(r["solver_s"] for r in rows),
            "median_peak_rss_kib": statistics.median(r["peak_rss_kib"] for r in rows),
        }
    for key in ("wall_s", "solver_s"):
        per_pair = []
        for pair in pairs:
            times = {r["mode"]: r[key] for r in pair}
            per_pair.append(times[a] / times[b])
        ratios[key] = dict(
            ratio_of_sums=totals[a]["sum_" + key] / totals[b]["sum_" + key],
            median_pair_ratio=statistics.median(per_pair),
            min_pair_ratio=min(per_pair), max_pair_ratio=max(per_pair),
        )
    return dict(schema=1, verified=True, threads=args.threads, baseline=a, candidate=b,
                balanced_order=len(pairs) % 2 == 0, pairs=pairs, totals=totals,
                baseline_over_candidate=ratios)


def benchmark(args):
    check(sys.platform.startswith("linux"), "Linux required for ru_maxrss in KiB")
    check(args.baseline != args.candidate, "Select two different modes")
    check(1 <= args.threads <= 16 and args.pairs >= 1, "Use 1–16 threads and at least one pair")
    check((args.repo / "correct.py").is_file() and (args.repo / "compare.py").is_file(),
          "Use --repo to locate correct.py and compare.py")
    check(args.data.is_dir() and args.weights.is_file(), "Missing input directory or checkpoint")
    check(not args.out.resolve().is_relative_to(args.data), "Choose an output outside the case")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    private = args.out / "private"
    private.mkdir(mode=0o700)
    (private / ".gitignore").write_text("*\n", encoding="ascii")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS=str(args.threads),
               OMP_NUM_THREADS=str(args.threads), PYTHONHASHSEED="0", PYTHONOPTIMIZE="0")
    if args.pairs % 2:
        print("Odd pair count. Starting order will be unbalanced.", file=sys.stderr)
    order = [args.baseline, args.candidate]
    if args.first == "candidate":
        order.reverse()
    pairs = []
    first_report = None
    for i in range(1, args.pairs + 1):
        root = private / f"pair-{i:03d}"
        root.mkdir()
        entries = []
        for mode in order:
            print(f"Pair {i}/{args.pairs} · {mode}", flush=True)
            record, identity = measure(root, mode, args, env)
            if first_report is None:
                first_report = identity
            for key, value in identity.items():
                check(value == first_report[key], f"{mode} differs from first run in {key}")
            entries.append(record)
            print(f"  Wall {record['wall_s']:.3f} s, solver {record['solver_s']:.3f} s, "
                  f"worker peak {record['peak_rss_kib']} KiB", flush=True)
        baseline = root / args.baseline
        verify(args, env, baseline, root / args.candidate, root / "within.log")
        if i > 1:
            verify(args, env, private / "pair-001" / args.baseline, baseline, root / "across.log")
        pairs.append(entries)
        order.reverse()
        print("  Outputs verified", flush=True)
    # compare.py established exact equality within pairs and across baselines.
    # A common stale digest or a shared export error could still pass equality.
    verify_saved(private / "pair-001" / args.baseline, first_report)
    summary = summarize(args, pairs)
    text = json.dumps(summary, allow_nan=False, indent=2) + "\n"
    if not args.keep_runs:
        shutil.rmtree(private)
    # Publish only after every process and comparison succeeded.
    tmp = args.out / ".summary.tmp"
    with tmp.open("x", encoding="ascii") as fp:
        fp.write(text)
    tmp.rename(args.out / "summary.json")
    for key, entry in summary["baseline_over_candidate"].items():
        print(f"{key} · {args.baseline}/{args.candidate} ratio of sums {entry['ratio_of_sums']:.4f}")
    print("Verified summary written to", args.out / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory with correct.py and compare.py")
    for name in ("data", "weights", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", choices=MODES, default="reference")
    parser.add_argument("--candidate", choices=MODES, default="fast")
    parser.add_argument("--first", choices=["baseline", "candidate"], default="baseline")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--keep-runs", action="store_true", help="Retain private outputs after success")
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.data = args.data.resolve()
    args.weights = args.weights.resolve()
    # Do not follow an existing destination symlink.
    args.out = args.out.absolute()
    try:
        benchmark(args)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.exit(1, f"Benchmark failed. {exc}\n")


if __name__ == "__main__":
    main()
