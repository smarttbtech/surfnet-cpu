"""Check the two published comparisons or a fresh paired.py summary using the standard library.

From the repository root, run python3 benchmarks/validate_pair.py
Published mode checks pinned observations. Use --summary FILE to check a new run instead.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ALLOWED = ("reference", "fast", "compact", "sparse")
HEADER = {"schema", "verified", "threads", "baseline", "candidate", "balanced_order",
          "pairs", "totals", "baseline_over_candidate"}
FIELDS = {"mode", "wall_s", "solver_s", "cpu_s", "peak_rss_kib"}
# Only the observations, independent of JSON whitespace and aggregate values.
# Thread count, first mode and fingerprints belong to each separate run series.
CASES = {
    "1d862325113ece2484113253aaf99a688e7a67949765e22a4ddb61e0dbbc9117":
        ("PHerc. 139 W057 T0", 5, "reference", "w057-sparse.json"),
    "9d3bb6d8cf014b667adb6acf92cacc8f433332f1710dc6b9b659357c9c99bd2d":
        ("PHerc. 211 small extension", 4, "sparse", "211-small.json"),
}
FILES = tuple(entry[-1] for entry in CASES.values())


def require(condition, label):
    if not condition:
        raise ValueError(f"Check failed for {label}")


def unique_object(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate JSON key")
    return result


def keys(obj, names, label):
    require(type(obj) is dict and obj.keys() == set(names), label)


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def match(record, expected, label):
    keys(record, expected, label)
    for k, v in expected.items():
        require(positive(record[k]) and math.isclose(record[k], v, rel_tol=1e-12), f"{label} {k}")


def validate(doc, *, published=True, expected_file=None):
    keys(doc, HEADER, "summary fields")
    require(type(doc["schema"]) is int and doc["schema"] == 1, "summary schema")
    require(doc["verified"] is True, "verified flag")
    threads = doc["threads"]
    require(type(threads) is int and 1 <= threads <= 16, "thread count")
    a, b = doc["baseline"], doc["candidate"]
    require(a in ALLOWED and b in ALLOWED and a != b, "comparison modes")
    pairs = doc["pairs"]
    require(type(pairs) is list and pairs, "one or more pairs")
    balanced = len(pairs) % 2 == 0
    require(doc["balanced_order"] is balanced, "order balance")
    lines = []
    order = None
    for i, pair in enumerate(pairs, 1):
        require(type(pair) is list and len(pair) == 2, f"pair {i} length")
        for r in pair:
            keys(r, FIELDS, f"pair {i} fields")
        modes = tuple(row["mode"] for row in pair)
        if i == 1:
            require(modes in ((a, b), (b, a)), "initial order")
        else:
            require(modes == order, f"pair {i} order")
        order = modes[::-1]
        for r in pair:
            require(positive(r["wall_s"]) and positive(r["solver_s"])
                    and r["solver_s"] <= r["wall_s"], f"pair {i} times")
            # getrusage may round a short CPU interval down to zero.
            cpu = r["cpu_s"]
            require(type(cpu) in (float, int) and math.isfinite(cpu) and cpu >= 0, f"pair {i} CPU")
            require(type(r["peak_rss_kib"]) is int and r["peak_rss_kib"] > 0, f"pair {i} RSS")
            if published:
                lines.append(f"Pair {i}  {r['mode']:9s}  wall {r['wall_s']:6.3f} s  "
                             f"solver {r['solver_s']:6.3f} s  CPU {cpu:7.3f} s  "
                             f"peak {r['peak_rss_kib']:,} KiB")
    if published:
        require((a, b) == ("reference", "sparse") and len(pairs) == 2, "published setup")
        encoded = json.dumps(pairs, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        key = hashlib.sha256(encoded).hexdigest()
        require(key in CASES, "published observations")
        case, count, initial, filename = CASES[key]
        require(expected_file in (None, filename), "published file identity")
        require(threads == count and pairs[0][0]["mode"] == initial, "published setup")
        lines.insert(0, f"{case} arithmetic checked. {threads} threads, two pairs, one patch.")
    else:
        lines.append(f"Summary arithmetic checked. Threads {threads}. Pairs {len(pairs)}.")
        if not balanced:
            lines.append("Unbalanced starting order. Use an even pair count to balance both orders.")
    indexed = [{r["mode"]: r for r in pair} for pair in pairs]
    # Group by mode because execution order alternates.
    runs = {m: [pair[m] for pair in indexed] for m in (a, b)}
    totals = {}
    keys(doc["totals"], (a, b), "totals")
    for mode, rows in runs.items():
        t = dict(sum_wall_s=math.fsum(r["wall_s"] for r in rows),
                 sum_solver_s=math.fsum(r["solver_s"] for r in rows),
                 median_peak_rss_kib=median(r["peak_rss_kib"] for r in rows))
        match(doc["totals"][mode], t, mode)
        totals[mode] = t
    ratios = doc["baseline_over_candidate"]
    keys(ratios, ("wall_s", "solver_s"), "timing ratios")
    lines.append(f"Totals and ratios, {a} / {b}")
    for k, label in (("wall_s", "Wall"), ("solver_s", "Solver")):
        x, y = (totals[m]["sum_" + k] for m in (a, b))
        p = [pair[a][k] / pair[b][k] for pair in indexed]
        match(ratios[k], dict(ratio_of_sums=x/y, median_pair_ratio=median(p),
                              min_pair_ratio=min(p), max_pair_ratio=max(p)), k)
        lines.append(f"{label:6s}  {x:.3f} s / {y:.3f} s = {x/y:.3f}x  "
                     f"(range {min(p):.3f}x to {max(p):.3f}x, median {median(p):.3f}x)")
    x, y = (math.fsum(r["cpu_s"] for r in runs[m]) for m in (a, b))
    lines.append(f"Summed CPU time         {x:.3f} vs {y:.3f} s")
    x, y = (totals[m]["median_peak_rss_kib"] for m in (a, b))
    lines.append(f"Median worker peak RSS  {x:,} vs {y:,} KiB (candidate change {100*(y/x-1):+.2f}%)")
    return lines


def self_test(doc):
    for fault in ("order", "time", "observation", "total", "RSS", "ratio", "threads"):
        bad = deepcopy(doc)
        row = bad["pairs"][0][0]
        if fault == "order":
            bad["pairs"][1].reverse()
        elif fault == "threads":
            bad["threads"] = 9 - bad["threads"]
        elif fault == "time":
            row["solver_s"] = row["wall_s"] + 1
        elif fault == "observation":
            row["cpu_s"] += 1
        elif fault == "total":
            bad["totals"]["reference"]["sum_wall_s"] += 1
        elif fault == "RSS":
            bad["totals"]["sparse"]["median_peak_rss_kib"] += 1
        else:
            bad["baseline_over_candidate"]["solver_s"]["ratio_of_sums"] += .1
        try:
            validate(bad)
        except ValueError:
            continue
        raise ValueError(f"Self-test missed a change in {fault}")
    print("Self-test passed. All seven altered copies were rejected.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("file", nargs="?", type=Path, help="copy of one published JSON file")
    cli.add_argument("--self-test", action="store_true", help="test the two published cases or a copy")
    cli.add_argument("--summary", type=Path, help="check the arithmetic of a new schema 1 summary")
    args = cli.parse_args()
    if args.summary and (args.file or args.self_test):
        cli.error("--summary cannot be combined with a published file or --self-test")
    try:
        selected = args.summary or args.file
        paths = [selected] if selected else [Path(__file__).with_name(k) for k in FILES]
        for path in paths:
            document = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
            lines = validate(document, published=args.summary is None,
                             expected_file=None if selected else path.name)
            print(*lines, sep="\n")
            if args.self_test:
                self_test(document)
    except OSError:
        cli.exit(1, "Validation failed. Could not read the selected file.\n")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        cli.exit(1, f"Validation failed. {exc}\n")
    if args.summary:
        print("Arithmetic only. The reported verification flag and measurements are unauthenticated.")
    else:
        print("Compare modes within each case. The patch sizes and thread counts differ.")
        print("Shared host, potentially warm caches. The modes differ in several optimizations.")
    print("CPU time sums worker threads. Worker RSS excludes compiler processes.")
    print("This check cannot verify the clock, CT outputs or surface quality.")
