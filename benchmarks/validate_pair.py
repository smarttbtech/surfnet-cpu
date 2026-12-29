"""Recompute the published W057 T0 paired measurements using only Python's standard library.

From the repository root, run python3 benchmarks/validate_pair.py
Add --self-test to run negative checks in memory. An optional path selects a copy of the JSON.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from statistics import median

MODES = ("reference", "sparse")
# Only the four observations, independent of JSON whitespace and aggregate values.
OBSERVATIONS = "1d862325113ece2484113253aaf99a688e7a67949765e22a4ddb61e0dbbc9117"


def require(condition, label):
    if not condition:
        raise ValueError(f"Check failed for {label}")


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def match(record, expected, label):
    require(set(record) == set(expected), label)
    for k, v in expected.items():
        require(positive(record[k]) and math.isclose(record[k], v, rel_tol=1e-12), f"{label} {k}")


def validate(doc):
    require(type(doc["schema"]) is int and doc["schema"] == 1, "summary schema")
    require(doc["verified"] is True and doc["balanced_order"] is True, "reported flags")
    require(type(doc["threads"]) is int and doc["threads"] == 5, "five threads")
    require((doc["baseline"], doc["candidate"]) == MODES, "comparison modes")
    pairs = doc["pairs"]
    require(len(pairs) == 2, "two pairs")
    lines = []
    for i, (pair, order) in enumerate(zip(pairs, (MODES, MODES[::-1])), 1):
        require(tuple(row["mode"] for row in pair) == order, f"pair {i} order")
        for r in pair:
            require(all(positive(r[k]) for k in ("wall_s", "solver_s", "cpu_s"))
                    and r["solver_s"] <= r["wall_s"], f"pair {i} times")
            require(type(r["peak_rss_kib"]) is int and r["peak_rss_kib"] > 0, f"pair {i} RSS")
            lines.append(f"Pair {i}  {r['mode']:9s}  wall {r['wall_s']:6.3f} s  "
                         f"solver {r['solver_s']:6.3f} s  CPU {r['cpu_s']:7.3f} s  "
                         f"peak {r['peak_rss_kib']:,} KiB")
    encoded = json.dumps(pairs, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(hashlib.sha256(encoded).hexdigest() == OBSERVATIONS, "published W057 observations")
    indexed = [{r["mode"]: r for r in pair} for pair in pairs]
    # Compare like modes even though the second pair ran in reverse order.
    runs = {m: [pair[m] for pair in indexed] for m in MODES}
    totals = {}
    require(set(doc["totals"]) == set(MODES), "totals")
    for mode, rows in runs.items():
        t = dict(sum_wall_s=math.fsum(r["wall_s"] for r in rows),
                 sum_solver_s=math.fsum(r["solver_s"] for r in rows),
                 median_peak_rss_kib=median(r["peak_rss_kib"] for r in rows))
        match(doc["totals"][mode], t, mode)
        totals[mode] = t
    ratios = doc["baseline_over_candidate"]
    require(set(ratios) == {"wall_s", "solver_s"}, "timing ratios")
    a, b = MODES
    lines.append("Totals and speedups, reference / sparse")
    for k, label in (("wall_s", "Wall"), ("solver_s", "Solver")):
        x, y = (totals[m]["sum_" + k] for m in MODES)
        p = [pair[a][k] / pair[b][k] for pair in indexed]
        match(ratios[k], dict(ratio_of_sums=x/y, median_pair_ratio=median(p),
                              min_pair_ratio=min(p), max_pair_ratio=max(p)), k)
        lines.append(f"{label:6s}  {x:.3f} s / {y:.3f} s = {x/y:.3f}x  "
                     f"(pairs {p[0]:.3f}x, {p[1]:.3f}x, median {median(p):.3f}x)")
    x, y = (math.fsum(r["cpu_s"] for r in runs[m]) for m in MODES)
    lines.append(f"Summed CPU time         {x:.3f} vs {y:.3f} s")
    x, y = (totals[m]["median_peak_rss_kib"] for m in MODES)
    lines.append(f"Median worker peak RSS  {x:,.0f} vs {y:,.0f} KiB ({100*(1-y/x):.2f}% lower)")
    return lines


def self_test(doc):
    for fault in ("order", "time", "observation", "total", "RSS", "ratio"):
        bad = deepcopy(doc)
        row = bad["pairs"][0][0]
        if fault == "order":
            bad["pairs"][1].reverse()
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
    print("Self-test passed. All six altered copies were rejected.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", nargs="?", type=Path, default=Path(__file__).with_name("w057-sparse.json"))
    cli.add_argument("--self-test", action="store_true")
    args = cli.parse_args()
    try:
        document = json.loads(args.file.read_text(encoding="utf-8"))
        lines = validate(document)
        if args.self_test:
            self_test(document)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        cli.exit(1, f"Validation failed. {exc}\n")
    print("W057 T0 arithmetic checked. Five threads, two pairs, one patch.", *lines, sep="\n")
    print("CPU time sums worker threads. Worker RSS excludes compiler processes.")
    print("Shared host, potentially warm caches. The modes differ in several optimizations.")
    print("This checks the published numbers. It cannot verify the clock, CT outputs or surface quality.")
