"""Measure geometry changes in a completed local correct.py run."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import tifffile

from paired import check, verify_saved

VOXEL_UM = 9.362  # Isotropic level-zero registration required by correct.py.


def read_mask(path, expected):
    with Image.open(path) as image:
        check(image.mode in ("1", "L") and image.size == expected.shape[::-1],
              "Incorrect mask format or dimensions")
        mask = np.array(image)
    check(np.isin(mask, [0, 1, 255]).all() and np.array_equal(mask != 0, expected),
          "Input mask differs from run")


def stats(values, scale=VOXEL_UM):
    if not values.size:
        return dict(count=0, median=None, p95=None, maximum=None)
    scaled = values * scale
    check(np.isfinite(scaled).all(), "Nonfinite measurement")
    median, p95 = np.quantile(scaled, [0.5, 0.95], method="linear")
    return dict(count=int(scaled.size), median=float(median), p95=float(p95),
                maximum=float(scaled.max()))


def review_rows(use, area_um2, turn, bad_before, bad_after, top, min_cell_distance=1, relative=None):
    """Independent rankings. Nonzero visits cells in row-major order, including for ties."""
    rows, cols = np.nonzero(use)
    radius = min_cell_distance - 1
    metrics = [("area", area_um2), ("turn", turn)]
    if relative is not None:
        metrics.append(("relative_edge", relative))
    for name, values in metrics:
        candidates = np.flatnonzero(values >= 0)
        order = np.argsort(-values[candidates], kind="stable")
        blocked = np.zeros(use.shape, dtype=bool)
        rank = 0
        for i in candidates[order]:
            r, c = int(rows[i]), int(cols[i])
            if blocked[r, c]:
                continue
            # A square excludes all smaller Chebyshev distances in this list.
            if radius:
                blocked[max(0, r-radius):r+radius+1, max(0, c-radius):c+radius+1] = True
            rank += 1
            row = (name, rank, r, c, float(area_um2[i]),
                   float(turn[i]) if turn[i] >= 0 else None, int(bad_before[i]), int(bad_after[i]))
            yield row if relative is None else row + (float(relative[i]),)
            if rank >= top:
                break


def write_review(path, rows, *, relative_edges=False):
    """Link the completed private file into place only if the name is unused."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete_on_close=False) as f:
        writer = csv.writer(f, lineterminator="\n")
        header = ("metric", "rank", "row", "column", "max_abs_triangle_area_change_um2",
                  "max_normal_turn_deg", "draft_degenerate", "result_degenerate")
        writer.writerow(header + ("max_relative_edge_change",) if relative_edges else header)
        writer.writerows(rows)
        f.close()
        os.link(f.name, path)


def relative_edge_changes(before, after):
    """Worst symmetric relative length change over the six pairs of four corners."""
    worst = np.zeros(len(before[0]))
    for i in range(4):
        for j in range(i+1, 4):
            a = np.linalg.norm(before[i] - before[j], axis=1)
            b = np.linalg.norm(after[i] - after[j], axis=1)
            denominator = np.maximum(a, b)
            delta = np.divide(np.abs(b-a), denominator, out=np.zeros_like(a), where=denominator > 0)
            worst = np.maximum(worst, delta)
    check(np.isfinite(worst).all(), "Invalid edge measurement")
    return worst


def cell_stats(draft, corrected, valid, solve, *, review=None, top=10, min_cell_distance=1,
               relative_edges=False):
    """Measure worst triangle changes per complete cell, considering both diagonals."""
    def corners(a):
        return a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]

    use = np.logical_and.reduce(corners(valid)) & np.logical_or.reduce(corners(solve))
    n = int(use.sum())
    area_change = np.zeros(n)
    turn = np.full(n, -1.0)
    bad_before = np.zeros(n, dtype=bool)
    bad_after = np.zeros(n, dtype=bool)
    tested = 0

    def triangles(points):
        # A corner and its two cyclic neighbors form one of the four triangles.
        q = [a[use] for a in corners(points)]
        for i, origin in enumerate(q):
            a = q[(i+1) % 4] - origin
            b = q[i-1] - origin
            normal = np.cross(a, b)
            size = np.linalg.norm(normal, axis=1)
            longest_sq = np.maximum.reduce([np.sum(v*v, axis=1) for v in (a, b, b-a)])
            check(np.isfinite(size).all() and np.isfinite(longest_sq).all(), "Invalid triangle")
            bad = size <= 1e-12 * np.maximum(1., longest_sq)
            yield normal, size, bad

    for before, after in zip(triangles(draft), triangles(corrected), strict=True):
        u, s, flat = before
        v, t, collapsed = after
        bad_before |= flat
        bad_after |= collapsed
        area_change = np.maximum(area_change, np.abs(t-s) / 2)
        ok = ~(flat | collapsed)
        tested += int(ok.sum())
        # Unit normals keep the angle calculation independent of triangle scale.
        x, y = u[ok] / s[ok, None], v[ok] / t[ok, None]
        angle = np.arctan2(np.linalg.norm(np.cross(x, y), axis=1), (x*y).sum(axis=1))
        turn[ok] = np.maximum(turn[ok], np.degrees(angle))

    relative = None
    if relative_edges:
        relative = relative_edge_changes([a[use] for a in corners(draft)],
                                         [a[use] for a in corners(corrected)])
    if review is not None:
        review.extend(review_rows(use, area_change * VOXEL_UM**2, turn, bad_before, bad_after,
                                  top, min_cell_distance, relative))
    summary = dict(count=n, draft_degenerate_cells=int(bad_before.sum()),
                result_degenerate_cells=int(bad_after.sum()),
                normal_pairs_tested=tested, turn_over_90_cells=int((turn > 90).sum()),
                max_abs_triangle_area_change_um2=stats(area_change, VOXEL_UM**2),
                max_normal_turn_deg=stats(turn[turn >= 0], 1.0))
    if relative is not None:
        summary["max_relative_edge_change"] = stats(relative, 1.0)
    return summary


def measure(data, run, *, review=None, top=10, min_cell_distance=1, relative_edges=False):
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    known, solve, xyz = verify_saved(run, report)
    check(2 <= min(known.shape) and max(known.shape) <= 256, "Unexpected grid size")
    for key, mask in (("checked_anchors", known), ("solve", solve)):
        check(type(report[key]) is int and report[key] == mask.sum() > 0, "Invalid grid counts")
    read_mask(data / "known.png", known)
    read_mask(data / "solve.png", solve)
    draft = np.stack([tifffile.imread(data / "draft.tifxyz" / f"{axis}.tif")
                      for axis in "xyz"], axis=-1).astype(np.float64)
    valid = known | solve
    check(draft.shape == xyz.shape and np.isfinite(draft).all()
          and (draft[valid] > 0).all() and (draft[~valid] == -1).all(), "Invalid draft")
    check(hashlib.sha256(draft.tobytes()).hexdigest() == report["input_hashes"]["P"],
          "Draft differs from run")
    check(np.array_equal(draft[known], xyz[known])
          and np.array_equal(draft[known], xyz[known].astype(np.float32)), "Anchor changed")
    check((xyz[valid].astype(np.float32) > 0).all()
          and np.isfinite(xyz[valid].astype(np.float32)).all(), "Invalid exported position")

    corrected = xyz.astype(np.float64)
    shift = np.linalg.norm(corrected[solve] - draft[solve], axis=1)
    boundary, internal = [], []
    for axis in (0, 1):
        # Only adjacent valid endpoints. Never bridge holes in the grid.
        a, b = [np.moveaxis(arr, axis, 0) for arr in (valid, solve)]
        use = a[:-1] & a[1:] & (b[:-1] | b[1:])
        crossing = (b[:-1] ^ b[1:])[use]

        def lengths(points):
            grid = np.moveaxis(points, axis, 0)
            return np.linalg.norm(grid[1:][use] - grid[:-1][use], axis=1)

        change = np.abs(lengths(corrected) - lengths(draft))
        boundary.append(change[crossing])
        internal.append(change[~crossing])
    return dict(measure="geometry change only", voxel_um=VOXEL_UM,
                anchors_unchanged=int(known.sum()),
                target_cells=cell_stats(draft, corrected, valid, solve, review=review, top=top,
                                        min_cell_distance=min_cell_distance, relative_edges=relative_edges),
                target_displacement_um=stats(shift),
                anchor_target_abs_length_change_um=stats(np.concatenate(boundary)),
                target_target_abs_length_change_um=stats(np.concatenate(internal)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data", type=Path, required=True, help="Original case directory")
    parser.add_argument("--run", type=Path, required=True, help="Completed correction directory")
    parser.add_argument("--cell-csv", type=Path, help="New private file for ranked grid indices")
    parser.add_argument("--top", type=int, help="Cells per metric for --cell-csv (default 10)")
    parser.add_argument("--min-cell-distance", type=int,
                        help="Minimum Chebyshev distance in grid steps per CSV list (default 1)")
    parser.add_argument("--relative-edges", action="store_true",
                        help="Include maximum relative edge change per cell, plus a third CSV ranking")
    args = parser.parse_args()
    if args.min_cell_distance is not None and (args.cell_csv is None or args.min_cell_distance < 1):
        parser.error("--min-cell-distance needs --cell-csv and a positive integer")
    if args.top is not None and (args.cell_csv is None or args.top < 1):
        parser.error("--top needs --cell-csv and a positive count")
    rows = [] if args.cell_csv is not None else None
    try:
        summary = measure(args.data, args.run, review=rows, top=args.top or 10,
                          min_cell_distance=args.min_cell_distance or 1, relative_edges=args.relative_edges)
    except Exception:
        sys.exit("Geometry check failed. Verify the draft, masks, report, maps and exported TIFFs.")
    if rows is not None:
        try:
            write_review(args.cell_csv, rows, relative_edges=args.relative_edges)
        except OSError:
            sys.exit("Cannot create private cell CSV. Use a new path on a writable local filesystem.")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
