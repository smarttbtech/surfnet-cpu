"""Measure geometry changes in a completed local correct.py run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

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


def cell_stats(draft, corrected, valid, solve):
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

    return dict(count=n, draft_degenerate_cells=int(bad_before.sum()),
                result_degenerate_cells=int(bad_after.sum()),
                normal_pairs_tested=tested, turn_over_90_cells=int((turn > 90).sum()),
                max_abs_triangle_area_change_um2=stats(area_change, VOXEL_UM**2),
                max_normal_turn_deg=stats(turn[turn >= 0], 1.0))


def measure(data, run):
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
                target_cells=cell_stats(draft, corrected, valid, solve),
                target_displacement_um=stats(shift),
                anchor_target_abs_length_change_um=stats(np.concatenate(boundary)),
                target_target_abs_length_change_um=stats(np.concatenate(internal)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original case directory")
    parser.add_argument("--run", type=Path, required=True, help="Completed correction directory")
    args = parser.parse_args()
    try:
        summary = measure(args.data, args.run)
    except Exception:
        sys.exit("Geometry check failed. Verify the draft, masks, report, maps and exported TIFFs.")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
