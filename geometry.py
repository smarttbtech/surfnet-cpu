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


def stats(values):
    if not values.size:
        return dict(count=0, median=None, p95=None, maximum=None)
    um = values * VOXEL_UM
    check(np.isfinite(um).all(), "Nonfinite measurement")
    median, p95 = np.quantile(um, [0.5, 0.95], method="linear")
    return dict(count=int(um.size), median=float(median), p95=float(p95), maximum=float(um.max()))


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
