"""Compare two completed CLI runs for the same case. Only reads the output folders."""
import argparse
import json
from pathlib import Path
import numpy as np
import tifffile


def require(ok, label):
    if not ok:
        raise ValueError(f"Comparison failed for {label}")


def exact(x, y, label):
    require(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), label)


def compare(ref, other):
    if ref.resolve() == other.resolve():
        raise ValueError("Select two different output folders")
    reports = [json.loads((d / "report.json").read_text()) for d in (ref, other)]
    a, b = reports
    for name in ("input_hashes", "blocks", "output_hashes", "cpu_threads", "checked_anchors",
                 "solve", "targeted", "kept"):
        require(a[name] == b[name], name)
    names = {"known", "solve", "move", "spread", "raw_xyz"}
    with np.load(ref/"maps.npz", allow_pickle=False) as x, np.load(other/"maps.npz", allow_pickle=False) as y:
        require(set(x.files) == set(y.files) == names, "array names")
        for key in sorted(names):
            exact(x[key], y[key], key)
        for key, label in (("known","checked_anchors"), ("solve","solve")):
            require(int(np.count_nonzero(x[key])) == a[label] > 0, label)
    src, dst = (d / "surface.tifxyz" for d in (ref, other))
    for k in ("x.tif", "y.tif", "z.tif"):
        exact(tifffile.imread(src/k), tifffile.imread(dst/k), k)
    require((src/"meta.json").read_bytes() == (dst/"meta.json").read_bytes(), "metadata")
    for record in reports:
        if record["mode"] == "sparse":
            require(record["last_sparse_bytes"] > 0, "sparse dispatch")
    print(f"PASS {a['mode']} vs {b['mode']}. Five arrays and three decoded TIFFs are byte-identical.")
    print(f"Matched metadata, {len(a['blocks'])} CT blocks, {a['checked_anchors']} anchors and {a['solve']} targets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.candidate)
