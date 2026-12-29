"""Generated checks for the local geometry summary. Run with python -B -m tests.geometry."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import tifffile

import geometry


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_grid(path, points):
    path.mkdir(exist_ok=True)
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(path / f"{axis}.tif", points[..., i].astype(np.float32))


class Geometry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "private-case"
        self.run.mkdir()
        y, x = np.indices((2, 3), dtype=np.float64)
        self.p = np.stack((10 + 5*x, 20 + 5*y, 30 + x*0), axis=-1)
        self.k, self.s = x == 0, x != 0
        self.q = self.p.copy()
        self.q[self.s, 0] += 3

    def save(self):
        k, s, q = self.k, self.s, self.q
        write_grid(self.root / "draft.tifxyz", self.p)
        Image.fromarray(k).save(self.root / "known.png")
        Image.fromarray(s.astype(np.uint8)*255).save(self.root / "solve.png")
        maps = dict(raw_xyz=q, known=k, solve=s, move=np.zeros(s.shape), spread=np.ones(s.shape))
        np.savez(self.run / "maps.npz", **maps)
        write_grid(self.run / "surface.tifxyz", np.where((k | s)[..., None], q, -1))
        report = dict(checked_anchors=int(k.sum()), solve=int(s.sum()), extra="private-case",
                      input_hashes=dict(P=digest(self.p), V=digest(k | s), K=digest(k), S=digest(s)),
                      output_hashes=dict(P_out=digest(q), move=digest(maps["move"]),
                                         spread=digest(maps["spread"])))
        (self.run / "report.json").write_text(json.dumps(report), encoding="utf-8")

    def cli(self):
        return subprocess.run([sys.executable, "-B", geometry.__file__, "--data", str(self.root),
                               "--run", str(self.run)], capture_output=True, text=True)

    def test_rigid_target_translation(self):
        self.save()
        result = self.cli()
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("private-case", result.stdout + result.stderr)
        out = json.loads(result.stdout)
        self.assertEqual(out["anchors_unchanged"], 2)
        for key, n, delta in (("target_displacement_um", 4, 3),
                              ("anchor_target_abs_length_change_um", 2, 3),
                              ("target_target_abs_length_change_um", 4, 0)):
            self.assertEqual(out[key]["count"], n)
            for stat in ("median", "p95", "maximum"):
                self.assertAlmostEqual(out[key][stat], delta*9.362)

    def test_holes_and_empty_groups(self):
        self.s[:, 1] = False
        self.s[1, 2] = False
        self.p[~(self.k | self.s)] = -1
        self.q = self.p.copy()
        self.q[0, 2] += [3, 0, 4]
        self.save()
        out = geometry.measure(self.root, self.run)
        self.assertAlmostEqual(out["target_displacement_um"]["median"], 5*9.362)
        for key in ("anchor_target_abs_length_change_um", "target_target_abs_length_change_um"):
            self.assertEqual(out[key], dict(count=0, median=None, p95=None, maximum=None))

    def test_vertical_edges_and_percentiles(self):
        self.k = self.p[..., 1] == 20
        self.s = ~self.k
        self.q = self.p.copy()
        self.q[1, :, 1] += [-1, 0, 3]
        self.save()
        stats = geometry.measure(self.root, self.run)["anchor_target_abs_length_change_um"]
        self.assertEqual(stats["count"], 3)
        self.assertAlmostEqual(stats["median"], 9.362)
        self.assertAlmostEqual(stats["p95"], 2.8*9.362)

    def test_rehashed_moved_anchor(self):
        self.q[0, 0, 0] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "Anchor changed"):
            geometry.measure(self.root, self.run)

    def test_mismatched_files(self):
        self.save()
        write_grid(self.root / "draft.tifxyz", self.p + 1)
        with self.assertRaisesRegex(ValueError, "Draft differs"):
            geometry.measure(self.root, self.run)
        self.save()
        Image.fromarray(self.s).save(self.root / "known.png")
        with self.assertRaisesRegex(ValueError, "Input mask"):
            geometry.measure(self.root, self.run)
        self.save()
        write_grid(self.run / "surface.tifxyz", self.q - 1)
        with self.assertRaisesRegex(ValueError, "TIFF"):
            geometry.measure(self.root, self.run)
        self.save()
        path = self.run / "report.json"
        report = json.loads(path.read_text())
        report["output_hashes"]["P_out"] = "0"*64
        path.write_text(json.dumps(report))
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("private-case", result.stderr)


if __name__ == "__main__":
    unittest.main()
