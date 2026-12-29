"""Generated checks for the local geometry summary. Run with python -B -m tests.geometry."""
import csv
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

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", geometry.__file__, "--data", str(self.root),
                               "--run", str(self.run), *args], capture_output=True, text=True)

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

    def test_two_diagonals_and_hole(self):
        # The bottom right point crosses only the top-right to bottom-left diagonal.
        self.s[:, 2] = False
        self.p[:, 2] = -1
        self.q = self.p.copy()
        self.q[1, 1, :2] = [11, 21]
        self.save()
        out = json.loads(self.cli().stdout)["target_cells"]
        self.assertEqual(out["count"], 1)
        self.assertEqual(out["normal_pairs_tested"], 4)
        self.assertEqual(out["turn_over_90_cells"], 1)
        self.assertEqual(out["max_normal_turn_deg"]["maximum"], 180.)
        self.assertAlmostEqual(out["max_abs_triangle_area_change_um2"]["median"], 10*9.362**2)

    def test_degenerate_triangles(self):
        p = self.p[:, :2]
        q = p.copy()
        q[1, 1, :2] = [12.5, 22.5]
        for offset in (0., 1e-13):
            q[1, 1, 2] = 30 + offset
            out = geometry.cell_stats(p, q, (self.k | self.s)[:, :2], self.s[:, :2])
            self.assertEqual(out["draft_degenerate_cells"], 0)
            self.assertEqual(out["result_degenerate_cells"], 1)
            self.assertEqual(out["normal_pairs_tested"], 3)
            self.assertEqual(out["max_normal_turn_deg"]["count"], 1)
            self.assertAlmostEqual(out["max_abs_triangle_area_change_um2"]["maximum"],
                                   12.5*9.362**2)
        out = geometry.cell_stats(np.ones_like(self.p), self.p, self.k | self.s, self.s)
        self.assertEqual(out["draft_degenerate_cells"], 2)
        self.assertEqual(out["result_degenerate_cells"], 0)
        self.assertEqual(out["normal_pairs_tested"], 0)
        self.assertEqual(out["max_normal_turn_deg"],
                         dict(count=0, median=None, p95=None, maximum=None))
        self.assertEqual(out["max_abs_triangle_area_change_um2"]["count"], 2)

    def test_quarter_turn_and_fixed_cells(self):
        self.k, self.s = self.p[..., 0] < 20, self.p[..., 0] == 20
        self.q = self.p.copy()
        self.q[self.s, 0] -= 5
        self.q[self.s, 2] += 5
        self.save()
        out = geometry.measure(self.root, self.run)["target_cells"]
        self.assertEqual(out["count"], 1)
        self.assertEqual(out["max_abs_triangle_area_change_um2"]["maximum"], 0.)
        self.assertEqual(out["max_normal_turn_deg"]["maximum"], 90.)
        self.assertEqual(out["turn_over_90_cells"], 0)

    def test_no_complete_cell(self):
        # Neither neighboring cell is complete when they share a missing corner.
        valid = self.k | self.s
        valid[1, 1] = False
        out = geometry.cell_stats(self.p, self.q, valid, self.s & valid)
        self.assertEqual(out["count"], 0)
        self.assertEqual(out["normal_pairs_tested"], 0)
        for key in ("max_abs_triangle_area_change_um2", "max_normal_turn_deg"):
            self.assertEqual(out[key], dict(count=0, median=None, p95=None, maximum=None))

    def test_opt_in_rankings(self):
        self.q = self.p.copy()
        self.q[:, 2, 0] += 3
        self.save()
        path = self.root / "private.csv"
        before = set(self.root.iterdir())
        original = self.cli()
        self.assertEqual(original.returncode, 0)
        self.assertEqual(set(self.root.iterdir()), before)
        result = self.cli("--cell-csv", path, "--top", "1")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, original.stdout)
        self.assertEqual(result.stderr, "")
        self.assertEqual(path.stat().st_mode & 0o077, 0)
        rows = list(csv.DictReader(path.read_text().splitlines()))
        # Area ranks the stretched right cell first. Both turns are zero.
        self.assertEqual([(r["metric"], r["rank"], r["row"], r["column"]) for r in rows],
                         [("area", "1", "0", "1"), ("turn", "1", "0", "0")])
        self.assertAlmostEqual(float(rows[0]["max_abs_triangle_area_change_um2"]), 7.5*9.362**2)
        self.assertEqual(float(rows[0]["max_normal_turn_deg"]), 0)
        self.assertNotIn("private-case", path.read_text())
        self.assertEqual(set(self.root.iterdir()), before | {path})

    def test_review_order_and_missing_normal(self):
        self.q[:] = self.p
        self.q[:, 1:] = self.p[:, 0:1]
        self.save()
        path = self.root / "flat.csv"
        result = self.cli("--cell-csv", path)
        self.assertEqual(result.returncode, 0)
        rows = list(csv.DictReader(path.read_text().splitlines()))
        self.assertEqual([(r["column"], r["rank"]) for r in rows], [("0", "1"), ("1", "2")])
        for r in rows:
            self.assertEqual(r["metric"], "area")
            self.assertEqual(r["max_normal_turn_deg"], "")
            self.assertEqual(r["draft_degenerate"], "0")
            self.assertEqual(r["result_degenerate"], "1")

    def test_spaced_review_cli(self):
        self.save()
        baseline = self.root / "all.csv"
        explicit = self.root / "same.csv"
        sparse = self.root / "separate.csv"
        initial = self.cli("--cell-csv", baseline)
        self.assertEqual(initial.returncode, 0)
        for path, steps in [(explicit, "1"), (sparse, "2")]:
            result = self.cli("--cell-csv", path, "--min-cell-distance", steps)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, initial.stdout)
            self.assertEqual(path.stat().st_mode & 0o077, 0)
        self.assertEqual(baseline.read_bytes(), explicit.read_bytes())
        rows = list(csv.DictReader(sparse.read_text().splitlines()))
        self.assertEqual([(r["metric"], r["rank"], r["column"]) for r in rows],
                         [("area", "1", "0"), ("turn", "1", "0")])
        original = sparse.read_bytes()
        rerun = self.cli("--cell-csv", sparse, "--min-cell-distance", "3")
        self.assertNotEqual(rerun.returncode, 0)
        self.assertEqual(rerun.stdout, "")
        self.assertEqual(sparse.read_bytes(), original)

    def test_spacing_argument_validation(self):
        self.save()
        output = self.root / "unused.csv"
        for value in ("0", "-1", "1.5"):
            result = self.cli("--cell-csv", output, "--min-cell-distance", value)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertFalse(output.exists())
        self.assertNotEqual(self.cli("--min-cell-distance", "2").returncode, 0)

    def test_spacing_diagonals_and_separate_lists(self):
        # The central cell wins the area ranking, blocking all eight neighbors.
        use = np.ones((3, 3), dtype=bool)
        areas = np.ones(9)
        areas[4] = 9.
        angles = np.ones(9)
        angles[4] = -1.
        ok = np.zeros(9, dtype=bool)
        rows = list(geometry.review_rows(use, areas, angles, ok, ok, 10, 2))
        self.assertEqual(rows[0][:4], ("area", 1, 1, 1))
        self.assertIsNone(rows[0][5])
        self.assertEqual([r[:4] for r in rows[1:]], [
            ("turn", 1, 0, 0), ("turn", 2, 0, 2), ("turn", 3, 2, 0), ("turn", 4, 2, 2)])
        far = list(geometry.review_rows(use, areas, angles, ok, ok, 10, 1000))
        self.assertEqual([r[:4] for r in far], [("area", 1, 1, 1), ("turn", 1, 0, 0)])

    def test_spacing_against_pairwise_distances(self):
        rng = np.random.default_rng(411)
        for steps in (1, 2, 3, 5):
            for top in (1, 6, 100):
                use = rng.random((11, 17)) < 0.65
                points = list(zip(*np.nonzero(use)))
                n = len(points)
                metrics = [rng.integers(low, 8, size=n).astype(float) for low in (0, -1)]
                ok = np.zeros(n, dtype=bool)
                got = list(geometry.review_rows(use, *metrics, ok, ok, top, steps))
                expected = []
                for name, scores in zip(("area", "turn"), metrics):
                    keep = []
                    for i in sorted(range(n), key=lambda k: (-scores[k], points[k])):
                        y, x = points[i]
                        if scores[i] >= 0 and all(max(abs(y-r), abs(x-c)) >= steps for r, c in keep):
                            keep.append((y, x))
                    expected.extend((name, j, y, x) for j, (y, x) in enumerate(keep[:top], 1))
                self.assertEqual([r[:4] for r in got], expected)

    def test_review_exclusive_and_validated(self):
        self.save()
        path = self.root / "keep.csv"
        path.write_text("unchanged")
        link = self.root / "alias.csv"
        link.symlink_to(path)
        new = self.root / "new.csv"
        before = set(self.root.iterdir())
        for dest in (path, link, self.root / "missing" / "file.csv"):
            result = self.cli("--cell-csv", dest)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertNotIn(str(self.root), result.stderr)
        self.assertEqual(path.read_text(), "unchanged")
        self.assertTrue(link.is_symlink())
        for args in (("--top", "5"), ("--cell-csv", new, "--top", "0"),
                     ("--cell-csv", new, "--top", "-1"), ("--cell-c", new)):
            self.assertNotEqual(self.cli(*args).returncode, 0)
        write_grid(self.root / "draft.tifxyz", self.p + 1)
        self.assertNotEqual(self.cli("--cell-csv", new).returncode, 0)
        self.assertEqual(set(self.root.iterdir()), before)

    def test_review_empty_and_ties(self):
        use = np.array([[False, True, True], [True, False, True]])
        areas = np.array([3., 1., 3., 0.])
        angles = np.array([-1., 10., 4., 10.])
        ok = np.zeros(4, bool)
        rows = list(geometry.review_rows(use, areas, angles, ok, ok, 2))
        self.assertEqual([r[2:4] for r in rows], [(0, 1), (1, 0), (0, 2), (1, 2)])
        self.assertIsNone(rows[0][5])
        self.k[:, 1] = self.s[:, 1] = False
        self.p[:, 1] = self.q[:, 1] = -1
        self.save()
        path = self.root / "empty.csv"
        self.assertEqual(self.cli("--cell-csv", path).returncode, 0)
        self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_relative_edges_planar_shear(self):
        # A shear leaves all triangle areas and normal directions unchanged.
        p = self.p[:, :2].copy()
        q = p.copy()
        q[1, :, 0] += 5
        use = np.ones((2, 2), bool)
        out = geometry.cell_stats(p, q, use, use, relative_edges=True)
        self.assertEqual(out["max_abs_triangle_area_change_um2"]["maximum"], 0.)
        self.assertEqual(out["max_normal_turn_deg"]["maximum"], 0.)
        self.assertAlmostEqual(out["max_relative_edge_change"]["maximum"], 1 - (2/5)**0.5)
        for a,b in ((q, p), (p*9.362, q*9.362), (p+100, q+100)):
            check = geometry.cell_stats(a, b, use, use, relative_edges=True)
            self.assertAlmostEqual(check["max_relative_edge_change"]["maximum"], 1 - (2/5)**0.5)

    def test_relative_edges_invariants_and_degeneracy(self):
        p = self.p[:, :2]
        use = np.ones((2, 2), bool)
        for q, expected in ((p+100, 0.), (p*3, 2./3.), (np.ones_like(p), 1.)):
            out = geometry.cell_stats(p, q, use, use, relative_edges=True)
            self.assertAlmostEqual(out["max_relative_edge_change"]["median"], expected)
        out = geometry.cell_stats(np.ones_like(p), np.ones_like(p)*2, use, use,
                                  relative_edges=True)
        self.assertEqual(out["max_relative_edge_change"]["maximum"], 0.)
        use[1, 0] = False
        out = geometry.cell_stats(p, p, use, use, relative_edges=True)
        self.assertEqual(out["max_relative_edge_change"],
                         dict(count=0, median=None, p95=None, maximum=None))

    def test_relative_edge_cli_compatibility(self):
        self.save()
        oldpath = self.root / "old.csv"
        newpath = self.root / "new.csv"
        old = self.cli("--cell-csv", oldpath, "--min-cell-distance", "2")
        new = self.cli("--cell-csv", newpath, "--min-cell-distance", "2", "--relative-edges")
        self.assertEqual(old.returncode, 0)
        self.assertEqual(new.returncode, 0)
        summary = json.loads(new.stdout)
        relative = summary["target_cells"].pop("max_relative_edge_change")
        self.assertEqual(summary, json.loads(old.stdout))
        self.assertEqual(relative["count"], 2)
        self.assertAlmostEqual(relative["maximum"], 3/8)
        self.assertEqual(newpath.stat().st_mode & 0o077, 0)
        oldrows = list(csv.DictReader(oldpath.read_text().splitlines()))
        newrows = list(csv.DictReader(newpath.read_text().splitlines()))
        self.assertEqual(len(newrows), len(oldrows) + 1)
        self.assertEqual(newrows[-1]["metric"], "relative_edge")
        self.assertAlmostEqual(float(newrows[-1]["max_relative_edge_change"]), 3/8)
        for row in newrows[:len(oldrows)]:
            row.pop("max_relative_edge_change")
        self.assertEqual(oldrows, newrows[:len(oldrows)])
        keep = newpath.read_bytes()
        self.assertNotEqual(self.cli("--cell-csv", newpath, "--relative-edges").returncode, 0)
        self.assertEqual(newpath.read_bytes(), keep)
        self.assertEqual(json.loads(self.cli("--relative-edges").stdout), json.loads(new.stdout))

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
