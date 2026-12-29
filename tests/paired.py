"""Offline harness checks. Generate tiny outputs and run the real compare.py."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
# This fixture implements only the CLI output contract. It performs no inference.
STUB = r'''
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
import tifffile

p = argparse.ArgumentParser()
for name in ("data", "weights", "out"):
    p.add_argument("--" + name, type=Path, required=True)
p.add_argument("--mode", required=True)
p.add_argument("--threads", type=int, required=True)
a = p.parse_args()
assert a.weights.read_text() == "synthetic-only"
assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == str(a.threads)
fault = (a.data / "trigger").read_text()
late = a.out.parent.name == "pair-002"
if fault == "exit":
    sys.exit(7)
a.out.mkdir()
s = time.perf_counter()
time.sleep(.002)
elapsed = time.perf_counter() - s
known = np.eye(4, dtype=bool)
solve = ~known
xyz = np.arange(48, dtype=np.float64).reshape(4, 4, 3) + 1
move = np.zeros_like(known, dtype=np.float32)
spread = move.copy()
def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()
blocks = [[i, 81726354, 2, 3, digest(xyz)] for i in range(2)]
inp = dict(P=digest(xyz), V=digest(known | solve), K=digest(known), S=digest(solve),
           ct=hashlib.sha256(json.dumps(blocks).encode()).hexdigest(), model=digest(known))
if fault == "input" and late:
    inp["P"] = digest(solve)
out = dict(P_out=digest(xyz), move=digest(move), spread=digest(spread))
if fault == "map" and a.mode == "fast":
    move[0, 1] = 1  # Same reported digest. Only compare.py will catch this.
np.savez_compressed(a.out/"maps.npz", known=known, solve=solve, raw_xyz=xyz, move=move, spread=spread)
dst = a.out / "surface.tifxyz"
dst.mkdir()
for j, name in enumerate("xyz"):
    image = xyz[..., j].astype(np.float32)
    if fault == "same_tiff" and j == 0:
        image[0, 0] += 1
    tifffile.imwrite(dst/(name + ".tif"), image)
meta = dict(private_path=str(a.data), extra=bool(fault == "meta" and late))
(dst/"meta.json").write_text(json.dumps(meta))
packing = a.mode in ("compact", "sparse")
report = dict(mode=a.mode, cpu_threads=a.threads, torch="private-version", numpy="private-version",
              checked_anchors=4, solve=12, targeted=0, kept=0, input_hashes=inp, output_hashes=out,
              blocks=blocks,
              seconds=-1 if fault == "time" else elapsed,
              packed=2 if packing else None, fallback=0 if packing else None,
              last_sparse_bytes=4 if a.mode == "sparse" else None)
if fault == "dispatch" and a.mode == "sparse":
    report["last_sparse_bytes"] = 0
if fault == "infinite" and a.mode == "sparse":
    report["last_sparse_bytes"] = float("inf")
if fault == "boolean_packing" and packing:
    report.update(packed=True, fallback=False)
if fault == "boolean_threads":
    report["cpu_threads"] = True
if fault == "bad_blocks":
    report["blocks"] = [[0], [1]]
if fault == "bad_ct":
    inp["ct"] = digest(spread)
if fault == "bad_hash":
    inp["model"] = None
if fault == "bad_targeted":
    report["targeted"] = -1
if fault == "bad_kept":
    report["kept"] = 13
if fault == "same_output":
    out["P_out"] = digest(spread)
if fault == "same_mask":
    inp["S"] = digest(known)
(a.out/"report.json").write_text(json.dumps(report))
if fault == "rss":
    # A larger child must never replace this worker's own Linux high-water mark.
    subprocess.run([sys.executable, "-B", "-c", "a = bytearray(96 * 1024**2)"], check=True)
    if a.mode == "reference":
        scratch = bytearray(32 * 1024**2)
with (Path(__file__).parent/"trace").open("a") as fp:
    print(a.mode, os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, file=fp)
'''


class Paired(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "private-case with spaces"
        self.data.mkdir()
        self.weights = self.root / "private-weights"
        self.weights.write_text("synthetic-only")
        self.output = self.root / "new result"
        self.repo = self.root / "fixture"
        self.repo.mkdir()
        shutil.copyfile(REPO / "compare.py", self.repo / "compare.py")
        (self.repo / "correct.py").write_text(STUB)

    def invoke(self, fault, *options, error=None):
        (self.data / "trigger").write_text(fault)
        cmd = [sys.executable, "-B", str(ROOT / "paired.py"), "--repo", str(self.repo),
               "--data", str(self.data), "--weights", str(self.weights),
               "--out", str(self.output), "--threads", "1", *options]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        path = self.output / "summary.json"
        if error is not None:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            self.assertFalse(path.exists())
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        text = path.read_text()
        for forbidden in ("private", "81726354", str(self.root), "hash", "block", "anchor", "metadata"):
            self.assertNotIn(forbidden, text)
        return json.loads(text)

    def test_orders_process_usage_and_summary(self):
        doc = self.invoke("rss", "--keep-runs")
        rows = [run for pair in doc["pairs"] for run in pair]
        trace = [s.split() for s in (self.repo / "trace").read_text().splitlines()]
        self.assertEqual([r["mode"] for r in rows], ["reference", "fast", "fast", "reference"])
        self.assertEqual(len({t[1] for t in trace}), 4)
        self.assertTrue(doc["balanced_order"] and doc["verified"])
        for run, (mode, _, peak) in zip(rows, trace, strict=True):
            self.assertEqual(set(run), {"mode", "wall_s", "solver_s", "cpu_s", "peak_rss_kib"})
            self.assertEqual(run["mode"], mode)
            self.assertGreater(run["wall_s"], run["solver_s"])
            self.assertGreater(run["cpu_s"], 0)
            self.assertGreaterEqual(run["peak_rss_kib"], int(peak))
            self.assertLess(run["peak_rss_kib"] - int(peak), 4 * 1024)
        self.assertGreater(rows[0]["peak_rss_kib"], rows[1]["peak_rss_kib"] + 16 * 1024)
        self.assertTrue((self.output / "private" / "pair-002" / "across.log").exists())
        for key in ("wall_s", "solver_s"):
            r, f = [sum(x[key] for x in rows if x["mode"] == m) for m in ("reference", "fast")]
            stat = doc["baseline_over_candidate"][key]
            self.assertAlmostEqual(stat["ratio_of_sums"], r / f)
            self.assertAlmostEqual(stat["median_pair_ratio"],
                                   statistics.median([rows[0][key]/rows[1][key], rows[3][key]/rows[2][key]]))

    def test_reverse_sparse_and_cleanup(self):
        doc = self.invoke("", "--baseline", "compact", "--candidate", "sparse", "--first", "candidate")
        self.assertEqual([[r["mode"] for r in pair] for pair in doc["pairs"]],
                         [["sparse", "compact"], ["compact", "sparse"]])
        self.assertEqual(list(self.output.iterdir()), [self.output / "summary.json"])

    def test_compare_detects_stale_map(self):
        self.invoke("map", error="Output mismatch")
        self.assertIn("move", (self.output / "private/pair-001/within.log").read_text())

    def test_compare_across_pairs(self):
        self.invoke("meta", error="Output mismatch")
        self.assertIn("metadata", (self.output / "private/pair-002/across.log").read_text())

    def test_input_drift(self):
        self.invoke("input", error="input_hashes")

    def test_failed_worker(self):
        self.invoke("exit", error="exited with 7")

    def test_invalid_time(self):
        self.invoke("time", error="Invalid correction time")

    def test_missing_sparse_dispatch(self):
        self.invoke("dispatch", "--candidate", "sparse", error="Missing sparse dispatch")

    def test_invalid_fingerprint(self):
        self.invoke("bad_hash", error="Invalid input_hashes")

    def test_invalid_block_layout(self):
        self.invoke("bad_blocks", error="Invalid CT block records")

    def test_stale_ct_digest(self):
        self.invoke("bad_ct", error="Inconsistent CT block fingerprint")

    def test_negative_targeted(self):
        self.invoke("bad_targeted", error="Invalid targeted count")

    def test_too_many_kept(self):
        self.invoke("bad_kept", error="Invalid kept count")

    def test_boolean_thread_count(self):
        self.invoke("boolean_threads", error="Unexpected mode or thread count")

    def test_boolean_packer_counts(self):
        self.invoke("boolean_packing", "--baseline", "compact", error="Expected compact packing")

    def test_infinite_sparse_bytes(self):
        self.invoke("infinite", "--baseline", "sparse", error="Missing sparse dispatch")

    def test_same_stale_output_digest(self):
        self.invoke("same_output", "--pairs", "1", error="Inconsistent P_out fingerprint")

    def test_same_stale_mask_digest(self):
        self.invoke("same_mask", "--pairs", "1", error="Inconsistent S mask fingerprint")

    def test_same_stale_export(self):
        self.invoke("same_tiff", "--pairs", "1", error="Inconsistent x TIFF")

    def test_existing_directory(self):
        self.output.mkdir()
        (self.output / "retain").write_text("unchanged")
        self.invoke("", error="File exists")
        self.assertEqual((self.output / "retain").read_text(), "unchanged")


REPO = ROOT
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    REPO = parser.parse_args().repo.resolve()
    unittest.main(argv=[sys.argv[0]], verbosity=2)
