"""Generated schema and CLI checks. Run with python3 -I -S -B tests/summary.py."""
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "validate_pair.py"
check = runpy.run_path(str(SCRIPT))["validate"]
runner = runpy.run_path(str(ROOT / "paired.py"))


def example(a="compact", b="sparse", n=3, reverse=True):
    """Make CPU timings with a slower, higher-memory candidate."""
    pairs = []
    for i in range(n):
        base = dict(mode=a, wall_s=1 + i, solver_s=.5, cpu_s=0, peak_rss_kib=100 + i)
        other = dict(mode=b, wall_s=2 + i, solver_s=1., cpu_s=4., peak_rss_kib=200 + i)
        pairs.append([other, base] if reverse != bool(i % 2) else [base, other])
    args = SimpleNamespace(baseline=a, candidate=b, threads=16)
    return runner["summarize"](args, pairs)


class Summary(unittest.TestCase):
    def run_cli(self, *args, status=0):
        proc = subprocess.run([sys.executable, "-I", "-S", "-B", str(SCRIPT), *args],
                              capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, status, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        return proc.stdout + proc.stderr

    def test_roundtrip(self):
        for a, b in permutations(runner["MODES"], 2):
            for n in (1, 2, 3, 6):
                for reverse in (True, False):
                    with self.subTest(a=a, b=b, n=n, reverse=reverse):
                        doc = json.loads(json.dumps(example(a, b, n, reverse)))
                        message = "\n".join(check(doc, published=False))
                        self.assertIn(f"{a} / {b}", message)
                        self.assertEqual("Unbalanced" in message, bool(n % 2))

    def test_order_and_schema(self):
        for key, value in (("schema", True), ("schema", 2), ("verified", 1),
                           ("verified", False), ("balanced_order", True), ("balanced_order", 0),
                           ("threads", True), ("threads", 0), ("threads", 17), ("threads", 3.),
                           ("baseline", "sparse"), ("candidate", "custom"), ("pairs", []),
                           ("pairs", [[], []]), ("pairs", None), ("pairs", [[{}, {}]]),
                           ("totals", []), ("baseline_over_candidate", {}), ("extra", True)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                check({**example(), key: value}, published=False)
        doc = example()
        doc["pairs"][2].reverse()
        with self.assertRaisesRegex(ValueError, "pair 3 order"):
            check(doc, published=False)
        doc = example()
        doc["pairs"][0].pop()
        with self.assertRaisesRegex(ValueError, "length"):
            check(doc, published=False)

    def test_runs(self):
        for key, value in (("wall_s", True), ("solver_s", -1), ("wall_s", 0),
                           ("solver_s", 12), ("cpu_s", False), ("cpu_s", -1),
                           ("cpu_s", float("nan")), ("cpu_s", float("inf")),
                           ("peak_rss_kib", True), ("peak_rss_kib", 1.5),
                           ("peak_rss_kib", 0), ("mode", "fast"), ("path", "omitted")):
            doc = example()
            doc["pairs"][1][1][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                check(doc, published=False)

    def test_aggregates(self):
        doc = example()
        for section in ("totals", "baseline_over_candidate"):
            for name, row in doc[section].items():
                for field in row:
                    for value in (row[field] + 1, True, None, float("nan")):
                        bad = deepcopy(doc)
                        bad[section][name][field] = value
                        with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                            check(bad, published=False)

    def test_published(self):
        self.assertEqual(self.run_cli("--self-test").count("Self-test passed"), 2)
        for file in ("w057-sparse.json", "211-small.json"):
            path = SCRIPT.with_name(file)
            self.assertIn("arithmetic checked", self.run_cli(path))
            self.assertIn("Arithmetic only", self.run_cli("--summary", path))
        extra = sorted((SCRIPT.parent / "second-machine").glob("*.json"))
        self.assertEqual(len(extra), 3)
        for path in extra:
            self.assertIn("reference / fast", self.run_cli("--summary", path))
        doc = json.loads(SCRIPT.with_name("w057-sparse.json").read_text())
        with self.assertRaisesRegex(ValueError, "identity"):
            check(doc, expected_file="211-small.json")

    def test_new_run_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            text = json.dumps(example())
            path.write_text(text)
            msg = self.run_cli("--summary", path)
            self.assertIn("Unbalanced", msg)
            self.assertIn("6.000 s / 9.000 s = 0.667x", msg)
            self.assertIn("candidate change +99.01%", msg)
            self.assertIn("Validation failed", self.run_cli(path, status=1))
            self.run_cli("--summary", path, "--self-test", status=2)
            self.run_cli("--summary", path, path, status=2)
            self.assertEqual(path.read_text(), text)
            for problem in ("[]", "{", text.replace('"threads":', '"threads": 2, "threads":'),
                            text.replace('"mode":', '"private_marker": 2, "mode":')):
                path.write_text(problem)
                error = self.run_cli("--summary", path, status=1)
                self.assertIn("Validation failed", error)
                self.assertNotIn("private_marker", error)
                self.assertNotIn(str(path), error)


if __name__ == "__main__":
    unittest.main(verbosity=2)
