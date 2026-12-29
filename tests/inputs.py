"""Generate a small two-level CT volume and mesh. No weights or downloads."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from adapter import Vol, check_support
from compact26 import CompactInference
from correct import setup
from cpu25 import accelerated
from surfnet.common import tifxyz
from surfnet.infer.engine import Inference
from surfnet.model import NetSpec
from surfnet.volume import GPUChunkCache


def generate(root):
    volume = root / "volume.zarr"
    volume.mkdir()
    (volume / ".zgroup").write_text(json.dumps(dict(zarr_format=2)))
    image = {"version": "0.4",
             "axes": [dict(name=a, type="space", unit="micrometer") for a in "zyx"],
             "datasets": []}
    rng = np.random.default_rng(42)
    for level, size in enumerate((256, 128)):
        directory = volume / str(level)
        directory.mkdir()
        transforms = [dict(type="scale", scale=[9.362 * (2**level)] * 3)]
        if level:
            transforms.append(dict(type="translation", translation=[4.681] * 3))
        image["datasets"].append(dict(path=str(level), coordinateTransformations=transforms))
        zarr = dict(zarr_format=2, shape=[size]*3, chunks=[128]*3, dtype="|u1",
                    order="C", filters=None, compressor=None, fill_value=0)
        (directory / ".zarray").write_text(json.dumps(zarr))
        for key in itertools.product(range(size//128), repeat=3):
            block = rng.integers(0, 256, (128,)*3, dtype=np.uint8)
            block.tofile(directory / ".".join(map(str, key)))
    (volume / ".zattrs").write_text(json.dumps(dict(multiscales=[image])))
    i, j = np.indices((12, 12))
    step = 47.46 / 9.362
    xyz = np.stack((98. + step*j, i*0. + 127.5, 98. + step*i), axis=-1)
    valid = (i + j) > 0
    solve = (i >= 4) & (i < 8) & (j >= 4) & (j < 8)
    tifxyz.write(root / "draft.tifxyz", xyz, valid, dict(pitch_um=9.362))
    Image.fromarray(valid & ~solve).save(root / "known.png")
    Image.fromarray(solve).save(root / "solve.png")


class Inputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        generate(cls.root)

    @torch.inference_mode()
    def test_stack_equivalence(self):
        src, p, v, k, s, _, _ = setup(self.root)
        self.assertEqual((k.sum(), s.sum()), (127, 16))
        engine = object.__new__(CompactInference)
        engine.dev, engine.sp, engine.vol = "cpu", NetSpec(), Vol(src)
        normals = np.zeros_like(p)
        normals[..., 1] = 1.
        args = (torch.from_numpy(p), torch.from_numpy(normals), torch.from_numpy(v), -1, -1, 14)
        # Compare actual interpolation and masks at partial windows on both grids.
        for method in ("_ctx_stack", "_fine_stack"):
            expected = getattr(Inference, method)(engine, *args)
            with accelerated(messages=False):
                actual = getattr(engine, method)(*args)
            for x, y in zip(expected, actual, strict=True):
                self.assertEqual(x.dtype, y.dtype)
                self.assertEqual(x.shape, y.shape)
                if x.numpy().tobytes() != y.numpy().tobytes():
                    self.fail(f"{method} differs from upstream")
        self.assertEqual(len(src.seen), 9)

    def test_chunk_capacity_before_reads(self):
        reader = object.__new__(Vol)
        reader.src = setup(self.root)[0]
        cache = GPUChunkCache(reader.src, 0, "cpu", 1)
        pts = torch.tensor([[[8., 4., 3.], [132., 7., 8.]]], dtype=torch.float64)
        with patch.object(cache, "ensure", wraps=cache.ensure) as ensure:
            with self.assertRaisesRegex(RuntimeError, "2 chunks.*cache capacity 1"):
                reader.sample(cache, pts, torch.tensor([True, True]))
            ensure.assert_not_called()
            self.assertFalse(reader.src.seen)
            # A request exactly at capacity must still be served.
            reader.sample(cache, pts, torch.tensor([True, False]))
            ensure.assert_called_once()
            self.assertEqual(len(reader.src.seen), 1)

    def test_missing_block(self):
        src = setup(self.root)[0]
        path = self.root / "volume.zarr" / "1" / "0.0.0"
        moved = path.rename(path.with_suffix(".missing"))
        try:
            with self.assertRaises(FileNotFoundError):
                src.read(1, (0, 0, 0))
        finally:
            moved.rename(path)

    def test_registration(self):
        path = self.root / "volume.zarr" / ".zattrs"
        original = path.read_text()
        obj = json.loads(original)
        obj["multiscales"][0]["datasets"][1]["coordinateTransformations"].pop()
        path.write_text(json.dumps(obj))
        try:
            with self.assertRaisesRegex(ValueError, "centre offset"):
                setup(self.root)
        finally:
            path.write_text(original)

    def test_masks(self):
        path = self.root / "solve.png"
        original = path.read_bytes()
        path.write_bytes((self.root / "known.png").read_bytes())
        try:
            with self.assertRaisesRegex(ValueError, "partition"):
                setup(self.root)
        finally:
            path.write_bytes(original)

    def test_collapsed_surface(self):
        # Both grid steps are nonzero, but the row and column vectors are parallel.
        _, points, valid, _, _, meta, _ = setup(self.root)
        i, j = np.indices(valid.shape)
        points[valid] = np.stack((64. + 5. * (i+j), 128.+i*0., 128.+i*0.), axis=-1)[valid]
        with patch.object(tifxyz, "read", return_value=(points, valid, meta)):
            with self.assertRaisesRegex(ValueError, "surface normal"):
                setup(self.root)

    def test_support(self):
        zyx = torch.tensor([[[8., 4., 3.], [9., 7., 8.]]], dtype=torch.float64)
        ok = torch.tensor([True, False])
        shape = (10, 10, 10)
        check_support(zyx, ok, shape)
        for pts in (zyx, -zyx, zyx * torch.nan):
            with self.assertRaises(ValueError):
                check_support(pts, ~ok, shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)
