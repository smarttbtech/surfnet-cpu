"""Small CPU reader for local two-level volumes, with exact trilinear support."""
import numpy as np
import torch
from surfnet.volume import GPUChunkCache


def check_support(zyx, ok, shape):
    """Require every interpolation corner of every active point inside the scan."""
    pts = zyx[:, ok].reshape(-1, 3)
    if pts.numel():
        lo = pts.amin(dim=0).numpy()
        hi = pts.amax(dim=0).numpy()
        if not ((lo >= 0).all() and (hi < np.asarray(shape) - 1).all()):
            raise ValueError("CT depth profile extends outside the supplied volume")


class Vol:
    """Gather exactly the requested stencil, including masked depth stacks."""
    def __init__(self, src):
        self.src = src
        self.fine = GPUChunkCache(src, 0, "cpu", 64)
        self.ctx = GPUChunkCache(src, 1, "cpu", 42)

    def sample(self, cache, zyx, ok):
        check_support(zyx, ok, self.src.shape(cache.level))
        out = torch.zeros(zyx.shape[:-1], dtype=torch.float32)
        pts = zyx[:, ok]
        if pts.numel():
            keys = cache.keys_for(pts, margin=0.)
            if len(keys) > cache.capacity:
                raise RuntimeError(
                    f"CT level {cache.level} requires {len(keys)} chunks in one request, "
                    f"exceeding cache capacity {cache.capacity}"
                )
            cache.ensure(keys)
            out[:, ok] = cache.sample(pts)
        return out
