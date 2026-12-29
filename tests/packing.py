"""Compare the packed 13 channels with upstream. No trained model is used."""
import hashlib
import torch
from compact26 import CompactInference, build
from surfnet.infer.engine import Inference


def fingerprint(x):
    # Iterate in a common logical order without extra copies of the full tensor.
    h = hashlib.sha256()
    for channel in x[0]:
        h.update(channel.contiguous().numpy())
    return x.dtype, tuple(x.shape), h.hexdigest()


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.manual_seed(2613)
    # Isolate pure preprocessing, bypassing model construction and weight loading.
    obj = object.__new__(CompactInference)
    obj.packer = build()
    obj.packed = obj.fallback = 0
    for half, n, pix, step, sigma in [(48, 160, 1, 2., .75), (12, 80, 3, 1., 1.)]:
        side = n * pix
        kk = torch.arange(-half, half + 1, dtype=torch.float32)
        ok = torch.rand(side, side) > .3
        ct = torch.rand(len(kk), side, side) * 255. * ok
        off = torch.randn(n, n) * 10.
        absent = torch.full_like(off, torch.nan)
        mask = torch.rand(n, n) > .5
        empty = torch.zeros_like(mask)
        axis = torch.randn(2, n, n)
        args = (ct, ok, [off, absent, absent], [mask, empty, empty], axis,
                kk, step, sigma, half, pix)
        expected = fingerprint(Inference._inputs(obj, *args))
        packed = obj._inputs(*args)
        if not packed.is_contiguous(memory_format=torch.channels_last_3d):
            raise AssertionError("Expected channels-last memory format")
        if fingerprint(packed) != expected:
            raise AssertionError("Packed tensor differs from upstream")
        print("PASS packed", tuple(packed.shape), expected[2], flush=True)
        del packed
    if (obj.packed, obj.fallback) != (2, 0):
        raise AssertionError("Expected two native calls")


if __name__ == "__main__":
    run()
