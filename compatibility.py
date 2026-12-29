"""Check the upstream Python source tree used by the CPU adapter."""
from pathlib import Path
import hashlib

REVISION = "54435f432b755469c4214105037507f667dd18f9"
SHA256 = {
    "__init__.py": "3c821317eb945d7c9d3bfee103696c1d984e9af625347d27324f13d77cd3413d",
    "common/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "common/frames.py": "4f0aad56040469935b1d7e000fd154c6911b7b7455aa64608898e3f806ada955",
    "common/geometry.py": "7fde8771971ce93805a5aed8a0508361a777614988fccb4171f3f64e32aed8b4",
    "common/tifxyz.py": "bc2ff5ad3c2a764f62e8b0ee7128fa85e17206cc8003a88ff44497ca3b868105",
    "data/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "data/objects.py": "bd99fa072176984a775f1b3ed2619c69fefece51af41521d9f36d1a90d6a99c7",
    "data/sheet.py": "7b1d4d66979318f781acb0e0270fd6ee6ba74f00b8faeace04938c4b1fc0978e",
    "data/store.py": "cab7f50b79131fe8f504e120e1cdc0f87ffe4ea1115ec63a8340113693718f28",
    "infer/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "infer/bp.py": "9dc0dd44eb570f303ea0440b57ba4e597a40dfffec9d935fad6dc5c190a8051a",
    "infer/correct.py": "ae42bec679f6c82bd3a75d08be6414c65db5bc2eec97b21957e1a02740f5e87e",
    "infer/engine.py": "0851826b973a110735a90675fdbec5f7347fad72eee3bf5411148779df6e22b2",
    "infer/perturb.py": "30a91183aefb629ca6862df0ed584ea3edd3c1ebd124447ded672012dac3a551",
    "infer/surface.py": "dbd5cd77801c4186ed9c10ed21918bafa163820bad4be2615f45e385aac42f50",
    "model.py": "e133883c628bc460c4481cd1cd84be3862a00b48c8b6af17609d0a0ec5d52c61",
    "train/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "train/fields.py": "89d5c130ff6b3c59158f3b040c3ea7cdffd0c2165e505d34d04010d5c1bb1d1a",
    "train/intensity.py": "43ee0db883236fb3f4c58fb1a153f7f2e50f05e62426abeae427b3eaa18a5dda",
    "volume.py": "d660fa9692f04f23a6f4ecf5bf48e7843e9bbfc7ce6e552faa0506f0a05360d1",
}


def check_upstream():
    import surfnet
    root = Path(surfnet.__file__).resolve().parent
    for name, expected in SHA256.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected {path}. Use the SurfNet source tree at {REVISION}.")
