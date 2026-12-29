"""Opt-in CPU31 operator for the compact CPU path, Linux x86-64."""
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

PINS = {
    "cpu25/kern.cpp": "a07f62e6059b5ac46399639ce0dee8029bfb76499e112931351b63d2b2e2f5c9",
    "cpu25/schnell.py": "411fe1d7d5395f6b7c771e3d507214406bf423878d93248ecd60c4f31cb73576",
    "cpu25/__init__.py": "b923af70578555d8ee06a9cda57c65e72e491456eccd6d065e9829cdfcd3e3f5",
}
def require(test, message):
    if not test:
        raise ValueError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def select():
    root=Path(__file__).resolve().parent
    for name,pin in PINS.items():
        require(sha(root/name)==pin, f"Unexpected CPU wrapper: {name}")
    from cpu25 import schnell
    require(Path(schnell.__file__).resolve()==root/"cpu25"/"schnell.py", "Use a fresh Python process")
    return schnell

@lru_cache(maxsize=1)
def build():
    require(sys.platform.startswith("linux") and sys.maxsize>2**32,"64-bit Linux required")
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"bp31.so"
        source=Path(__file__).with_name("sparse.cpp")
        subprocess.run(["g++","-std=c++17","-ffp-contract=off","-fno-fast-math","-fopenmp",
                        "-march=native","-O3","-fPIC","-shared",str(source),"-o",str(path)],check=True)
        op=ct.CDLL(str(path))
        native=getattr(op,"pass")
        native.argtypes=[ct.c_void_p]*4+[ct.c_int]*6+[ct.c_float]*5+[ct.c_void_p]
        native.restype=ct.c_int
        for f in (op.last_bytes,op.last_spans):
            f.argtypes=[]
            f.restype=ct.c_int64
        return op

@contextmanager
def use_sparse(wrapper):
    """For one dedicated inference process. Keep the CPU25 checks and fallback."""
    op=build()
    with patch.object(wrapper,"func",getattr(op,"pass")):
        yield op
