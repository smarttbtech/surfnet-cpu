"""Run generated tests in isolated processes, without data files or weights."""
import os
import subprocess
import sys
from compatibility import check_upstream


def main():
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    check_upstream()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for test in ("inputs", "sampling", "messages", "packing", "sparse", "paired", "summary", "geometry"):
        print(f"\n--- {test} ---", flush=True)
        subprocess.run([sys.executable, "-B", "-m", "tests." + test], env=env, check=True)
    print("All generated checks passed.")


if __name__ == "__main__":
    main()
