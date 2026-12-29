"""Write a synthetic input layout with a planar mesh and deterministic noise."""
import argparse
import itertools
from pathlib import Path
from compatibility import check_upstream
from correct import setup
from tests.inputs import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New case directory")
    args = parser.parse_args()
    check_upstream()
    args.output.mkdir(parents=True, exist_ok=False)
    generate(args.output)
    src, _, _, known, solve, _, _ = setup(args.output)
    for level in (0, 1):
        for key in itertools.product(*(range(n) for n in src.grid(level))):
            src.read(level, key)
    print("Synthetic format check only. CT values are random noise.")
    print("Wrote", args.output, "with", len(src.seen), "blocks,",
          known.sum(), "anchors and", solve.sum(), "targets.")


if __name__ == "__main__":
    main()
