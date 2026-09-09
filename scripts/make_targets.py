"""Render the synthetic target set and build the sample library index.

    python scripts/make_targets.py --n 1000 --seed 1234
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_detective.data import make_synthetic_targets, build_library  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-features", action="store_true", help="skip pitch/brightness analysis when indexing")
    args = ap.parse_args()
    df = make_synthetic_targets(args.n, args.seed)
    print(f"rendered {len(df)} synthetic targets")
    lib = build_library(with_features=not args.no_features)
    print(f"library indexed: {len(lib)} samples -> data/library.csv")
    print(lib.head())


if __name__ == "__main__":
    main()
