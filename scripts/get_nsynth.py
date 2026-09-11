"""Download the NSynth test split and build a balanced subset.

    python scripts/get_nsynth.py --families keyboard brass string synth_lead --per-family 200

The test split (jsonwav) is ~ 300 MB. Pass --root to reuse an already extracted copy.
"""
import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_detective.data import build_nsynth_subset, build_library, DATA_DIR, DEFAULT_FAMILIES  # noqa: E402

URL = "http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=None, help="extracted nsynth folder (contains examples.json)")
    ap.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES)
    ap.add_argument("--per-family", type=int, default=200)
    args = ap.parse_args()
    root = Path(args.root) if args.root else None
    if root is None:
        raw = DATA_DIR / "nsynth_raw"
        raw.mkdir(parents=True, exist_ok=True)
        tgz = raw / "nsynth-test.jsonwav.tar.gz"
        if not tgz.exists():
            print("downloading", URL)
            urllib.request.urlretrieve(URL, tgz)
        if not (raw / "nsynth-test").exists():
            print("extracting")
            with tarfile.open(tgz) as t:
                t.extractall(raw)
        root = raw / "nsynth-test"
    df = build_nsynth_subset(root, args.families, args.per_family)
    print(df.groupby("family").size())
    build_library()
    print("library rebuilt")


if __name__ == "__main__":
    main()
