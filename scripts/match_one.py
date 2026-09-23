"""Match a single wav file or library sample from the command line and save a preset.

    python scripts/match_one.py data/synthetic/synth_0003.wav --method hybrid --budget 2000
    python scripts/match_one.py --search "brass C4" --method hybrid
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from synth_detective.synth import Synth  # noqa: E402
from synth_detective.data import load_audio, load_library, search_library, get_target, save_audio  # noqa: E402
from synth_detective.pipeline import run_method  # noqa: E402
from synth_detective.params import describe_params  # noqa: E402
from synth_detective.losses import all_distances  # noqa: E402
from synth_detective.presets import preset_dict, save_preset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="?", default=None)
    ap.add_argument("--search", default=None, help="library search query, first hit is used")
    ap.add_argument("--method", default="hybrid")
    ap.add_argument("--loss", default="mss")
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--align", action="store_true")
    args = ap.parse_args()
    if args.search:
        hits = search_library(load_library(), query=args.search)
        if hits.empty:
            sys.exit("no library sample matches that search")
        print(f"{len(hits)} hits, using {hits.iloc[0]['name']}")
        target, name = get_target(hits.iloc[0], align=args.align), hits.iloc[0]["name"]
    else:
        target, name = load_audio(args.wav, align=args.align), Path(args.wav).stem
    synth = Synth()
    res = run_method(args.method, synth, target, loss=args.loss, budget=args.budget, seed=args.seed)
    print(f"\nbest {args.loss} = {res.best_loss:.4f} after {res.renders} renders in {res.seconds:.1f}s")
    print(describe_params(res.best_params))
    audio = synth(res.best_params)[0]
    print("distances:", all_distances(audio, target))
    out = Path("results") / f"match_{name}_{args.method}.wav"
    save_audio(out, audio)
    p = save_preset(preset_dict(res.best_params, f"{name}_{args.method}", name, args.loss, res.best_loss, method=args.method))
    print("saved", out, "and", p)


if __name__ == "__main__":
    main()
