"""Run every method on a target set with the same render budget.

    python scripts/run_eval.py --targets synthetic --n 20 --budget 2000 --methods ga gd hybrid --losses mss
    python scripts/run_eval.py --targets nsynth --n 50 --budget 2000
    python scripts/run_eval.py --targets search --query "bright saw" --n 5

Output: results/eval_<targets>_b<budget>.csv plus a printed summary and paired tests.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_detective.evaluate import run_evaluation, summarize, paired_tests  # noqa: E402
from synth_detective.losses import LOSS_NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="synthetic", choices=["synthetic", "nsynth", "clips", "all", "search"])
    ap.add_argument("--query", default="")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--methods", nargs="+", default=["ga", "gd", "hybrid"])
    ap.add_argument("--losses", nargs="+", default=["mss", "logmel"], choices=LOSS_NAMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--pitch-seed", action="store_true", help="seed gradient starts from a pitch tracker")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    if args.targets == "search":
        from synth_detective.evaluate import select_targets  # noqa
    df = run_evaluation(args.methods, args.losses, args.targets, args.n, args.budget, args.seeds,
                        out_csv=args.out, resume=not args.no_resume, pitch_seed=args.pitch_seed)
    print("\n=== summary (mean per loss/method) ===")
    print(summarize(df).to_string())
    for metric in ["best_loss"] + (["err_mean"] if "err_mean" in df.columns else []):
        print(f"\n=== paired Wilcoxon tests on {metric} ===")
        print(paired_tests(df, metric).to_string())


if __name__ == "__main__":
    main()
