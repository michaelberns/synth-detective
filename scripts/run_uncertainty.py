"""Repeat the search with several seeds per target and relate parameter spread to error.

    python scripts/run_uncertainty.py --method hybrid --n 10 --seeds 5 --budget 1500
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_detective.synth import Synth  # noqa: E402
from synth_detective.evaluate import select_targets, RESULTS_DIR  # noqa: E402
from synth_detective.uncertainty import multi_seed, uncertainty_report, spread_vs_error  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="hybrid")
    ap.add_argument("--loss", default="mss")
    ap.add_argument("--targets", default="synthetic")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=1500)
    args = ap.parse_args()
    synth = Synth()
    reports = []
    for name, audio, truth in select_targets(args.targets, args.n):
        params, losses, _ = multi_seed(args.method, synth, audio, args.loss, args.budget, range(args.seeds))
        rep = uncertainty_report(params, losses, truth)
        rep.insert(0, "target", name)
        reports.append(rep)
        print(name, "\n", rep[["param", "std", "trust"] + (["mean_abs_error"] if truth is not None else [])].to_string(index=False))
    RESULTS_DIR.mkdir(exist_ok=True)
    all_rep = pd.concat(reports, ignore_index=True)
    all_rep.to_csv(RESULTS_DIR / f"uncertainty_{args.targets}_{args.method}.csv", index=False)
    if "mean_abs_error" in all_rep.columns:
        corr = spread_vs_error(reports)
        corr.to_csv(RESULTS_DIR / f"uncertainty_{args.targets}_{args.method}_corr.csv", index=False)
        print("\n=== does spread predict error? (Spearman rho between std and error) ===")
        print(corr.to_string(index=False))


if __name__ == "__main__":
    main()
