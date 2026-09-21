"""Tables and plots from an evaluation CSV.

    python scripts/plot_results.py results/eval_synthetic_b2000.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_detective.evaluate import summarize, paired_tests  # noqa: E402
from synth_detective.params import PARAM_NAMES  # noqa: E402


def main():
    csv = Path(sys.argv[1])
    df = pd.read_csv(csv)
    out = csv.with_suffix("")
    summ = summarize(df)
    summ.to_csv(f"{out}_summary.csv")
    print(summ.to_string())
    methods = sorted(df["method"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    df.boxplot(column="best_loss", by="method", ax=axes[0]); axes[0].set_title("best loss per method")
    df.boxplot(column="seconds", by="method", ax=axes[1]); axes[1].set_title("wall clock seconds")
    df.groupby("method")["success"].mean().reindex(methods).plot.bar(ax=axes[2]); axes[2].set_title("success rate")
    plt.suptitle(csv.name); plt.tight_layout()
    plt.savefig(f"{out}_overview.png", dpi=120)

    if "err_mean" in df.columns:
        err = df.groupby("method")[[f"err_{k}" for k in PARAM_NAMES]].mean().T
        err.index = PARAM_NAMES
        ax = err.plot.bar(figsize=(12, 4)); ax.set_ylabel("mean abs error (0-1 units)"); ax.set_title("parameter error by method")
        plt.tight_layout(); plt.savefig(f"{out}_param_error.png", dpi=120)
        for metric in ["best_loss", "err_mean"]:
            t = paired_tests(df, metric)
            t.to_csv(f"{out}_tests_{metric}.csv", index=False)
            print(f"\n{metric}\n", t.to_string(index=False))
    print("plots saved next to", csv)


if __name__ == "__main__":
    main()
