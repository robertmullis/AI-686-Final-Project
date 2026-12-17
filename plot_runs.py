import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")  # save to files, no window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

RUNS_DIR = "runs"


def plot_run(run_dir):
    """Loss curves and valid WER for one run, saved as curves.png in its folder."""
    log = pd.read_csv(f"{run_dir}/log.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(log["epoch"], log["train_loss"], marker="o", label="train loss")
    if "valid_loss" in log.columns:
        ax1.plot(log["epoch"], log["valid_loss"], marker="o", label="valid loss")
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("CTC loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    best = log.loc[log["valid_wer"].idxmin()]
    ax2.plot(log["epoch"], log["valid_wer"], marker="o", color="tab:green")
    ax2.scatter([best["epoch"]], [best["valid_wer"]], s=120, facecolors="none", edgecolors="black",
                label=f"best: {best['valid_wer']:.2f}% (epoch {int(best['epoch'])})")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("WER (%)")
    ax2.set_title("Validation WER")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(os.path.basename(os.path.normpath(run_dir)), fontsize=9)
    fig.tight_layout()
    out = f"{run_dir}/curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def plot_comparison(run_dirs, out=f"{RUNS_DIR}/valid_wer_comparison.png"):
    """Validation WER per epoch for several runs on one chart."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for run_dir in run_dirs:
        log = pd.read_csv(f"{run_dir}/log.csv")
        name = os.path.basename(os.path.normpath(run_dir))
        ax.plot(log["epoch"], log["valid_wer"], marker=".", label=name)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation WER (%)")
    ax.set_title("Validation WER by run")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    # python plot_runs.py                -> every run in runs/
    # python plot_runs.py runs/<folder>  -> only the given run folder(s)
    dirs = sys.argv[1:] or sorted(glob.glob(f"{RUNS_DIR}/*/"))
    dirs = [d for d in dirs if os.path.exists(f"{d}/log.csv")]
    for d in dirs:
        plot_run(d)
    if len(dirs) > 1:
        plot_comparison(dirs)