"""Plot the loss curves of the four 8k recovery runs, one figure per training stage.

Reads results/stage{1,2}/8k-<method>.json (written by the training notebooks) and writes
results/losses/stage1_loss.png and results/losses/stage2_loss.png.

Lines   = training loss: the loss of a single batch (512 tokens), logged every 100 steps,
          smoothed with a centred moving average. All methods saw the same batches in the same order.
Circles = held-out loss (32,768 tokens of the FineWeb-2 test split). It was only measured
          before and after each run, so there is no held-out curve in between.

Usage:
  python scripts/plot_losses.py [--window 11]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

METHODS = [  # file name, label, colour
    ("mean", "Mean", "#257de0"),
    ("subword-average", "Subword average", "#f47230"),
    ("focus", "FOCUS", "#00b894"),
    ("tokalign", "TokAlign", "#6a4ce2"),
]
STAGES = {
    1: ("Stage 1: only the 8,000 new embedding rows are trained", [4, 5, 6, 8, 10, 15, 20]),
    2: ("Stage 2: LoRA + new embedding rows", [3.5, 4, 4.5, 5, 5.5]),
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def plot_stage(stage, window, out_dir):
    title, ticks = STAGES[stage]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    handles = []
    for name, label, color in METHODS:
        run = json.loads(Path(f"results/stage{stage}/8k-{name}.json").read_text(encoding="utf-8"))
        history = pd.DataFrame(run["history"])
        x = history["targets"] / 1e6
        smooth = history["batch_loss"].rolling(window, center=True, min_periods=1).mean()
        ax.plot(x, smooth, color=color, lw=2)
        before, after = run["validation_before"], run["validation_after"]
        ax.plot([0, run["seen"] / 1e6], [before, after], "o", color=color, ms=8,
                mec="white", mew=1.5, clip_on=False, zorder=5)
        handles.append(Line2D([], [], color=color, lw=2, marker="o", mec="white", ms=8,
                              label=f"{label}: {before:.2f} → {after:.2f}"))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0, 10)
    ax.set_xlabel("Training tokens in this stage (millions)", color=MUTED)
    ax.set_ylabel("Loss per token (log scale)", color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    legend = ax.legend(handles=handles, title="Held-out loss, before → after", frameon=True, facecolor="white",
                       edgecolor="none", framealpha=1,
                       labelcolor=INK, loc="upper right")
    legend.get_title().set_color(MUTED)
    fig.text(0.01, 0.01, f"Lines: training loss (moving average of {window} logged batches). "
             "Circles: held-out loss, measured only before and after the run.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = out_dir / f"stage{stage}_loss.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window", type=int, default=11, help="moving-average width, in logged batches")
    args = parser.parse_args()
    out = Path("results/losses")
    out.mkdir(parents=True, exist_ok=True)
    for s in STAGES:
        plot_stage(s, args.window, out)
