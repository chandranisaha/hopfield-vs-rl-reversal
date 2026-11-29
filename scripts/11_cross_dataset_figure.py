"""Reversal-aligned choices of humans and rats next to the Q-learning and Hopfield models.

  * P(choose the new better arm) around every reversal, mean across subjects;
  * the same curve for each fitted model performing the task on the subject's own
    reversal schedule (simulations of script 09);
  * panel A humans, panel B rats.  In the rat task the better lever switches after
    8 correct choices in a row, so the trials just before a reversal are fixed by
    that rule and are shaded.

The script only plots: every curve is read from results/<dataset>_summary.json.

Requires: results/human_summary.json, results/rat_summary.json (script 09).
Outputs:  figures/fig11_cross_dataset.pdf, figures/fig11_cross_dataset.png
Usage:    python scripts/11_cross_dataset_figure.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hopfield_rl.experiments import FIGURES, RESULTS
from hopfield_rl.plotting import (DATA_COLOR, MODEL_COLORS, MUTED, panel_label, plt, save,
                                  set_style)

PANELS = [("human", "Humans"), ("rat", "Rats")]
MODELS = [("Q", "Q-learning"), ("HOP", "Hopfield")]
CRITERION = 8                                    # rat task: correct choices before a switch


def load_curves(dataset):
    """Offsets, data mean and simulated means saved by script 09."""
    path = os.path.join(RESULTS, f"{dataset}_summary.json")
    if not os.path.exists(path):
        sys.exit(f"missing {path}: run scripts/09_dataset_figures.py --dataset {dataset} first")
    with open(path) as f:
        summary = json.load(f)
    rc = summary["reversal_curves"]
    curves = {"data": np.array(rc["data_mean"], dtype=float)}
    for m, _ in MODELS:
        curves[m] = np.array(rc[f"sim_mean_{m}"], dtype=float)
    return np.array(rc["offsets"]), curves, summary["n_subjects"]


def main():
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.85), constrained_layout=True, sharey=True)
    for ax, (dataset, title), letter in zip(axes, PANELS, "AB"):
        offsets, curves, n = load_curves(dataset)
        keep = np.isfinite(curves["data"])
        x = offsets[keep]
        if dataset == "rat":
            ax.axvspan(-CRITERION - 1.5, -0.5, color=MUTED, alpha=0.15, lw=0)
            ax.text(-(CRITERION + 1) / 2, 0.62, "fixed by\nrule", ha="center", va="bottom",
                    fontsize=5.5, color=MUTED)
        for m, label in MODELS:
            ax.plot(x, curves[m][keep], color=MODEL_COLORS[m], lw=1.1, label=label)
        ax.plot(x, curves["data"][keep], color=DATA_COLOR, lw=1.3, label="data")
        ax.axvline(-0.5, color=MUTED, lw=0.8, ls=":")
        ax.axhline(0.5, color=MUTED, lw=0.5)
        ax.set(xlabel="trials from reversal", title=f"{title} (n = {n})",
               xlim=(x.min(), x.max()), ylim=(0, 1))
        panel_label(ax, letter)
    axes[0].set_ylabel("P(choose new better arm)")
    axes[0].legend(fontsize=5.5, loc="lower right", handlelength=1.4)
    save(fig, os.path.join(FIGURES, "fig11_cross_dataset"))


if __name__ == "__main__":
    main()
