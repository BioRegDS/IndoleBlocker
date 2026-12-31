"""Repeat model selection for each permutation of the receptor features."""
import numpy as np
from panel_utils import BLUE, MODELS, pooled_rmse, read_csv, standalone, title

BOX = (.16, .235, .80, .65)
TITLE = "D  Permutation control"
BINS = 26


def test_statistic():
    scores = pooled_rmse()
    baseline = scores[MODELS.index("C_GBR")]
    # The first eight models use no sequence descriptors. Their scores are fixed.
    permuted = np.array([[float(row[m]) for m in MODELS[8:]]
                         for row in read_csv("permutation_rmse.csv")])
    best = np.minimum(scores[:8].min(), permuted.min(axis=1))
    count = np.count_nonzero(best <= scores.min())
    return best - baseline, scores.min() - baseline, (1 + count) / (1 + len(best))


def draw(ax):
    title(ax, TITLE)
    null, observed, p = test_statistic()
    ax.hist(null, bins=BINS, color=BLUE, edgecolor="black", linewidth=.55)
    ax.axvline(observed, color=BLUE, ls="--", lw=2)
    label = f"Observed ΔRMSE = {observed:.3f}\nEmpirical P = {p:.4f}".replace("-", "−")
    ax.text(.25, .94, label, va="top", transform=ax.transAxes, fontsize=9.5)
    ax.set(xlabel="ΔRMSE (best of 16 − antagonist-only GBR)", ylabel="Permutation count")


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
