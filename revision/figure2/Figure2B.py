"""Pooled out-of-fold RMSE for the sixteen models."""
import numpy as np
from panel_utils import ALGORITHMS, pooled_rmse, standalone, title

BOX = (.16, .225, .80, .66)
TITLE = "B  LORO-CV performance"
LABELS = ["Antagonist\nonly", "+ One-hot", "+ ESM-2", "+ AAC"]


def draw(ax):
    title(ax, TITLE)
    scores = pooled_rmse().reshape(4, 4)
    x = np.arange(4)
    for j, alg in enumerate(ALGORITHMS):
        ax.bar(x + (j - 1.5) * .18, scores[:, j], .18, label=alg, color=f"C{j}")
    i, j = np.unravel_index(scores.argmin(), scores.shape)
    ax.text(i + (j - 1.5) * .18, scores[i, j] + .035, f"{scores[i, j]:.3f}",
            ha="center", weight="bold", fontsize=9, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xticks(x, LABELS, fontsize=9)
    ax.set(ylim=(0, 1.15), ylabel="RMSE", xlabel="Receptor representation")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9, columnspacing=1.25)


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
