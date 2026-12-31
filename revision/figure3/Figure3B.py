"""Receptor isoleucine fractions and compound-centered responses."""
import numpy as np
from association import association
from panel_utils import BLUE, standalone, title

TITLE = "B  Isoleucine fraction vs response"
BOX = (.17, .18, .77, .70)
# Label offsets in points, keyed by receptor number.
OFFSETS = {738: (6, -8), 739: (4, 5), 740: (6, 3), 741: (-36, -3),
           742: (-36, -4), 743: (-36, -7), 744: (-36, 4), 746: (-12, 6),
           748: (5, -13), 749: (4, 4)}


def draw(ax):
    title(ax, TITLE)
    names, x, y, pearson, bh, spearman = association()
    ax.scatter(x, y, s=40, color=BLUE, zorder=3)
    domain = np.array([x.min(), x.max()])
    ax.plot(domain, np.polyval(np.polyfit(x, y, 1), domain), "--", color=BLUE, lw=1.4)
    for name, xx, yy in zip(names, x, y):
        ax.annotate(name, (xx, yy), xytext=OFFSETS[int(name[4:])],
                    textcoords="offset points", fontsize=8.5)
    stats = (f"Pearson r = {pearson.statistic:.3f}, P = {pearson.pvalue:.5f}\n"
             f"BH-adjusted P = {bh:.4f}\n"
             f"Spearman ρ = {spearman.statistic:.3f}, P = {spearman.pvalue:.5f}")
    ax.text(.98, .97, stats.replace("= -", "= −"), transform=ax.transAxes,
            ha="right", va="top", fontsize=8.6, linespacing=1.32)
    ax.set(xlabel="Isoleucine fraction", ylabel="Blocker-adjusted response",
           xlim=(.072, .1085), ylim=(-.79, .61))
    ax.tick_params(axis="x", labelsize=8.7)


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
