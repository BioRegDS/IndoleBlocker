"""Leave-one-receptor-out correlations and nominal Fisher 95% intervals."""
import numpy as np
from association import deletions
from panel_utils import BLUE, SIZE, standalone, title

TITLE = "C  Leave-one-receptor-out sensitivity"
BOX = (.085, .18, .885, .70)
WIDE = (2*SIZE[0], SIZE[1])


def draw(ax):
    title(ax, TITLE)
    results = deletions()
    tests = [pair[0] for pair in results.values()]
    r = np.array([test.statistic for test in tests])
    limits = np.array([test.confidence_interval(.95) for test in tests]).T
    ax.errorbar(r, list(results), xerr=np.abs(limits-r), fmt="o", color=BLUE,
                ms=6, capsize=3, lw=1.25)
    ax.axvline(0, color=BLUE, ls="--", lw=1.1)
    ax.set(xlim=(-1.033, .05), ylim=(len(r)-.5, -.5), ylabel="Excluded receptor",
           xlabel="Pearson r after excluding one receptor")
    ax.tick_params(axis="y", labelsize=9)
    note = (f"All correlations negative\nr = {r.min():.3f} to {r.max():.3f}\n"
            f"Olfr740 excluded: BH-adjusted P = {results['Olfr740'][1]:.3f}")
    ax.text(.93, .06, note.replace("-", "−").replace("BH−", "BH-"), fontsize=9,
            ha="right", va="bottom", transform=ax.transAxes, linespacing=1.35)


if __name__ == "__main__":
    standalone(draw, BOX, __file__, WIDE)
