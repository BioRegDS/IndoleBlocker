"""Compare grade counts and the paired frequency of grades A–C."""
import numpy as np
from grades import GRADES, GROUPS, counts, paired_test
from panel_utils import standalone, title

TITLE = "B  Annotation grade distribution"
BOX = (.155, .18, .81, .70)


def draw(ax):
    title(ax, TITLE)
    x = np.arange(len(GRADES))
    totals = []
    for j, group in enumerate(GROUPS):
        values = counts(group)
        totals.append(sum(values[:3]))
        bars = ax.bar(x+(j-.5)*.37, values, .36, label=group, color=f"C{j}")
        ax.bar_label(bars, padding=2, fontsize=9, weight="bold")
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9, columnspacing=1.1)
    note = (f"Grades A–C: {totals[0]}/50 vs {totals[1]}/50\n"
            f"Exact McNemar P = {paired_test():.2f}")
    ax.text(.04, .83, note, va="top", fontsize=9, transform=ax.transAxes, linespacing=1.35)
    ax.set_xticks(x, list(GRADES))
    ax.set(ylim=(0, 35), xlabel="Annotation grade", ylabel="Number of compounds")


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
