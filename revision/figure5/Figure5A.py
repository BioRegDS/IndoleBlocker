"""One dot per compound. Stacking preserves tied midranks."""
from collections import Counter
import numpy as np
from grades import GRADES, GROUPS, group_rows
from panel_utils import standalone, title

TITLE = "A  Annotations across the top 50"
BOX = (.35, .18, .62, .70)
LABELS = ["OR inhibition", "Sensory suppression", "Malodor patent",
          "Related activity", "No qualifying evidence"]


def draw(ax):
    title(ax, TITLE)
    freq = Counter((r["audit_grade"], float(r["mean_rank"])) for r in group_rows(GROUPS[0]))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#c9dbe2", linewidth=.8)
    for (grade, rank), number in freq.items():
        i = GRADES.index(grade)
        offsets = (np.arange(number) - (number - 1)/2) * .15
        ax.scatter([rank]*number, i+offsets, s=26, color=f"C{i}", lw=.4, edgecolors="white")
    ax.set_yticks(range(5), [f"{g}  {s}" for g, s in zip(GRADES, LABELS)], fontsize=8.4)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set(xlim=(-.5, 51.5), ylim=(4.57, -.44), xlabel="Virtual-screening rank",
           ylabel="Annotation grade")


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
