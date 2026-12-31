"""Show every compound tied at the tenth position."""
from panel_utils import BLUE, standalone, title
from screening import candidates

TITLE = "D  Top 10 candidates including ties"
BOX = (.18, .17, .78, .735)
LEFT = 4.20


def draw(ax):
    title(ax, TITLE)
    rows = candidates()
    y = range(len(rows))
    ax.barh(y, [r["mean"]-LEFT for r in rows], left=LEFT, color=BLUE, height=.73)
    ax.set_yticks(y, [f"Comp{i+1}  ({r['mean_rank']:g})" for i, r in enumerate(rows)], fontsize=8.4)
    for i, row in enumerate(rows):
        ax.text(row["mean"]+.002, i, f"{row['mean']:.3f} ({row['ge4']}/10)", va="center", fontsize=8.6)
    ax.set(xlim=(LEFT, 4.355), ylim=(len(rows)-.4, -.6), xlabel="Mean predicted pIC₅₀")
    ax.set_xticks([4.20, 4.23, 4.26, 4.29, 4.32, 4.35])


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
