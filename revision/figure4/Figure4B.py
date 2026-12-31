"""Screening landscape with reference compounds at their midranks."""
from panel_utils import BLUE, standalone, title
from screening import library, references

TITLE = "B  Virtual-screening landscape"
BOX = (.18, .17, .78, .735)


def draw(ax):
    title(ax, TITLE)
    rows = library()
    ax.scatter([r["mean_rank"] for r in rows], [r["mean"] for r in rows],
               s=6, c=BLUE, alpha=.32, edgecolors="none", label="Screened IFRA compounds")
    for i, r in enumerate(references(rows), 1):
        rank = r["mean_rank"]
        ax.scatter(rank, r["mean"], s=53, color=f"C{i}", edgecolors="black", lw=.85,
                   label=f"{r['positive_control_name']} ({rank:g})", zorder=3)
    ax.legend(loc="upper right", fontsize=8.7, frameon=False, handletextpad=.4)
    ax.set(xlim=(-75, 2575), xlabel="Rank among screened IFRA compounds",
           ylabel="Mean predicted pIC₅₀")


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
