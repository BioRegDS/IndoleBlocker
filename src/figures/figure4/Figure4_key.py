"""Candidate labels follow the display order in the source ranking table."""
from panel_utils import standalone
from screening import candidates

HEIGHT = 2.23
BOX = (0, 0, 1, 1)


def draw(ax):
    ax.axis("off")
    ax.text(.035, .89, "Candidate key", weight="bold", fontsize=11)
    ax.text(.965, .89, "D: midrank beside each label; ORs with predicted pIC₅₀ ≥ 4 beside each bar",
            fontsize=9, ha="right")
    for i, r in enumerate(candidates()):
        x = .035 if i < 7 else .584
        y = .74 - .111*(i % 7)
        ax.text(x, y, f"Comp{i+1}", weight="bold", fontsize=8.3)
        ax.text(x+.065, y, r["pubchem_title"], fontsize=8.3)


if __name__ == "__main__":
    standalone(draw, BOX, __file__, (12, HEIGHT))
