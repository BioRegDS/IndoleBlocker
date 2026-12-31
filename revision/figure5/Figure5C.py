"""Selected contextual examples, one from each of grades A, B and C."""
from grades import GROUPS, group_rows
from panel_utils import SIZE, standalone, title

TITLE = "C  Representative contextual annotations"
BOX = (.06, .045, .90, .84)
WIDE = (2*SIZE[0], SIZE[1])
EXAMPLES = [
    ("86209", "Inhibited human OR responses to hexanoic acid.\n"
              "Sensory tests also reported malodor suppression.\n"
              "US9526680B2 and JP2016187557A"),
    ("12284886", "Sensory and headspace tests evaluated malodor\n"
                 "reduction for isovaleric acid and nonenal.\n"
                 "WO2019130207A1"),
    ("107166", "Listed as a malodor reduction material based on\n"
               "a calculated value in a patent disclosure.\n"
               "CA2959434C"),
]


def draw(ax):
    title(ax, TITLE)
    ax.axis("off")
    rows = {r["pubchem_cid"]: r for r in group_rows(GROUPS[0])}

    def label(x, y, text, **style):
        ax.text(x, y, text, va="center", transform=ax.transAxes, **style)

    for x, heading in zip((.01, .26, .466, .55),
                          ("Candidate", "Prediction", "Grade", "Contextual evidence")):
        label(x, .94, heading, fontsize=10.4, weight="bold",
              ha="center" if heading == "Grade" else "left")
    for i, (cid, description) in enumerate(EXAMPLES):
        row = rows[cid]
        y = .77 - i*.263
        label(.01, y, f"{row['pubchem_title']}\nRank {float(row['mean_rank']):g}",
              fontsize=9.7, linespacing=1.35)
        label(.26, y, f"Mean pIC₅₀ = {float(row['mean']):.3f}\nMin pIC₅₀ = {float(row['min']):.3f}",
              fontsize=9.5, linespacing=1.35)
        label(.466, y, row["audit_grade"], fontsize=13, weight="bold", ha="center",
              bbox=dict(boxstyle="circle,pad=.35", fc="white", ec="#555555", lw=1.1))
        label(.55, y, description, fontsize=9.3, linespacing=1.3)
        if i < 2:
            ax.plot([.01, .995], [y-.1315]*2, transform=ax.transAxes,
                    color=["#b6cfdf", "#f4c99d"][i], lw=.9)
    label(.01, .033, "These annotations do not establish inhibition of indole responses in the studied mouse receptor panel.",
          fontsize=9, style="italic")


if __name__ == "__main__":
    standalone(draw, BOX, __file__, WIDE)
