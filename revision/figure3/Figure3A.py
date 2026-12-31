"""Native feature importance of the 20 AAC variables in the fitted GBR."""
from panel_utils import BLUE, read_csv, standalone, title

TITLE = "A  Amino-acid composition importance"
BOX = (.17, .18, .77, .70)


def draw(ax):
    title(ax, TITLE)
    rows = sorted(read_csv("importance.csv"), key=lambda r: -float(r["native"]))
    labels = [r["aa"] for r in rows]
    importance = [float(r["native"]) for r in rows]
    bars = ax.bar(labels, importance, width=.73, color=BLUE)
    i = labels.index("I")
    bars[i].set_hatch("//")
    bars[i].set_edgecolor("black")
    bars[i].set_linewidth(0)
    ax.annotate("Isoleucine", (i, importance[i]+.003), (i+2, importance[i]+.035),
                fontsize=9.5, arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.set(xlabel="Amino acid", ylabel="GBR feature importance", ylim=(0, .48))
    ax.tick_params(axis="x", labelsize=9)


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
