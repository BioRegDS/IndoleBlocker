"""Editable IFRA/PubChem workflow for the primary analysis."""
from matplotlib.patches import FancyBboxPatch
from panel_utils import standalone, title

TITLE = "A  IFRA/PubChem virtual-screening workflow"
BOX = (.035, .02, .95, .885)
STEPS = [
    ("IFRA-annotated fragrance chemicals\nfrom PubChem", "2,514 records", "#fce9d9"),
    ("Structure standardization\n(salts, normalization, canonical SMILES)", "2,500 compounds", "#c8daef"),
    ("Exclude patent and training overlaps\n(41 + 5 additional matches)", "2,454 unseen compounds", "#f2f2f2"),
    ("AAC features + GBR model\n(LORO-CV selected)", "Predict pIC₅₀ for 10 ORs", "#ebf1de"),
    ("Candidate ranking\n(mean pIC₅₀ across 10 ORs)", "Prioritize for experimental testing", "#dbeef4"),
]


def draw(ax):
    title(ax, TITLE)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    for i, (heading, subtitle, color) in enumerate(STEPS):
        y = 84 - 20.7*i
        ax.add_patch(FancyBboxPatch((.5, y), 55, 15.4, boxstyle="round,pad=0,rounding_size=2",
                                    fc=color, ec="black", lw=.65))
        ax.text(28, y+10, heading, ha="center", va="center", fontsize=8.6, weight="bold")
        ax.text(28, y+3.2, subtitle, ha="center", va="center", fontsize=8.6)
        if i < 4:
            ax.annotate("", (28, y-5.3), (28, y), arrowprops=dict(
                arrowstyle="-|>", color="black", shrinkA=0, shrinkB=0, lw=1.2))
    ax.add_patch(FancyBboxPatch((58, 10), 41.5, 73, boxstyle="round,pad=0,rounding_size=2.5",
                                fc="white", ec="black", ls="--", lw=.7))
    ax.text(60, 76, "Model details", weight="bold")
    ax.text(60, 72, "• Receptor representation: AAC\n  (20 amino acid fractions)\n"
            "• Estimator: Gradient Boosting\n  Regressor (GBR)\n"
            "• Training: 50 measurements\n  (12 antagonists, 10 ORs)\n"
            "• Validation: leave-one-receptor-\n  out cross-validation (LORO-CV)",
            va="top", fontsize=8.6, linespacing=1.27)
    ax.text(60, 29, "Output", weight="bold")
    ax.text(60, 25, "Predicted pIC₅₀ for each compound\nand receptor, and mean pIC₅₀\nacross the 10 receptors",
            va="top", fontsize=8.6, linespacing=1.3)


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
