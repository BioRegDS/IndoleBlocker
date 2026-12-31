"""Leave-one-receptor-out design. Receptor order follows the submitted diagram."""
from matplotlib.patches import Rectangle
from panel_utils import standalone, title

BOX = (.025, .035, .95, .85)
TITLE = "A  Leave-one-receptor-out cross-validation"
ORDER = [738, 740, 741, 742, 739, 744, 746, 743, 748, 749]
TRAIN, TEST = "#d8e4bc", "#e6b8b7"


def draw(ax):
    title(ax, TITLE)
    ax.set(xlim=(-1.85, 10.12), ylim=(0, 10))
    ax.axis("off")

    def label(x, y, text, size=9, align="center"):
        ax.text(x, y, text, fontsize=size, va="center", ha=align)

    def cell(x, y, color, width=.95, height=.73):
        ax.add_patch(Rectangle((x, y), width, height, fc=color, ec="#999999", lw=.5))

    label(5, 9.45, "10 receptors", 9.5)
    for j, receptor in enumerate(ORDER):
        ax.add_patch(Rectangle((j, 7.95), 1, 1, fill=False, lw=.65))
        label(j + .5, 8.45, f"Olfr{receptor}", 7.35)
    for held, y in [(0, 6.64), (1, 5.62), (2, 4.60), (9, 2.63)]:
        label(-.14, y + .365, f"Iteration {held + 1}", 8.2, "right")
        for j in range(10):
            cell(j + .025, y, TEST if j == held else TRAIN)
    label(-.86, 4, "⋯", 15)
    for x, color, text in [(1.0, TRAIN, "Training receptors (9)"), (6.2, TEST, "Test receptor (1)")]:
        cell(x, 1.73, color, .62, .48)
        label(x + .8, 1.97, text, 8.6, "left")
    label(4.45, .67, "Train on 9 receptors → Test on the left-out (unseen) receptor\n"
                    "Repeat for all 10 receptors", 9.3)


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
