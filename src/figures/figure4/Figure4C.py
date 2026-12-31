"""Reference ranks, one-sided tests and exploratory top-40% analysis."""
from panel_utils import BLUE, standalone, title
from screening import library, references, rank_tests

TITLE = "C  Previously reported blocker rankings"
BOX = (.215, .17, .74, .735)


def draw(ax):
    title(ax, TITLE)
    rows = library()
    stats = rank_tests(rows)
    refs = references(rows)
    ax.axvspan(0, stats["threshold"], color=BLUE, alpha=.10)
    ax.axvline(stats["threshold"], color=BLUE, ls="--", lw=1.3)
    ax.scatter([r["mean_rank"] for r in refs], range(len(refs)), color=BLUE,
               s=62, edgecolor="black", linewidth=.8)
    ax.set_yticks(range(len(refs)), [r["positive_control_name"] for r in refs], fontsize=9)
    ax.set(ylim=(3.2, -.2), xlim=(0, 2520), xlabel="Rank among screened IFRA compounds")
    ax.text(.445, .80, "Permutation tests", weight="bold", transform=ax.transAxes, fontsize=9.4)
    ax.text(.445, .76, f"Mean rank: P = {stats['mean']:.4f}\nMedian rank: P = {stats['median']:.4f}",
            transform=ax.transAxes, fontsize=9, va="top", linespacing=1.35)
    ax.text(.445, .42, "Top 40% (post hoc)", weight="bold", transform=ax.transAxes, fontsize=9.4)
    ax.text(.445, .38, f"{stats['hits']}/{len(refs)} references (expected {stats['expected']:.2f})\n"
            f"Permutation P = {stats['permutation']:.4f}\nHypergeometric P = {stats['exact']:.4f}",
            transform=ax.transAxes, fontsize=9, va="top", linespacing=1.4)


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
