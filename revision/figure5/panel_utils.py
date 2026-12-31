"""Plot settings and inputs shared by the Figure 5 scripts."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = (5.6, 3.95)
BLUE = "#1f77b4"


def read_csv(name):
    with (HERE / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=12, weight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)


def export(fig, script):
    parser = argparse.ArgumentParser(description=Path(script).stem)
    parser.add_argument("--outdir", type=Path, default=Path("figures/revised/figure5"))
    parser.add_argument("--formats", choices=["png", "pdf", "svg"], nargs="+",
                        default=["png", "pdf", "svg"])
    args = parser.parse_args()
    args.outdir.mkdir(exist_ok=True, parents=True)
    for ext in args.formats:
        file = args.outdir / f"{Path(script).stem}.{ext}"
        fig.savefig(file, dpi=600, transparent=(ext == "svg"))
    plt.close(fig)


def standalone(draw, box, script, size=SIZE):
    fig = plt.figure(figsize=size)
    draw(fig.add_axes(box))
    export(fig, script)
