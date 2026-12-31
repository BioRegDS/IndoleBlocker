"""Plot settings and inputs shared by the Figure 2 scripts."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = (5.6, 3.95)
BLUE = "#1f77b4"
ALGORITHMS = ("RF", "SVR", "Ridge", "GBR")
MODELS = [f"{rep}_{alg}" for rep in ("C", "ID", "E", "A") for alg in ALGORITHMS]


def read_csv(name):
    with (HERE / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def measurements():
    rows = read_csv("loro_predictions.csv")
    receptors = np.array([row["receptor"] for row in rows])
    y = np.array([float(row["pIC50"]) for row in rows])
    pred = np.array([[float(row[m]) for m in MODELS] for row in rows])
    return receptors, (pred - y[:, None]) ** 2


def pooled_rmse():
    return np.sqrt(measurements()[1].mean(axis=0))


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=12, weight="bold", pad=9)
    ax.spines[["top", "right"]].set_visible(False)


def export(fig, script):
    parser = argparse.ArgumentParser(description=Path(script).stem)
    parser.add_argument("--outdir", type=Path, default=Path("figures/revised/figure2"))
    parser.add_argument("--formats", choices=["png", "pdf", "svg"], nargs="+",
                        default=["png", "pdf", "svg"])
    args = parser.parse_args()
    args.outdir.mkdir(exist_ok=True, parents=True)
    for ext in args.formats:
        file = args.outdir / f"{Path(script).stem}.{ext}"
        fig.savefig(file, dpi=600, transparent=(ext == "svg"))
    plt.close(fig)


def standalone(draw, box, script):
    fig = plt.figure(figsize=SIZE)
    draw(fig.add_axes(box))
    export(fig, script)
