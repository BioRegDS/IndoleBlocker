"""Shared output options for the revised Figure 1 scripts."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt


def export(fig, script):
    parser = argparse.ArgumentParser(description=f"Render {Path(script).stem}")
    parser.add_argument("--outdir", type=Path, default=Path("figures/revised/figure1"))
    parser.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"],
                        default=["png", "pdf", "svg"])
    options = parser.parse_args()
    options.outdir.mkdir(parents=True, exist_ok=True)
    try:
        for suffix in options.formats:
            path = options.outdir / f"{Path(script).stem}.{suffix}"
            fig.savefig(path, dpi=600, transparent=(suffix == "svg"))
            print(path)
    finally:
        plt.close(fig)
