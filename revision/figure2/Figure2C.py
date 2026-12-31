"""Paired changes in receptor-specific RMSE for the two GBR fits."""
import numpy as np
from panel_utils import BLUE, MODELS, measurements, standalone, title

BOX = (.16, .235, .80, .65)
TITLE = "C  Receptor-wise AAC improvement"


def differences():
    receptors, errors = measurements()
    names = np.unique(receptors)
    rmse = np.array([np.sqrt(errors[receptors == name].mean(axis=0)) for name in names])
    return names, rmse[:, MODELS.index("A_GBR")] - rmse[:, MODELS.index("C_GBR")]


def draw(ax):
    title(ax, TITLE)
    names, delta = differences()
    ax.axhline(0, color=BLUE, ls="--", lw=1.2)
    ax.bar(range(len(names)), delta, color=BLUE, width=.68)
    ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=9)
    ax.set(ylim=(-.51, .055), ylabel="ΔRMSE (AAC − antagonist only)", xlabel="Held-out receptor")
    ax.text(.97, .045, f"{sum(delta < 0)}/{len(names)} receptors improved",
            ha="right", weight="bold", fontsize=9, transform=ax.transAxes)


if __name__ == "__main__":
    standalone(draw, BOX, __file__)
