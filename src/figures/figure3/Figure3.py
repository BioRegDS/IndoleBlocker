"""Assemble Figure 3 from the independent panel drawing functions."""
import matplotlib.pyplot as plt
import Figure3A
import Figure3B
import Figure3C
from panel_utils import SIZE, export


def main():
    fig = plt.figure(figsize=(2*SIZE[0], 2*SIZE[1]))
    for i, panel in enumerate([Figure3A, Figure3B]):
        x, y, w, h = panel.BOX
        panel.draw(fig.add_axes([(i+x)/2, (1+y)/2, w/2, h/2]))
    x, y, w, h = Figure3C.BOX
    Figure3C.draw(fig.add_axes([x, y/2, w, h/2]))
    export(fig, __file__)


if __name__ == "__main__":
    main()
