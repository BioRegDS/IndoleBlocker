"""Assemble the four panels from the current Python sources."""
import matplotlib.pyplot as plt
import Figure2A
import Figure2B
import Figure2C
import Figure2D
from panel_utils import SIZE, export


def main():
    fig = plt.figure(figsize=(2 * SIZE[0], 2 * SIZE[1]))
    for i, panel in enumerate([Figure2A, Figure2B, Figure2C, Figure2D]):
        x, y, w, h = panel.BOX
        panel.draw(fig.add_axes([(i % 2 + x)/2, (1 - i//2 + y)/2, w/2, h/2]))
    export(fig, __file__)


if __name__ == "__main__":
    main()
