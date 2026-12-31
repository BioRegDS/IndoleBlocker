"""Compose panels A–D and the separate candidate key."""
import matplotlib.pyplot as plt
import Figure4A
import Figure4B
import Figure4C
import Figure4D
import Figure4_key as key
from panel_utils import SIZE, export


def main():
    height = 2*SIZE[1] + key.HEIGHT
    fig = plt.figure(figsize=(2*SIZE[0], height))
    frac = SIZE[1]/height
    for i, panel in enumerate([Figure4A, Figure4B, Figure4C, Figure4D]):
        x, y, w, h = panel.BOX
        bottom = 1 - (1 + i//2)*frac
        panel.draw(fig.add_axes([(i%2+x)/2, bottom+y*frac, w/2, h*frac]))
    key.draw(fig.add_axes([0, 0, 1, key.HEIGHT/height]))
    export(fig, __file__)


if __name__ == "__main__":
    main()
