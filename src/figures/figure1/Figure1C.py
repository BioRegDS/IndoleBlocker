"""Figure 1C. Missing pairs remain white."""
from pathlib import Path
import csv
from export_panel import export
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).with_name("Figure1_data.csv")
TITLE = "C  Antagonist–receptor activity"
PALETTE = 'viridis'
PLOT = [.20,.23,.70,.66]
COLORBAR = [.92,.23,.025,.66]

def draw(ax,bar):
    with DATA.open(encoding='utf-8') as f:
        records = list(csv.DictReader(f))
    receptors = sorted({r['receptor'] for r in records})
    compounds = sorted({r['Comp'] for r in records},key=lambda x:int(x[4:]))
    matrix = np.full((len(compounds),len(receptors)),np.nan)
    for r in records:
        pos = compounds.index(r['Comp']),receptors.index(r['receptor'])
        if np.isfinite(matrix[pos]):
            raise ValueError(f'Duplicate measurement at {pos}')
        matrix[pos] = float(r['pIC50'])
    colors = plt.get_cmap(PALETTE).copy()
    colors.set_bad('white')
    im = ax.pcolormesh(np.arange(len(receptors)+1)-.5,np.arange(len(compounds)+1)-.5,np.ma.masked_invalid(matrix),cmap=colors)
    ax.invert_yaxis()
    ax.figure.colorbar(im,cax=bar).solids.set_rasterized(False)
    ax.set_title(TITLE,loc='left',fontsize=12,weight='bold',pad=10)
    ax.set_yticks(range(len(compounds)),compounds,fontsize=9)
    ax.set_xticks(range(len(receptors)),receptors,rotation=55,ha='right',fontsize=9)
    ax.set(xlabel='Receptor',ylabel='Antagonist')
    bar.tick_params(labelsize=8)
    bar.set_title('pIC₅₀',fontsize=9,pad=10)

if __name__ == '__main__':
    fig = plt.figure(figsize=(5,4.5))
    draw(fig.add_axes(PLOT),fig.add_axes(COLORBAR))
    export(fig, __file__)
