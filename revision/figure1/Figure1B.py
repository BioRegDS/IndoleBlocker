"""Figure 1B. Horizontal bars show receptor medians."""
from pathlib import Path
import csv
from export_panel import export
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).with_name("Figure1_data.csv")
TITLE = "B  Measured antagonist activity"
POINT_SIZE = 34
JITTER = 0.12
PLOT = [.15,.23,.82,.66]

def draw(ax):
    with DATA.open(encoding='utf-8') as f:
        records = list(csv.DictReader(f))
    receptors = sorted({r['receptor'] for r in records})
    for i, receptor in enumerate(receptors):
        group = sorted((r for r in records if r['receptor']==receptor),
                       key=lambda r: int(r['Comp'][4:]))
        values = [float(r['pIC50']) for r in group]
        offsets = np.linspace(-JITTER,JITTER,len(values)) if len(values)>1 else [0]
        ax.scatter(i+np.array(offsets),values,s=POINT_SIZE,alpha=.78,color=f'C{i}')
        ax.plot(i,np.median(values),marker='_',ms=13,mew=2.2,color=f'C{i}')
    ax.set_title(TITLE,loc='left',fontsize=12,weight='bold',pad=10)
    ax.set_xticks(range(len(receptors)),receptors,rotation=55,ha='right',fontsize=9)
    ax.set(xlabel='Indole-responsive receptor',ylabel='Measured pIC₅₀',ylim=(2.4,5.8))
    ax.text(.97,.95,f'n = {len(records)}',transform=ax.transAxes,ha='right',va='top')
    ax.spines[['top','right']].set_visible(False)

if __name__ == '__main__':
    fig = plt.figure(figsize=(5,4.5))
    draw(fig.add_axes(PLOT))
    export(fig, __file__)
