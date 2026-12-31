"""Compound key shared by the whole figure."""
from pathlib import Path
import csv
from export_panel import export
import matplotlib.pyplot as plt

DATA = Path(__file__).with_name("Figure1_data.csv")
SHORT_NAMES = {'Comp5':'Caryophyllene oxide','Comp10':'trans-Trimethyl naphthalenone (racemate)'}

def draw(ax):
    ax.axis('off')
    ax.text(.025,.89,'Antagonist key',weight='bold',fontsize=11)
    ax.text(.975,.89,'Patent rows in parentheses • Supplementary Table S1',ha='right',style='italic',fontsize=8)
    with DATA.open(encoding='utf-8') as f:
        rows={r['Comp']:r for r in csv.DictReader(f)}
    for i,c in enumerate(sorted(rows,key=lambda x:int(x[4:]))):
        x=.025+.49*(i//6)
        y=.735-.133*(i%6)
        ax.text(x,y,c,weight='bold',fontsize=7.6)
        ax.text(x+.064,y,f"({rows[c]['patent_row']})  "+SHORT_NAMES.get(c,rows[c]['compound']),fontsize=7.4)

if __name__=='__main__':
    fig=plt.figure(figsize=(10,1.8))
    draw(fig.add_axes([0,0,1,1]))
    export(fig, __file__)
