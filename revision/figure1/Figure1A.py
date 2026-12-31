"""Figure 1A. Run with Python 3 and Matplotlib. All coordinates are editable."""

from export_panel import export
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

TITLE = "A  Study workflow"
BLUE, GREEN = "#397ac3", "#00a947"
# Original approximate library size, with the revised exact count.
LIBRARY = "IFRA virtual\nscreening\n(2,454\ncompounds)"
SEQUENCE = "...MIVVAFIIVL..."

def molecule(ax):
    # 3-phenylbutanal (Comp3), matching the original example
    ring = np.array([[71,181],[84,173.5],[97,181],[97,196],[84,203.5],[71,196]])
    ax.add_patch(Polygon(ring, fill=False, lw=.8))
    inner = (ring-[84,188.5])*.77+[84,188.5]
    for i in (0,2,4):
        ax.plot(*inner[i:i+2].T, color='black', lw=.7)
    for x,y in [([97,110,123,136,145],[181,173.5,181,173.5,178.5]),
                ([110,110],[173.5,164]),([135,135],[174,164]),([137,137],[174,164])]:
        ax.plot(x,y,color='black',lw=.8)
    for x,y,label in [(115,159,'CH₃'),(136,159,'O'),(150,181,'H')]:
        ax.text(x,y,label,ha='center',va='center',fontsize=7.4)

def draw(ax):
    ax.set(xlim=(0,1100),ylim=(340,0))
    ax.axis('off')
    ax.text(10,35,TITLE,fontsize=13,weight='bold')
    def label(x,y,s,color='black',size=11):
        ax.text(x,y,s,ha='center',va='center',color=color,fontsize=size)
    for x,w,y,h,color in [(35,150,76,140,BLUE),(245,176,76,140,GREEN),
                           (495,130,90,112,'black'),(695,150,76,140,'black'),
                           (915,164,76,140,'black')]:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=20',
                                    fc='white',ec=color,lw=1.25))
    label(110,109,'Antagonist\nstructure')
    molecule(ax)
    label(110,237,'ECFP4',BLUE)
    label(215,146,'+',size=22)
    label(333,109,'Receptor\nsequence')
    for i,aa in enumerate(SEQUENCE):
        label(333+(i-(len(SEQUENCE)-1)/2)*9.5,174,aa,"#df2020" if aa=="I" else "black",10)
    label(333,237,'AAC / ESM-2',GREEN)
    label(560,146,'pIC₅₀\nprediction')
    label(770,146,LIBRARY)
    label(997,146,'Previously\nreported\nmalodor\nblockers\nevaluated')
    for x,y in [(429,487),(633,687),(853,907)]:
        ax.annotate('',(y,146),(x,146),arrowprops=dict(arrowstyle='-|>',lw=2,color='black'))
    ax.plot([333,333,571],[255,279,279],'k--',lw=1.4)
    ax.plot([458,458],[183,257],'k--',lw=1.4)
    ax.plot(571,279,'k>',ms=6)
    ax.plot(458,257,'kv',ms=6)
    label(453,310,'Leave-one-receptor-out\ncross-validation',size=9)

if __name__ == '__main__':
    fig = plt.figure(figsize=(10,3.1))
    draw(fig.add_axes([0,0,1,1]))
    export(fig, __file__)
