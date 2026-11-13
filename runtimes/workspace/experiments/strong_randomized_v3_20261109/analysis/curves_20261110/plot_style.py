from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
DATA=json.loads((HERE/'plot_data.json').read_text())
COLORS={'nanbeige33':'#0072B2','llama70':'#D55E00','qwen122':'#009E73'}
MARKERS={'nanbeige33':'o','llama70':'s','qwen122':'^'}
STYLES={'nanbeige33':'-','llama70':'--','qwen122':'-.'}
NAMES={'nanbeige33':'Nanbeige 33B (thinking replay)','llama70':'Llama 70B (response only)','qwen122':'Qwen 122B-A10B (thinking replay)'}
METRICS=[('C_raw','Self-consistency C (%)'),('C_effective','Effective self-consistency (%)'),('A','Branch agreement A (%)')]
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'savefig.dpi':300,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})

def legend(fig):
    handles=[Line2D([0],[0],color=COLORS[m],linestyle=STYLES[m],marker=MARKERS[m],markersize=5,label=NAMES[m]) for m in DATA['models']]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1),ncol=3,frameon=False,fontsize=9)

def panel(ax,regime,screen,dim,metric,ylabel):
    observed=False
    for model in DATA['models']:
        rows=sorted([r for r in DATA['points'] if (r['regime'],r['screen'],r['model'],r['dim'])==(regime,screen,model,dim)],key=lambda r:r['n'])
        xs=[r['n'] for r in rows];ys=[np.nan if r[metric] is None else 100*r[metric] for r in rows]
        ax.plot(xs,ys,color=COLORS[model],linestyle=STYLES[model],linewidth=1.6,zorder=2)
        for r,y in zip(rows,ys):
            if np.isnan(y):continue
            observed=True
            full=r['A_pairs']==10 if metric=='A' else r['valid']==5
            ax.plot(r['n'],y,marker=MARKERS[model],markersize=5.3,markeredgecolor=COLORS[model],
                    markerfacecolor=COLORS[model] if full else 'white',markeredgewidth=1.25,zorder=3,linestyle='none')
    if not observed:ax.text(.5,.5,'No eligible valid graphs',transform=ax.transAxes,ha='center',color='#666666',fontsize=10)
    ax.set(xlim=(2.7,12.3),ylim=(-4,104),xticks=range(3,13),yticks=[0,25,50,75,100],
           xlabel='Number of objects N',ylabel=f'{dim}D: {ylabel}')
    ax.grid(axis='y',alpha=.2,linewidth=.6)

def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(FIG/f'{name}.{ext}',bbox_inches='tight')
    plt.close(fig)
