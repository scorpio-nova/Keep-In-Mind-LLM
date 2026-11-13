"""Small multiples matching the user's reference: one model per axis."""
from pathlib import Path
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
DATA=json.loads((HERE/'RESULTS.json').read_text())
LOOKUP={(r['model'],r['regime'],r['screen'],r['dim'],r['n']):r for r in DATA['points']}
MODELS=DATA['models'];NS=DATA['n_values']
NAMES={'nanbeige33':'Nanbeige4.3-33B','llama70':'Llama3.3-70B','qwen122':'Qwen3.5-122B-A10B'}
COLORS={'nanbeige33':'#0072B2','llama70':'#D55E00','qwen122':'#009E73'}
LABELS={'C_raw':'Self-consistency C','A':'Cross-branch agreement A'}
SCREENS={'all':'ALL VALID · No judge / privacy filtering',
         'strict':'PRIVACY-STRICT · Initial/later leak and revision absent',
         'clean':'CLEAN · Initial leak and revision absent (later leak allowed)'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,
    'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})

def reference(n,dim,metric):
    return (math.factorial(n)/2**(n*(n-1)//2))**dim if metric=='C_raw' else 2**(-dim)

def panel(ax,model,regime,screen,dim,metric,label):
    rows=[LOOKUP[model,regime,screen,dim,n] for n in NS]
    ys=[r[metric] if r[metric] is not None else np.nan for r in rows]
    ax.plot(NS,[reference(n,dim,metric) for n in NS],color='.7',linestyle='--',linewidth=.9,zorder=1)
    ax.plot(NS,ys,color=COLORS[model],marker='o',markersize=4.5,linewidth=1.45,zorder=4,clip_on=False)
    ax.set(xlim=(2.6,12.4),ylim=(-.06,1.06),xticks=NS,yticks=[0,.5,1])
    ax.grid(axis='y',color='.91',linewidth=.6)
    # Model labels occupy the same position as the supplied reference; no overall title.
    ax.text(0,1.07,label,transform=ax.transAxes,ha='left',va='bottom',fontsize=10)
    ax.text(-.025,-.21,'valid/total',transform=ax.transAxes,ha='right',va='center',fontsize=7,color='.35')
    for n,r in zip(NS,rows):
        ax.text(n,-.21,f"{r['valid']}/5",transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=7,color='.35')
    if metric=='A':
        ax.text(-.025,-.33,'pairs/total',transform=ax.transAxes,ha='right',va='center',fontsize=7,color='.35')
        for n,r in zip(NS,rows):
            ax.text(n,-.33,f"{r['A_pairs']}/10",transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=6,color='.35')
    ax.set_xlabel('Number of objects $N$',labelpad=37 if metric=='A' else 25)
    if not any(np.isfinite(y) for y in ys):
        ax.text(.5,.58,'No valid trajectories' if metric=='C_raw' else 'No comparable branch pairs',
                ha='center',va='center',transform=ax.transAxes,color='.45',fontsize=9)

def caption(fig,regime,screen,dim,metric=None,model=None):
    sampling='Greedy' if regime=='greedy' else 'Model default'
    text=f'{dim}D · {sampling}'
    if metric:text+=' · '+LABELS[metric]
    if model:text=NAMES[model]+' · '+text
    fig.text(.09,.105,text+'\n'+SCREENS[screen],fontsize=8.5,va='bottom',linespacing=1.4)
    fig.text(.09,.015,'valid/total: valid retained trajectories / planned 5.  pairs/total: comparable branch pairs / planned 10.\n'
        'Gray dashed: unconditional uniform-label reference. Missing scores remain gaps. One S0 per cell; no independent-branch CI.',
        fontsize=7.3,color='.35',linespacing=1.4)

def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(FIG/f'{name}.{ext}',bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)
