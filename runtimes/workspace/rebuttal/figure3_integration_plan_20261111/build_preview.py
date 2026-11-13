"""Review-only Figure 3 proposal; no manuscript files are modified."""
from pathlib import Path
import csv
import hashlib
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=json.loads((ROOT/'rebuttal/glm52_nonthinking_20261111/RESULTS.json').read_text())
SUPPORT=list(csv.DictReader((HERE/'MODEL_SUPPORT.csv').open()))
LABELS={
 'qwen3-4b-instruct':'Qwen3-4B-I', 'qwen3-4b-thinking':'Qwen3-4B-T', 'qwen3.8-27b':'Qwen3.8-27B',
 'mimo-7b':'MiMo-7B', 'nemotron-nano-9b':'Nemotron-9B', 'phi4-mini-reasoning':'Phi-4-mini',
 'huginn-3.5b':'Huginn-3.5B', 'ouro-1.4b':'Ouro-1.4B', 'ouro-2.6b':'Ouro-2.6B',
 'ouro-1.4b-thinking':'Ouro-1.4B-T', 'ouro-2.6b-thinking':'Ouro-2.6B-T',
 'nanbeige33':'Nanbeige4.3-33B-T', 'llama70':'Llama3.3-70B',
 'qwen122':'Qwen3.5-122B-T', 'glm-5.2-nonthinking':'GLM-5.2 (non-thinking)'}


def main(dim):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
         'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,
         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(5.55,4.25),sharex=True,sharey=True)
    fig.subplots_adjust(left=.10,right=.985,bottom=.36,top=.95,hspace=.33,wspace=.14)
    points=[]
    for row,screen in enumerate(['all','strict']):
        for col,metric in enumerate(['C_raw','A']):
            ax=axes[row,col]
            for model in DATA['models']:
                _,color,marker=DATA['styles'][model]
                pp=sorted([p for p in DATA['points']if p['model']==model and p['dim']==dim
                     and p['screen']==screen and p['metric']==metric],key=lambda p:p['N'])
                ns=[p['N']for p in pp]
                ys=[p['value']if p['value']is not None else float('nan')for p in pp]
                ax.plot(ns,ys,color=color,lw=1.05,alpha=.9,zorder=2)
                for p in pp:
                    if p['value']is None:continue
                    ax.plot(p['N'],p['value'],marker=marker,ms=3.6,color=color,lw=0,
                         mfc=color if p['n_retained']==5 else 'white',mew=.8,zorder=3)
                points+=pp
            if metric=='C_raw':
                baseline=[(math.factorial(n)/2**(n*(n-1)//2))**dim for n in range(3,13)]
            else:baseline=[2**(-dim)]*10
            ax.plot(range(3,13),baseline,'--',color='.55',lw=.9,zorder=1)
            if metric=='A':
                ref=[p for p in DATA['points']if p['model']==DATA['models'][0]and p['dim']==dim
                     and p['screen']==screen and p['metric']=='A']
                ax.plot([p['N']for p in ref],[p['constant_label_A']for p in ref],':',color='#986721',lw=1.4,zorder=1)
            ax.set(xlim=(2.6,12.4),ylim=(-.045,1.045),xticks=range(3,13),yticks=[0,.25,.5,.75,1])
            ax.grid(axis='y',color='.91',lw=.5)
            panel='abcd'[row*2+col]
            ax.set_title(f'({panel}) {screen.upper()} · '+('Self-consistency C'if metric=='C_raw'else'Cross-order agreement A'),fontsize=7.2,pad=5)
            if row==1:ax.set_xlabel('Number of objects N',labelpad=4)
            if col==0:ax.set_ylabel('Mean score')
    handles=[]
    for model in DATA['models']:
        _,color,marker=DATA['styles'][model]
        full=next(p for p in SUPPORT if p['model']==model and int(p['dim'])==dim and p['screen']=='all')
        strict=next(p for p in SUPPORT if p['model']==model and int(p['dim'])==dim and p['screen']=='strict')
        label=LABELS[model]
        handles.append(Line2D([],[],color=color,marker=marker,lw=1,ms=3.5,label=label))
    # Matplotlib fills legend columns; explicitly reorder into row-major order.
    ordered=[handles[i]for column in range(3)for i in range(column,len(handles),3)]
    fig.legend(handles=ordered,loc='lower left',bbox_to_anchor=(.03,.06),ncol=3,fontsize=6.1,
         frameon=False,handlelength=1.2,handletextpad=.4,columnspacing=1.1,labelspacing=.45)
    valid_all=sum(int(p['n_retained'])for p in SUPPORT if int(p['dim'])==dim and p['screen']=='all')
    valid_strict=sum(int(p['n_retained'])for p in SUPPORT if int(p['dim'])==dim and p['screen']=='strict')
    fig.text(.10,.271,f'Retained trajectories (all models): ALL {valid_all}/750; STRICT {valid_strict}/750.',fontsize=6.4)
    fig.text(.10,.247,'Open markers: <5 retained branches at N. Full counts and SD: appendix.',fontsize=6.4)
    fig.text(.10,.028,'Gray dashed: uniform labels. Brown dotted: constant-label A (unfiltered).',fontsize=6.3)
    for ext in ['pdf','png','svg']:
        fig.savefig(HERE/f'FIGURE3_PROPOSAL_{dim}D.{ext}',dpi=240,bbox_inches='tight',pad_inches=.07,facecolor='white')
    plt.close(fig)
    with(HERE/f'FIGURE3_PROPOSAL_{dim}D_POINTS.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)


if __name__=='__main__':
    main(2)
    main(1)
