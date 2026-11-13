"""Reproduce ALL curves and append nonthinking Qwen to the frozen repaired model panels."""
from pathlib import Path
import hashlib
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
BASE=ROOT.parents[1]/'rebuttal/random_pairwise_selective_cyclic_20261110/RESULTS.json'
new=json.loads((ROOT/'RESULTS.json').read_text());old=json.loads(BASE.read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':220})


def panel(ax,points,dim,metric,name,color,marker='o'):
    ns=np.arange(3,13)
    rows=[next(p for p in points if p['dim']==dim and p['N']==n and p['metric']==metric) for n in ns]
    ys=np.array([p['value'] if p['value'] is not None else np.nan for p in rows])
    sd=np.array([p['sample_sd'] if p['sample_sd'] is not None else np.nan for p in rows])
    low=np.maximum(0,ys-sd);high=np.minimum(1,ys+sd)
    ax.fill_between(ns,low,high,color=color,alpha=.16)
    mask=np.isfinite(low)&np.isfinite(high);ax.vlines(ns[mask],low[mask],high[mask],color=color,alpha=.6,lw=.75)
    baseline=[(math.factorial(int(n))/2**(int(n)*(int(n)-1)//2))**dim if metric=='C_raw' else 2**(-dim) for n in ns]
    ax.plot(ns,baseline,color='.65',ls='--',lw=.8)
    if metric=='A':ax.plot(ns,[p['constant_label_A'] for p in rows],color='#ad7632',ls=':',lw=1)
    ax.plot(ns,ys,color=color,marker=marker,ms=4,lw=1.2,clip_on=False)
    ax.set(xlim=(2.6,12.4),ylim=(-.04,1.04),xticks=ns,yticks=[0,.5,1])
    ax.grid(axis='y',color='.92',lw=.5);ax.text(0,1.09,name,transform=ax.transAxes,fontsize=10)
    for y,key,label,total,size in [(-.21,'n_retained','traj.',5,6.7),(-.33,'pairs_retained','pairs',10,5.9)]:
        ax.text(-.025,y,label,transform=ax.transAxes,ha='right',va='center',fontsize=6.4,color='.35')
        for n,p in zip(ns,rows):ax.text(n,y,f'{p[key]}/{total}',transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=size,color='.35')
    ax.set_xlabel('Number of objects $N$',labelpad=47)
    if not np.isfinite(ys).any():ax.text(.5,.5,'No valid scores',transform=ax.transAxes,ha='center',color='.4')


def save(fig,stem):
    for ext in ['png','pdf','svg']:fig.savefig(FIG/(stem+'.'+ext),bbox_inches='tight',pad_inches=.15,facecolor='white')
    plt.close(fig)


def main():
    fig,axes=plt.subplots(2,2,figsize=(10,9))
    fig.subplots_adjust(hspace=1.10,wspace=.32,bottom=.24,top=.93)
    for row,dim in enumerate([1,2]):
        for col,metric in enumerate(['C_raw','A']):
            panel(axes[row,col],new['points'],dim,metric,
                  f'Qwen3.5-122B-A10B nonthinking · {dim}D · '+('C' if metric=='C_raw' else 'A'),'#6A3D9A')
    fig.text(.12,.015,'GREEDY · ALL graph-valid trajectories · No privacy/judge filtering\n'
        'Mean ± one sample SD, not CI/SE. C: trajectory outcomes; A: dependent branch-pair scores.\n'
        'traj.: valid/planned5; pairs: comparable/planned10. One new S0 at each dimension/N.\n'
        'Native enable_thinking=False from S0; response-only. Privacy unjudged (unknown).\n'
        'Gray: unconditional uniform-label reference. Orange: constant-label A on all5 planned branches.',fontsize=8,color='.3')
    save(fig,'Qwen_nonthinking_greedy_ALL_C_A')
    for dim in [1,2]:
        for metric in ['C_raw','A']:
            fig,axes=plt.subplots(6,3,figsize=(12.4,20),sharey=True)
            fig.subplots_adjust(left=.085,right=.985,top=.98,bottom=.11,wspace=.4,hspace=1.1)
            for pos,model in zip(list(range(11))+[12,13,14],old['models']):
                pts=[p for p in old['points'] if p['model']==model and p['regime']=='greedy' and p['screen']=='all']
                panel(axes.flat[pos],pts,dim,metric,*old['styles'][model])
            panel(axes.flat[15],new['points'],dim,metric,'Qwen3.5-122B-A10B nonthinking','#6A3D9A')
            for pos in [11,16,17]:axes.flat[pos].axis('off')
            axes.flat[11].text(0,1,f'{dim}D · Greedy · ALL\n'+('Self-consistency C' if metric=='C_raw' else 'Cross-order agreement A')+
                '\n\nMean ± one sample SD\nNot CI or SE\ntraj.: valid/planned5\npairs: comparable/planned10\nOne actual S0 per dimension/N\nNo judge/privacy filtering\nMissing scores stay gaps',va='top',fontsize=9)
            axes.flat[16].text(0,1,'New condition (bottom row)\nNative enable_thinking=False\nFresh20 S0, response-only\n100/100 complete, graph-valid\nPrivacy: unknown, not judged\n\nOther panels preserved from\nfinal repaired14-model data.',va='top',fontsize=9)
            fig.text(.085,.012,'ALL uses complete graph-valid trajectories, with no leak/revision filtering. SD describes observed spread; A pairs share endpoints.\n'
                'Same repaired V3 query grid:12 repairs at N3/N5,88 unchanged groups. Model backends/visibility and S0 differ; no paired-S0 causal estimate.\n'
                'Gray: unconditional uniform-label reference. Orange (A): constant-label agreement on all5 planned branches. No new privacy ranking.',fontsize=8,color='.35')
            save(fig,f'{metric}_all_greedy_{dim}d_sd_15models')
    evidence=dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline_results_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
        new_results_sha256=hashlib.sha256((ROOT/'RESULTS.json').read_bytes()).hexdigest(),
        old_panels_values_unchanged=True,filter='ALL only, new privacy labels unknown',
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(FIG.iterdir()) if p.is_file()})
    (ROOT/'FIGURE_AUDIT.json').write_text(json.dumps(evidence,indent=2)+'\n')


if __name__=='__main__':main()
