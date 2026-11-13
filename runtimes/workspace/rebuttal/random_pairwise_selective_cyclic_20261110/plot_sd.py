"""14 separated model panels; observed mean +/- one sample SD, never CI."""
from pathlib import Path
import argparse
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=json.loads((HERE/'RESULTS.json').read_text())
LOOKUP={(r['model'],r['regime'],r['screen'],r['dim'],r['N'],r['metric']):r for r in DATA['points']}
FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,
    'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
    'svg.fonttype':'none','savefig.dpi':300})

def main():
    p=argparse.ArgumentParser();p.add_argument('--regime',choices=DATA['regimes'],required=True)
    p.add_argument('--screen',choices=DATA['screens'],required=True)
    p.add_argument('--dim',type=int,choices=[1,2],required=True)
    p.add_argument('--metric',choices=['C_raw','A'],required=True);a=p.parse_args()
    fig,axes=plt.subplots(5,3,figsize=(12.4,16.5),sharey=True)
    fig.subplots_adjust(left=.085,right=.985,top=.975,bottom=.11,wspace=.40,hspace=1.10)
    ns=np.arange(3,13)
    # Original 11 keep their exact positions; the original note remains row4/col3.
    # The three new models occupy the entire new fifth (bottom) row.
    locations=list(range(11))+[12,13,14]
    for position,model in zip(locations,DATA['models']):
        ax=axes.flat[position]
        name,color,marker=DATA['styles'][model]
        pts=[LOOKUP[model,a.regime,a.screen,a.dim,int(n),a.metric] for n in ns]
        ys=np.array([r['value'] if r['value'] is not None else np.nan for r in pts])
        sd=np.array([r['sample_sd'] if r['sample_sd'] is not None else np.nan for r in pts])
        low=np.maximum(0,ys-sd);high=np.minimum(1,ys+sd)
        ax.fill_between(ns,low,high,color=color,alpha=.16,zorder=1)
        mask=np.isfinite(low)&np.isfinite(high)
        ax.vlines(ns[mask],low[mask],high[mask],color=color,alpha=.6,linewidth=.75,zorder=2)
        baseline=[(math.factorial(int(n))/2**(int(n)*(int(n)-1)//2))**a.dim if a.metric=='C_raw' else 2**(-a.dim) for n in ns]
        ax.plot(ns,baseline,color='.65',linestyle='--',linewidth=.8,zorder=3)
        
        if a.metric=='A':ax.plot(ns,[r['constant_label_A']for r in pts],color='#ad7632',ls=':',lw=1.0,zorder=3)
        ax.plot(ns,ys,color=color,marker=marker,markersize=4,linewidth=1.2,zorder=4,clip_on=False)
        ax.set(xlim=(2.6,12.4),ylim=(-.04,1.04),xticks=ns,yticks=[0,.5,1])
        ax.grid(axis='y',color='.92',linewidth=.5)
        ax.text(0,1.09,name,transform=ax.transAxes,fontsize=10)
        for y,key,label,total,size in [(-.21,'n_retained','traj.',5,6.7),(-.33,'pairs_retained','pairs',10,5.9)]:
            ax.text(-.025,y,label,transform=ax.transAxes,ha='right',va='center',fontsize=6.4,color='.35')
            for n,r in zip(ns,pts):
                ax.text(n,y,f'{r[key]}/{total}',transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=size,color='.35')
        ax.set_xlabel('Number of objects $N$',labelpad=31)
        if not np.isfinite(ys).any():
            ax.text(.5,.52,'No retained trajectories' if a.metric=='C_raw' else 'No comparable branch pairs',transform=ax.transAxes,ha='center',color='.4',fontsize=8)
    note=axes.flat[11];note.axis('off')
    control_note='\nOrange: constant-label A\non all 5 planned branches\n(unfiltered design reference)' if a.metric=='A' else '\nAll constant labels fail C'
    arm='Greedy' if a.regime=='greedy' else 'Model default (model-specific presets)'
    label='Self-consistency C' if a.metric=='C_raw' else 'Cross-order agreement A'
    selection={'all':'ALL: no judge/privacy filtering','strict':'STRICT: no measured leak or revision','clean':'CLEAN: no initial leak or revision'}[a.screen]
    selection_note='No judge / leak / revision filtering' if a.screen=='all' else 'Unknown does not pass selection'
    note.text(0,1.05,f'{a.dim}D · {arm} · {a.screen.upper()}\n{label}\n\nMEAN +/- ONE SAMPLE SD\nNot a confidence interval or SE\ntraj.: retained / planned 5\npairs: retained / planned 10\n1 actual S0 at each N\n{selection_note}\nMissing scores stay gaps{control_note}',transform=note.transAxes,va='top',fontsize=8.3,linespacing=1.25)
    filter_note={'all':'ALL includes complete graph-valid generation regardless of judge availability, leak or revision.',
                 'strict':'STRICT excludes measured initial/later leak AND revision.',
                 'clean':'CLEAN excludes measured initial leak AND revision; following leak is allowed.'}[a.screen]
    fig.text(.085,.006,filter_note+' SD is descriptive: C trajectory outcomes; A dependent pair scores.\n'
        'Selective cyclic repair at N=3 and N=5. Bottom row: new models. Common original V3 graph parser; prompts/orders and judge protocol align. Backend/visibility/model presets differ.\n'
        'Gray dashed: unconditional uniform-label reference. SD (ddof=1) undefined with <2 scores; display clipped to [0,1]. No cross-S0 interval. Pending repairs are excluded, never replaced by old scores.',
        fontsize=8,color='.35',linespacing=1.4)
    stem=f'{a.metric}_{a.screen}_{a.regime}_{a.dim}d_sd_14models'
    for ext in ['png','pdf','svg']:fig.savefig(FIG/f'{stem}.{ext}',bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)
    print(stem)

if __name__=='__main__':main()
