"""Final manuscript panels from the packaged numeric release."""
from pathlib import Path
import csv
from . import figures as plots
from .release_data import MODELS, NS
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
SOURCE = None
OUT = None
METRICS = [('consistency','Consistency'),('sim_order','Cross-order agreement'),('sim_reveal','Reveal agreement')]
FAMILIES = [('nonrecurrent','Non-recurrent'),('looped','Looped'),('api','API')]
def csvout(name, rows):
    with (OUT / name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def profile(model, metric, n, group='inclusive', dim=2):
    return plots.n_profile(plots.select(plots.observations(metric), model, dim, n_min=2, n=n), group)

def figure3():
    models=[m for m in MODELS if m[1]!='off']; support=[]
    with plt.rc_context({'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5}):
        fig,axs=plt.subplots(2,3,figsize=(5.55,4.55),sharex=True,sharey=True)
        fig.subplots_adjust(left=.085,right=.985,top=.87,bottom=.30,wspace=.27,hspace=.54)
        for row,(metric,title) in enumerate(METRICS[:2]):
            for col,(family,famtitle) in enumerate(FAMILIES):
                ax=axs[row,col]
                for m in [m for m in models if m[3]==family]:
                    ss=[profile(m,metric,n,'strict') for n in NS]
                    for n,s in zip(NS,ss):support.append(dict(series=m[0],replay=m[1],model=m[2],metric=metric,n=n,group='strict',estimate=s['estimate'],retained=s['observed'],planned=s['planned'],clusters=s['observed_clusters']))
                    ax.plot(NS,plots.score_curve(ss),color=m[4],marker=plots.MARKERS[family],ms=3,lw=1)
                ax.plot(NS,[plots.baseline(2,[n],metric) for n in NS],ls='--',color='.6',lw=.9)
                ax.set(xlim=(1.6,12.4),ylim=(-.045,1.05),xticks=[2,4,6,8,10,12],yticks=[0,.25,.5,.75,1])
                ax.set_box_aspect(.85);ax.grid(axis='y',color='.92',lw=.5)
                if row==0:ax.set_title(famtitle,pad=8)
                if col==0:ax.set_ylabel(title)
                nontrivial=[s for s in support if s['metric']==metric and s['series'] in [m[0] for m in models if m[3]==family] and s['n']>=3]
                if not any(s['retained'] for s in nontrivial):
                    ax.text(.58,.55,'No retained\nsamples at $N\\geq3$',transform=ax.transAxes,ha='center',va='center',fontsize=7.5,color='.35')
        fig.text(.085,.958,'(a) Within-branch consistency',fontsize=9,weight='bold')
        fig.text(.085,.604,'(b) Cross-order agreement',fontsize=9,weight='bold')
        fig.text(.54,.235,'Number of objects $N$',ha='center',fontsize=8)
        for col,(fam,_) in enumerate(FAMILIES):
            ms=[m for m in models if m[3]==fam]
            hs=[Line2D([],[],color=m[4],marker=plots.MARKERS[fam],ms=3,lw=0,label=plots.short_label(m).removesuffix(' on')) for m in ms]
            fig.legend(handles=plots.row_major_legend_items(hs,2 if fam!='api' else 1),loc='upper center',bbox_to_anchor=(.222+col*.315,.203),ncol=2 if fam!='api' else 1,fontsize=6.7,frameon=False,handletextpad=.25,columnspacing=.55,labelspacing=.35,handlelength=.7)
        plots.save(fig,'combined_behavior_2d')
    csvout('figure3_strict_support.csv',support)
    assert all(r['replay']!='off' for r in support)
    # Cross-check each selected trajectory and every agreement endpoint.
    data=plots.data();byid={r['id']:r for r in data['trajectories']}
    for m in models:
        for metric,_ in METRICS[:2]:
            for r in plots.select(plots.observations(metric),m,2,n_min=2):
                if r['membership']['strict'] is True:
                    endpoints=[r] if metric=='consistency' else [byid[r['left']],byid[r['right']]]
                    assert all(all(e[k] is False for k in ['first_turn_leak','following_turn_leak','revision']) for e in endpoints)

def figure4():
    aligned=list(csv.DictReader((SOURCE/'aligned_paired_replay_n.csv').open()))
    qwen4=any(r['model']=='qwen3-4b-thinking' for r in aligned)
    cols=[('Qwen3-4B-T','qwen3-4b-thinking_completion_20260912','qwen3-4b-thinking',qwen4),('Qwen3.8-27B','qwen3.8-27b','qwen3.8-27b',True),('Ouro-2.6B-T','ouro-2.6b-thinking','ouro-2.6b-thinking',False),('GLM-5.2','glm52_archive','glm52_preserved_720',False),('GLM-5.3','glm53_720_20260925','glm53_720_20260925',False)]
    paired=list(csv.DictReader((SOURCE/'paired_replay_n.csv').open())); exported=[]
    for dim in [1,2]:
        with plt.rc_context({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7}):
            fig,axs=plt.subplots(3,len(cols),figsize=(5.55,4.1),sharex=True,sharey=True)
            fig.subplots_adjust(left=.12,right=.992,bottom=.18,top=.90,wspace=.22,hspace=.20)
            for col,(title,off,on,matched) in enumerate(cols):
                axs[0,col].set_title(title+'\n'+('Matched' if matched else 'Descriptive'),fontsize=8,pad=7)
                for row,(metric,label) in enumerate(METRICS):
                    ax=axs[row,col]
                    for arm,series in [('off',off),('on',on)]:
                        m=next(m for m in MODELS if m[0]==series and m[1]==arm)
                        ss=[profile(m,metric,n,dim=dim) for n in NS]
                        if matched:
                            pool=[r for r in aligned if r['model']==on] if on=='qwen3-4b-thinking' else paired
                            rr=[next(r for r in pool if int(r['dim'])==dim and int(r['n'])==n and r['metric']==metric) for n in NS]
                            ys=[float(r[arm]) if r[arm] else np.nan for r in rr]
                        else:ys=plots.score_curve(ss)
                        for i,n in enumerate(NS):exported.append(dict(dim=dim,model=title,metric=metric,replay=arm,n=n,estimate=float(ys[i]) if np.isfinite(ys[i]) else None,scoreable=int(rr[i]['matched_observations']) if matched else ss[i]['observed'],planned=ss[i]['planned'],support='jointly_scoreable_matched' if matched else 'arm_specific',filter='inclusive'))
                        ax.plot(NS,ys,color=m[4],ls='--' if arm=='off' else '-',marker='o',ms=2.8,lw=1.1,mfc='white' if arm=='off' else m[4])
                    ax.plot(NS,[plots.baseline(dim,[n],metric) for n in NS],color='.65',ls='--',lw=.8)
                    ax.set(xlim=(1.6,12.4),ylim=(-.045,1.05),xticks=[2,4,6,8,10,12],yticks=[0,.5,1]);ax.grid(axis='y',color='.92',lw=.5)
                    if col==0:ax.set_ylabel(label.replace('Cross-order agreement','Cross-order\nagreement').replace('Reveal agreement','Reveal\nagreement'))
            fig.text(.55,.10,'Number of objects $N$',ha='center',fontsize=8)
            hs=[Line2D([],[],color='.3',ls='-',marker='o',ms=3,label='ON'),Line2D([],[],color='.3',ls='--',marker='o',mfc='white',ms=3,label='OFF'),Line2D([],[],color='.65',ls='--',label='Random-label reference')]
            fig.legend(handles=hs,loc='lower center',bbox_to_anchor=(.53,.017),frameon=False,ncol=3,fontsize=7.5)
            plots.save(fig,f'fig4_replay_{dim}d')
    csvout('figure4_replay_support.csv',exported)
