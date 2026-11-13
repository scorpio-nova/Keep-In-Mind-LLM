"""Main panels imported from the formal 2026-09-26 figure generator."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plots
from stats import paired_estimate
from data import OUT as SOURCE, MODELS, NS

OUT = SOURCE
# Architecture groups are independent of deployment: GLM is non-looped,
# although its frozen source metadata retains the historical "api" category.
FAMILIES = [(('nonrecurrent', 'api'), 'Non-looped'), (('looped',), 'Looped')]
METRICS = [("consistency", "Self-consistency"), ("sim_order", "Cross-order agreement"), ("sim_reveal", "Reveal agreement")]

def csvout(name, rows):
    with (OUT / name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)

def profile(model, metric, n, group='inclusive', dim=2):
    return plots.n_profile(plots.select(plots.observations(metric), model, dim, n_min=2, n=n), group)

def figure3(dim=2):
    models=[m for m in MODELS if m[1]!='off']; support=[]
    profiles = {}
    # Keep the exported rows in the original model order for numeric auditing.
    for metric, _ in METRICS[:2]:
        for m in models:
            ss = [profile(m, metric, n, 'strict', dim=dim) for n in NS]
            profiles[metric, m[0], m[1]] = ss
            for n, s in zip(NS, ss):
                support.append(dict(series=m[0], replay=m[1], model=m[2], metric=metric,
                                    n=n, group='strict', estimate=s['estimate'],
                                    retained=s['observed'], planned=s['planned'],
                                    clusters=s['observed_clusters']))
    with plt.rc_context({'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5}):
        fig, axs = plt.subplots(1, 4, figsize=(5.55, 2.4), sharex=True, sharey=True,
                               gridspec_kw={'width_ratios': [1, 1, 1, 1]})
        fig.subplots_adjust(left=.075,right=.995,top=.80,bottom=.35,wspace=.25)
        for block,(metric,title) in enumerate(METRICS[:2]):
            for col,(families,famtitle) in enumerate(FAMILIES):
                ax=axs[2 * block + col]
                members = [m for m in models if m[3] in families]
                for m in members:
                    ss=profiles[metric, m[0], m[1]]
                    ax.plot(NS,plots.score_curve(ss),color=m[4],marker=plots.MARKERS[m[3]],ms=2.8,lw=1)
                ax.plot(NS,[plots.baseline(dim,[n],metric) for n in NS],ls='--',color='.6',lw=.9)
                ax.set(xlim=(1.6,12.4),ylim=(-.045,1.05),xticks=[2,4,6,8,10,12])
                ax.set_yticks([0,.25,.5,.75,1], ['0','.25','.5','.75','1'])
                ax.tick_params(axis='x', pad=2, labelsize=7)
                ax.set_box_aspect(.9);ax.grid(axis='y',color='.92',lw=.5)
                ax.set_title(famtitle,pad=7)
                nontrivial=[s for s in support if s['metric']==metric and s['series'] in [m[0] for m in members] and s['n']>=3]
                if not any(s['retained'] for s in nontrivial):
                    ax.text(.58,.55,'No retained\nsamples at $N\\geq3$',transform=ax.transAxes,ha='center',va='center',fontsize=7.5,color='.35')
            left = axs[2 * block].get_position().x0
            right = axs[2 * block + 1].get_position().x1
            fig.text((left + right) / 2, .96, f'({chr(97+block)}) {title}',
                     fontsize=8.5,weight='bold',ha='center')
        fig.text(.535,.24,'Number of objects $N$',ha='center',fontsize=8)
        legend_models = [m for families, _ in FAMILIES for m in models if m[3] in families]
        hs=[Line2D([],[],color=m[4],marker=plots.MARKERS[m[3]],ms=3,lw=0,
                   label=plots.short_label(m).removesuffix(' on')) for m in legend_models]
        fig.legend(handles=plots.row_major_legend_items(hs,5),loc='lower center',
                   bbox_to_anchor=(.535,.005),ncol=5,fontsize=7,frameon=False,
                   handletextpad=.3,columnspacing=1.1,labelspacing=.35,handlelength=.7)
        plots.save(fig,f'combined_behavior_{dim}d')
    csvout('figure3_strict_support.csv' if dim == 2 else f'figure3_strict_support_{dim}d.csv',support)
    assert all(r['replay']!='off' for r in support)
    # Cross-check each selected trajectory and every agreement endpoint.
    data=plots.data();byid={r['id']:r for r in data['trajectories']}
    for m in models:
        for metric,_ in METRICS[:2]:
            for r in plots.select(plots.observations(metric),m,dim,n_min=2):
                if r['membership']['strict'] is True:
                    endpoints=[r] if metric=='consistency' else [byid[r['left']],byid[r['right']]]
                    assert all(all(e[k] is False for k in ['first_turn_leak','following_turn_leak','revision']) for e in endpoints)

def figure4(dimensions=(1, 2)):
    # Recompute matched curves from scored observations, not cached curve tables.
    pools={'qwen3.8-27b': plots.data()['paired'], **plots.data().get('paired_by_model', {})}
    qwen4='qwen3-4b-thinking' in pools
    cols=[('Qwen3-4B-T','qwen3-4b-thinking_completion_20260912','qwen3-4b-thinking',qwen4),('Qwen3.8-27B','qwen3.8-27b','qwen3.8-27b',True),('Ouro-2.6B-T','ouro-2.6b-thinking','ouro-2.6b-thinking',False),('GLM-5.2','glm52_archive','glm52_preserved_720',False),('GLM-5.3','glm53_720_20260925','glm53_720_20260925',False)]
    paired={}
    for model, values in pools.items():
        for dim in dimensions:
            for metric, _ in METRICS:
                for n in NS:
                    rows=[r for r in values if r['dim']==dim and r['n']==n and r['metric']==metric]
                    paired[model, dim, metric, n]=paired_estimate(rows)
    exported=[]
    for dim in dimensions:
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
                            rr=[paired[on,dim,metric,n] for n in NS]
                            ys=[r[arm] if r is not None else np.nan for r in rr]
                        else:ys=plots.score_curve(ss)
                        for i,n in enumerate(NS):exported.append(dict(dim=dim,model=title,metric=metric,replay=arm,n=n,estimate=float(ys[i]) if np.isfinite(ys[i]) else None,scoreable=(rr[i]['matched_observations'] if rr[i] else 0) if matched else ss[i]['observed'],planned=ss[i]['planned'],support='jointly_scoreable_matched' if matched else 'arm_specific',filter='inclusive'))
                        ax.plot(NS,ys,color=m[4],ls='--' if arm=='off' else '-',marker='o',ms=2.8,lw=1.1,mfc='white' if arm=='off' else m[4])
                    ax.plot(NS,[plots.baseline(dim,[n],metric) for n in NS],color='.65',ls='--',lw=.8)
                    ax.set(xlim=(1.6,12.4),ylim=(-.045,1.05),xticks=[2,4,6,8,10,12],yticks=[0,.5,1]);ax.grid(axis='y',color='.92',lw=.5)
                    if col==0:ax.set_ylabel(label.replace('Cross-order agreement','Cross-order\nagreement').replace('Reveal agreement','Reveal\nagreement'))
            fig.text(.55,.10,'Number of objects $N$',ha='center',fontsize=8)
            hs=[Line2D([],[],color='.3',ls='-',marker='o',ms=3,label='ON'),Line2D([],[],color='.3',ls='--',marker='o',mfc='white',ms=3,label='OFF'),Line2D([],[],color='.65',ls='--',label='Random-label reference')]
            fig.legend(handles=hs,loc='lower center',bbox_to_anchor=(.53,.017),frameon=False,ncol=3,fontsize=7.5)
            plots.save(fig,f'fig4_replay_{dim}d')
    csvout('figure4_replay_support.csv' if tuple(dimensions)==(1,2) else f'figure4_replay_support_{dimensions[0]}d.csv',exported)
