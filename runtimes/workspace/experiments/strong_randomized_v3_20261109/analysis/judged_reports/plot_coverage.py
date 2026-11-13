from plot_common import *

folder,data=load()
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,regime in zip(axes,['greedy','model_default']):
    rows=[next(r for r in data['overview'] if r['model']==m and r['regime']==regime) for m in MODELS]
    y=np.arange(3)
    full=np.array([r['fully_assessed'] for r in rows])
    pending=np.array([r['generation_complete']-r['fully_assessed'] for r in rows])
    failed=np.array([r['generation_failed'] for r in rows])
    absent=np.array([100-r['generation_terminal'] for r in rows])
    assert np.all(full+pending+failed+absent==100)
    ax.barh(y,full,color='#0072B2',label='Fully judged')
    ax.barh(y,pending,left=full,color='#E69F00',hatch='//',label='Generated; judge pending / unknown')
    ax.barh(y,failed,left=full+pending,color='#D55E00',hatch='xx',label='Generation failed; unjudged / unknown')
    ax.barh(y,absent,left=full+pending+failed,color='#E5E5E5',label='Not yet terminal')
    for i,r in enumerate(rows):
        ax.text(101,i,f"{r['fully_assessed']}/{r['generation_complete']}",va='center',fontsize=9)
    ax.set_xlim(0,120)
    ax.set_xticks([0,25,50,75,100])
    ax.set_yticks(y,NAMES)
    ax.set_xlabel(f'{regime}: trajectories / 100')
axes[0].invert_yaxis()
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=1,frameon=False,fontsize=9)
fig.subplots_adjust(bottom=.39,wspace=.15)
save(fig,folder,'01_coverage')
