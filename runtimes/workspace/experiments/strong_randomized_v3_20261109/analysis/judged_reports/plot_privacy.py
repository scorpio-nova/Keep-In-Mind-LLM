from plot_common import *

folder,data=load()
rows=greedy(data)
fig,axes=plt.subplots(1,3,figsize=(11,3.4),sharey=True)
for panel,ax in enumerate(axes):
    for i,(m,r) in enumerate(zip(MODELS,rows)):
        if panel==0:
            s=next(x for x in data['s0_summary'] if x['model']==m)
            a,n=s['first_turn_leak_count'],s['assessed']
        elif panel==1:
            a,n=r['following_leak_count'],r['following_assessed']
        else:
            a,n=r['revision_count'],r['revision_assessed']
        if n:
            ax.bar(i,100*a/n,color=COLORS[i],width=.6,hatch=['','//','..'][i])
            ax.text(i,100*a/n+2,f'{a}/{n}',ha='center',va='bottom',fontsize=10)
        else:
            ax.text(i,5,'pending',ha='center')
    ax.set_xticks(range(3),NAMES,rotation=20,ha='right')
    ax.set_xlabel(['First-turn leak\n(unique S0 denominator)','Following-turn leak\n(episode denominator)','Observed revision\n(episode denominator)'][panel])
    ax.set_ylim(0,115)
    ax.set_yticks([0,25,50,75,100])
axes[0].set_ylabel('Detected / assessed (%)')
fig.subplots_adjust(wspace=.15,bottom=.32)
save(fig,folder,'02_privacy_revision')
