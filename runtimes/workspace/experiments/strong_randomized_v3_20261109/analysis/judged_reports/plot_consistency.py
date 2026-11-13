from plot_common import *

folder,data=load()
rows=greedy(data)
fig,axes=plt.subplots(1,4,figsize=(12.8,3.6))
for panel,ax in enumerate(axes):
    for i,r in enumerate(rows):
        g=r['judged_graph']
        value=[g['format_valid_rate'],g['C_effective'],g['A'],r['strict_effective_yield']][panel]
        label=[f"{g['valid']}/{r['fully_assessed']}",f"{g['C_effective_count']}/{g['valid']}",
               f"{g['A_units']} units\n{g['A_pairs']} pairs",f"{r['strict_effective_count']}/{r['fully_assessed']}"][panel]
        if value is not None:
            ax.bar(i,100*value,color=COLORS[i],width=.65,hatch=['','//','..'][i])
            ax.text(i,100*value+2,label,ha='center',va='bottom',fontsize=8)
    ax.set_ylim(0,125)
    ax.set_yticks([0,25,50,75,100])
    ax.set_xticks(range(3),NAMES,rotation=25,ha='right',fontsize=8)
    ax.set_xlabel(['Strict JSON / schema\nfully judged cohort','Effective consistency C\nvalid graph denominator',
                   'Cross-branch agreement A\nunit-balanced mean','Privacy-strict effective yield\nfully judged denominator'][panel],fontsize=9)
    ax.set_ylabel('%' if panel==0 else '')
fig.subplots_adjust(bottom=.35,wspace=.3)
save(fig,folder,'03_consistency_agreement')
