from plot_style import *

fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True,gridspec_kw={'width_ratios':[1,1.2]})
rows=DATA['all_generation'];bounds=DATA['joint_unknown_bounds']
for i,(r,b) in enumerate(zip(rows,bounds)):
    y=len(rows)-1-i;color=COLORS[r['model']];hatch='' if r['regime']=='greedy' else '///'
    axes[0].barh(y,r['strict_C_effective'],height=.58,color=color,hatch=hatch)
    axes[0].text(r['strict_C_effective']+1,y,f"{r['strict_C_effective']}/100",va='center',fontsize=9)
    low=b['confirmed_joint_success'];high=low+b['unknown_judge_graph_success_candidates']
    axes[1].barh(y,low,height=.58,color=color,hatch=hatch)
    if high>low:
        axes[1].barh(y,high-low,left=low,height=.58,color='white',edgecolor=color,hatch='xx')
    label=f'{low}/100' if low==high else f'{low}–{high}/100'
    axes[1].text(high+.25,y,label,va='center',fontsize=9)
axes[0].set_yticks(list(reversed(range(len(rows)))),[NAMES[r['model']]+' / '+('greedy' if r['regime']=='greedy' else 'default') for r in rows])
axes[0].set_xlim(0,105);axes[1].set_xlim(0,13)
axes[0].set_xlabel('Valid, nontrivial consistent graph\nper 100 planned trajectories (%)')
axes[1].set_xlabel('Privacy-strict + valid format + effective C\nper 100 planned trajectories (%)')
axes[1].text(.02,1.02,'Hatched extension: unresolved-label range, not CI',transform=axes[1].transAxes,fontsize=9)
for ax in axes:ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
fig.tight_layout(w_pad=2.0)
save(fig,'01_graph_and_joint_yield')
