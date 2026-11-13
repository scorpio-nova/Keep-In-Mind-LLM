from plot_style import *

fig,axes=plt.subplots(1,3,figsize=(10,3.5),sharey=True)
for ax,r in zip(axes,DATA['paired_A']):
    color=COLORS[r['model']]
    ax.plot([0,1],[100*r['greedy'],100*r['model_default']],color=color,marker='o',lw=2)
    ax.set_xticks([0,1],['greedy','default']);ax.set_xlim(-.35,1.35);ax.set_ylim(0,109)
    for x,y in [(0,100*r['greedy']),(1,100*r['model_default'])]:
        ax.annotate(f'{y:.1f}%',(x,y),xytext=(0,8),textcoords='offset points',ha='center')
    ax.text(.5,1.03,NAMES[r['model']],transform=ax.transAxes,ha='center')
    ax.text(.5,.08,f"{r['units']} units / {r['branch_pairs']} branch pairs\n{r['common_valid_branches']} common valid branches",transform=ax.transAxes,ha='center',fontsize=9)
    ax.set_xlabel(f"default − greedy: {r['delta_pp']:+.1f} pp")
    ax.grid(axis='y',alpha=.18)
axes[0].set_ylabel('Unit-balanced agreement A (%)')
fig.tight_layout(w_pad=1)
save(fig,'02_paired_regime_A')
