from plot_style import *
import numpy as np

raw=json.loads((HERE.parent/'judged_reports/20261110_094332/DATA.json').read_text())
groups=[(m,r) for m in NAMES for r in ['greedy','model_default']]
fig,axes=plt.subplots(1,2,figsize=(14,5.5),sharey=True,layout='constrained')
for ax,dim in zip(axes,[1,2]):
    matrix=np.full((6,10),np.nan);valid=np.zeros((6,10),dtype=int)
    for i,(m,rg) in enumerate(groups):
        for j,n in enumerate(range(3,13)):
            s=next(x for x in raw['strata'] if x['model']==m and x['regime']==rg and x['dim']==dim and x['n']==n)
            a=s['judged_graph']['A'];valid[i,j]=s['judged_graph']['valid']
            if a is not None:matrix[i,j]=100*a
    cmap=plt.get_cmap('cividis').copy();cmap.set_bad('#EEEEEE')
    im=ax.imshow(matrix,vmin=0,vmax=100,cmap=cmap,aspect='auto')
    for i in range(6):
        for j in range(10):
            v=matrix[i,j];label='—' if np.isnan(v) else f'{v:.0f}'
            label+=f'\n({valid[i,j]}/5)'
            ax.text(j,i,label,ha='center',va='center',fontsize=8,color='white' if not np.isnan(v) and v<45 else 'black')
    ax.set_xticks(range(10),range(3,13));ax.set_xlabel(f'N, {dim}D')
    ax.set_yticks(range(6),[NAMES[m]+' / '+('greedy' if r=='greedy' else 'default') for m,r in groups])
    ax.tick_params(axis='both',length=0)
fig.colorbar(im,ax=axes,label='Within-unit branch agreement A (%)',shrink=.85)
save(fig,'03_unit_A_both_regimes')
