from plot_common import *

folder,data=load()
fig,axes=plt.subplots(1,3,figsize=(13,4.1))
labels=[f'{name} / {dim}D' for name in NAMES for dim in [1,2]]
matrix=np.full((6,10),np.nan)
ceff=np.full((6,10),np.nan)
agreement=np.full((6,10),np.nan)
annotations={}
for i,m in enumerate(MODELS):
    for dim in [1,2]:
        for n in range(3,13):
            r=next(r for r in data['strata'] if (r['model'],r['regime'],r['n'],r['dim'])==(m,'greedy',n,dim))
            row=2*i+dim-1
            matrix[row,n-3]=r['fully_assessed']
            ceff[row,n-3]=r['judged_graph']['C_effective'] if r['judged_graph']['C_effective'] is not None else np.nan
            agreement[row,n-3]=r['judged_graph']['A'] if r['judged_graph']['A'] is not None else np.nan
            annotations[row,n-3]=r
for panel,(ax,values) in enumerate(zip(axes,[matrix,ceff,agreement])):
    cmap=plt.get_cmap('cividis').copy();cmap.set_bad('#EEEEEE')
    im=ax.imshow(values,cmap=cmap,vmin=0,vmax=5 if panel==0 else 1,aspect='auto')
    for row in range(6):
        for col in range(10):
            value=values[row,col]
            r=annotations[row,col]
            label=(f'{int(value)}/5' if panel==0 else (f"{r['judged_graph']['C_effective_count']}/{r['judged_graph']['valid']}" if panel==1 else f'{value:.2f}')) if np.isfinite(value) else '—'
            ax.text(col,row,label,ha='center',va='center',fontsize=7,color='white' if np.isfinite(value) and value<(2.5 if panel==0 else .5) else 'black')
    ax.set_xticks(range(10),range(3,13))
    ax.set_yticks(range(6),labels if panel==0 else ['']*6,fontsize=8)
    ax.set_xlabel(['N: fully judged / 5 branches','N: effective C / valid graphs','N: agreement A (>=2 valid branches)'][panel],fontsize=9)
    fig.colorbar(im,ax=ax,shrink=.55,pad=.02)
fig.subplots_adjust(wspace=.2,bottom=.22)
save(fig,folder,'04_by_n_dimension')
