import argparse
from plot_style import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--regime',choices=DATA['regimes'],required=True)
    p.add_argument('--screen',choices=DATA['screens'],required=True);args=p.parse_args()
    fig,axes=plt.subplots(2,2,figsize=(11,4.8))
    for dim,row in zip([1,2],axes):
        for ax,key,label,limit in zip(row,['valid','A_pairs'],['C: valid graphs / 5','A: comparable branch pairs / 10'],[5,10]):
            arr=np.array([[next(r[key] for r in DATA['points'] if (r['regime'],r['screen'],r['dim'],r['model'],r['n'])==(args.regime,args.screen,dim,m,n)) for n in range(3,13)] for m in DATA['models']])
            ax.imshow(arr,vmin=0,vmax=limit,cmap='Blues',aspect='auto')
            for i in range(3):
                for j in range(10):
                    v=arr[i,j];ax.text(j,i,str(v),ha='center',va='center',fontsize=9,color='white' if v>limit*.55 else '#333333')
            ax.set_xticks(range(10),range(3,13));ax.set_yticks(range(3),['Nanbeige','Llama','Qwen'])
            ax.set_xlabel(f'N, {dim}D: {label}');ax.tick_params(length=0)
    fig.subplots_adjust(left=.08,right=.99,top=.98,bottom=.14,hspace=.45,wspace=.25)
    fig.text(.08,.02,'Zero in this coverage chart means no denominator, not a measured zero C/A. Unknown judges never pass privacy filters.',fontsize=8)
    save(fig,f'{args.regime}_{args.screen}_coverage')

if __name__=='__main__':main()
