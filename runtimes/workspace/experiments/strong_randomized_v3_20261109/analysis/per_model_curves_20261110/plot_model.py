import argparse
from plot_style import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--dim',type=int,choices=[1,2],required=True)
    p.add_argument('--regime',choices=DATA['regimes'],required=True);p.add_argument('--screen',choices=DATA['screens'],required=True)
    p.add_argument('--model',choices=MODELS,required=True);a=p.parse_args()
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.2),sharey=True)
    fig.subplots_adjust(left=.10,right=.985,top=.85,bottom=.46,wspace=.40)
    for ax,metric in zip(axes,['C_raw','A']):panel(ax,a.model,a.regime,a.screen,a.dim,metric,LABELS[metric])
    caption(fig,a.regime,a.screen,a.dim,model=a.model)
    save(fig,f'model_{a.model}_{a.screen}_{a.regime}_{a.dim}d')

if __name__=='__main__':main()
