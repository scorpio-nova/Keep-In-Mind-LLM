import argparse
from plot_style import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--dim',type=int,choices=[1,2],required=True)
    p.add_argument('--regime',choices=DATA['regimes'],required=True);p.add_argument('--screen',choices=DATA['screens'],required=True)
    p.add_argument('--metric',choices=['C_raw','A'],required=True);a=p.parse_args()
    fig,axes=plt.subplots(1,3,figsize=(13.2,4.2),sharey=True)
    fig.subplots_adjust(left=.09,right=.985,top=.85,bottom=.46 if a.metric=='A' else .42,wspace=.43)
    for ax,m in zip(axes,MODELS):panel(ax,m,a.regime,a.screen,a.dim,a.metric,NAMES[m])
    caption(fig,a.regime,a.screen,a.dim,a.metric)
    save(fig,f'{a.metric}_{a.screen}_{a.regime}_{a.dim}d')

if __name__=='__main__':main()
