"""One requested curve page; --metric exports a larger two-panel detail."""
import argparse
from plot_style import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--regime',choices=DATA['regimes'],required=True)
    p.add_argument('--screen',choices=DATA['screens'],required=True)
    p.add_argument('--metric',choices=[x[0] for x in METRICS]);args=p.parse_args()
    metrics=[m for m in METRICS if not args.metric or m[0]==args.metric]
    if args.metric:
        fig,axes=plt.subplots(1,2,figsize=(11,3.9))
        for dim,ax in zip([1,2],axes):panel(ax,args.regime,args.screen,dim,*metrics[0])
        fig.subplots_adjust(left=.075,right=.99,top=.83,bottom=.22,wspace=.25)
    else:
        fig,axes=plt.subplots(2,3,figsize=(13,7.2))
        for dim,row in zip([1,2],axes):
            for ax,(metric,label) in zip(row,metrics):panel(ax,args.regime,args.screen,dim,metric,label)
        fig.subplots_adjust(left=.065,right=.99,top=.90,bottom=.12,wspace=.27,hspace=.37)
    legend(fig)
    fig.text(.065,.015,'Filled: 5 valid branches (C), 10 comparable branch pairs (A). Hollow: partial support.\n'
             'Missing scores stay blank; measured zeros are plotted. Exact denominators: points.csv. One shared S0 per cell; no CI.',fontsize=8,color='#555555')
    save(fig,f'{args.regime}_{args.screen}_{args.metric or "curves"}')

if __name__=='__main__':main()
