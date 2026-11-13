"""V/H/R native-length curves: complete cohorts only, five scenes per N."""
from pathlib import Path
import json
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent

def main():
    data=json.loads((ROOT/'MERGED_PRIMARY_RESULTS.json').read_text())
    plt.rcParams.update({'font.family':'serif','font.size':10,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(12,6.6),sharex=True,sharey=True)
    styles=[('V','Image available (V)','#0072B2'),('H','Retained state (H)','#D55E00'),
            ('R','Same-token reset (R)','#009E73')]
    for ax,summary in zip(axes.flat,data['summaries']):
        key=summary['model'];ax.set_title(summary['label'])
        ax.set_xticks(range(3,11));ax.set_ylim(-2,102);ax.grid(alpha=.15)
        if not summary['complete']:
            ax.text(.5,.5,f"Pending: {summary['n']}/40 audited scenes",ha='center',va='center',transform=ax.transAxes)
            continue
        for arm,label,color in styles:
            points=[]
            for n in range(3,11):
                rows=[r for r in data['rows'] if r['model']==key and r['arm']==arm and r['n_objects']==n]
                assert len(rows)==5
                values=[100*r['horizontal_type_pair_f1'] for r in rows]
                points.append((st.mean(values),st.stdev(values)))
            means=[m for m,s in points]
            ax.plot(range(3,11),means,'o-',lw=1.4,ms=3,label=label,color=color)
            ax.fill_between(range(3,11),[max(0,m-s) for m,s in points],
                            [min(100,m+s) for m,s in points],alpha=.13,color=color,lw=0)
        ax.text(.02,.04,'n = 5 per N; mean ±1 SD',fontsize=8,transform=ax.transAxes)
    axes.flat[-1].axis('off')
    for ax in axes[:,0]:ax.set_ylabel('Horizontal relation F1 (%)')
    for ax in axes[-1,:2]:ax.set_xlabel('Number of objects (N)')
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='upper center',frameon=False)
    fig.text(.5,.01,'Greedy; no experimental generation cap. Qwen: FP32; Gemma/Ministral: BF16. Shared 40 scenes.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.03,1,.94))
    for suffix in ['pdf','png']:
        fig.savefig(ROOT/('PRIMARY_SD.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
