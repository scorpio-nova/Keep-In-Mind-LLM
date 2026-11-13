"""Descriptive per-N curves; missing requests remain missing, never zero-filled."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'scoring/scores.json').read_text())
out=ROOT/'curves';out.mkdir(exist_ok=True)
for model in ['base8','base32','cvrr8']:
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for ax,(metric,label) in zip(axes,[('object_f1','Object inventory F1'),('horizontal_type_pair_f1','Typed horizontal relation F1'),('exact_ordered_scene','Exact ordered scene')]):
        arms=sorted({r['arm'] for r in data['summaries'] if r['kind']==model})
        for arm in arms:
            rows=sorted([r for r in data['summaries'] if r['kind']==model and r['arm']==arm and r['n_objects']!='all'],key=lambda r:r['n_objects'])
            rows=[r for r in rows if r[metric] is not None]
            if rows:
                ax.plot([r['n_objects'] for r in rows],[r[metric] for r in rows],marker='o',markersize=3,label=arm)
        ax.set(xlabel='Number of objects (5 planned scenes each)',ylabel=label,ylim=(-.03,1.03),xticks=range(3,11));ax.grid(alpha=.2)
    if arms:axes[-1].legend(fontsize=7,loc='best')
    fig.suptitle(model+' | Descriptive development-extension curves; missing outputs excluded')
    for ext in ['png','pdf','svg']:fig.savefig(out/f'{model}.{ext}',dpi=180)
    plt.close(fig)
