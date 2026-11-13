import base64
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    def load(path,default=None):return json.loads(path.read_text()) if path.exists() else default
    protocol=load(ROOT/'protocol.json')
    manifest=load(ROOT/'data/manifest.json')
    cases=[]
    for c in sorted(manifest['cases'],key=lambda c:(c['n_objects'],c['case_id'])):
        gt=load(ROOT/'data'/c['ground_truth'])
        image='data:image/png;base64,'+base64.b64encode((ROOT/'data'/c['image']).read_bytes()).decode()
        order=[{'color':o['color'],'shape':o['shape']} for o in sorted(gt['objects'],key=lambda o:o['pixel_coords'][0])]
        cases.append({**c,'original':image,'expected':order})
    records={}
    for kind in ['base8','base32','cvrr8']:
        records[kind]=[load(p) for p in sorted((ROOT/'results'/kind).glob('*.json'))]
    curves={}
    for kind in ['base8','base32','cvrr8']:
        p=ROOT/'curves'/f'{kind}.png'
        if p.exists():curves[kind]='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
    final=load(ROOT/'FINALIZATION_STATUS.json')
    payload={'protocol':protocol,'cases':cases,'records':records,'curves':curves,'final':final,
        'status':load(ROOT/'FULL_STATUS.json',{'status':'awaiting_launch'}),
        'scores':load(ROOT/'scoring/scores.json',{'rows':[],'summaries':[],'missing':[]})}
    template=(ROOT/'dashboard_template.html').read_text()
    target=ROOT/'dashboard/index.html';target.parent.mkdir(exist_ok=True)
    tmp=target.with_suffix('.tmp');tmp.write_text(template.replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')));tmp.replace(target)
    print('dashboard updated',len(payload['scores']['rows']),flush=True)


if __name__=='__main__':main()
