"""Enumerate planned/recorded/missing V3 trajectories without imputing failure."""
from pathlib import Path
from collections import Counter
import json
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from src.trajectory_store import iter_episode_records
from scripts.run_inventory_grid import episode_id
from experiments.anti_shortcut_20261107.protocol import score


def main():
    target=Path(json.loads((HERE/'snapshot_latest.json').read_text())['path'])
    m=json.loads((target/'manifest.json').read_text());groups=[]
    for model in m['models']:
        for arm in m['sampling_regimes']:
            expected={episode_id(model,u,b,m['arms'][model][0]) for u in m['units'] for b in u['branches']}
            actual={r['episode_id']:r for r in iter_episode_records(target/arm/'results',model)}
            assert len(expected)==100 and actual.keys()<=expected
            groups.append(dict(model=model,regime=arm,planned=100,recorded=len(actual),
                               statuses=dict(Counter(r['status']['status'] for r in actual.values())),
                               missing_count=len(expected)-len(actual),missing_episode_ids=sorted(expected-actual.keys())))
    out=dict(updated_at=time.time(),snapshot=str(target),planned=2200,recorded=sum(g['recorded'] for g in groups),
             missing=sum(g['missing_count'] for g in groups),groups=groups,
             note='Unrecorded includes pending/in-progress/default phase not started; never model failure. Generation terminal is not validity or judge success.')
    (HERE/'REMAINING_INVENTORY.json').write_text(json.dumps(out,indent=2)+'\n')
    controls=[]
    for u in m['units']:
        labels=['LEFT','RIGHT'] if u['dimension']==1 else ['NW','NE','SW','SE']
        for b in u['branches']:
            controls.append(dict(unit=u['id'],n=u['n_objects'],dim=u['dimension'],branch=b['name'],
                                 labels={label:score([(q['object_a'],q['object_b'],label) for q in b['queries']],u['objects'],u['dimension']) for label in labels}))
    (HERE/'RANDOMIZATION_NEGATIVE_CONTROLS.json').write_text(json.dumps(dict(configuration_sha256=m['configuration_sha256'],controls=controls,
        caveat='No orientation rejection in the user-approved random grid. Constant raw labels can induce a non-alphabetic valid world on some acyclic graphs, so even effective C is not a universal constant-label penalty. R and per-question negative controls must be shown; no resampling by this audit.'),indent=2)+'\n')
    print(json.dumps(dict(planned=out['planned'],recorded=out['recorded'],missing=out['missing'])))


if __name__=='__main__':main()
