"""Enumerate every frozen candidate slot, keeping absent and failed distinct."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.trajectory_store import iter_episode_records
from scripts.run_inventory_grid import episode_id


def main():
    target=Path(json.loads((HERE/'v2_snapshot_latest.json').read_text())['path'])
    m=json.loads((target/'manifest.json').read_text())
    groups=[];planned=0
    for model in m['models']:
        for arm in m['sampling_regimes']:
            expected={episode_id(model,u,b,replay):u['id'] for u in m['units'] for replay in m['arms'][model]
                      for b in u['branches'] if b['protocol']!='lex_control' or model in m['pilot_models']}
            actual={r['episode_id']:r for r in iter_episode_records(target/arm/'results',model)}
            assert actual.keys()<=expected.keys(),(model,arm,'unexpected slot')
            planned+=len(expected)
            groups.append(dict(model=model,regime=arm,planned=len(expected),recorded=len(actual),
                               statuses=dict(Counter(r['status']['status'] for r in actual.values())),
                               unrecorded_count=len(expected)-len(actual),
                               unrecorded_episode_ids=sorted(expected.keys()-actual.keys()),
                               unfinished_unit_ids=sorted({expected[k] for k in expected.keys()-actual.keys()})))
    assert planned==m['total_sequences']==22880
    out=dict(updated_at=time.time(),snapshot=str(target),configuration_sha256=m['configuration_sha256'],planned_candidate_slots=planned,
             recorded=sum(g['recorded'] for g in groups),unrecorded=sum(g['unrecorded_count'] for g in groups),models=groups,
             caveat='Full-grid candidate inventory, not a claim all models have started. Unrecorded includes in-progress and not-yet-started slots, not model failure. Existing model failures remain terminal; no selective resampling.')
    (HERE/'REMAINING_INVENTORY.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['planned_candidate_slots','recorded','unrecorded']}))


if __name__=='__main__':main()
