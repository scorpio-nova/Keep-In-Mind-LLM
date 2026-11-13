#!/usr/bin/env python3
"""Audit all planned slots in a stopped generation snapshot, without publishing it."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, hashlib, json, sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.run_inventory_grid import episode_id
from src.trajectory_store import iter_episode_records, episode_source_sha256
from experiments.local_alignment_20260926.evaluate import score, failure_category


def audit(source):
    manifest=json.loads((source/'manifest.json').read_text())
    state=json.loads((source/'scheduler_state.json').read_text())
    assert state['status'] in ['generation_finished','generation_deadline_reached'], 'Requires a stopped snapshot'
    totals=[];slots=[];strata=defaultdict(Counter)
    for model in manifest['models']:
        records={r['meta']['episode_id']:r for r in iter_episode_records(source/'results',model)}
        expected={episode_id(model,u,b,a) for u in manifest['units'] for a in manifest['arms'][model] for b in u['branches']}
        assert set(records)<=expected, (model,'unexpected episode')
        counts=Counter()
        for unit in manifest['units']:
            for arm in manifest['arms'][model]:
                for branch in unit['branches']:
                    eid=episode_id(model,unit,branch,arm);record=records.get(eid)
                    cp=source/'checkpoints'/model/(eid+'.json')
                    checksum=None
                    if record:
                        assert record['meta']['configuration_sha256']==manifest['configuration_sha256']
                        checksum=episode_source_sha256(record['meta'],record['turns'],record['status'])
                        assert record['source_sha256']==checksum
                        result,tags=score(record);category=failure_category(record,result,tags)
                        disposition='terminal_record'
                    elif cp.exists():
                        checkpoint=json.loads(cp.read_text())
                        assert checkpoint['meta']['configuration_sha256']==manifest['configuration_sha256']
                        # A checkpoint without a final outcome is not a negative model judgment.
                        category='scheduling_unfinished';disposition='unfinished_checkpoint'
                        checksum=hashlib.sha256(cp.read_bytes()).hexdigest()
                    else:
                        category='scheduling_unfinished';disposition='no_final_record_or_checkpoint'
                    counts[category]+=1
                    key=(model,unit['dimension'],unit['n_objects'],unit['language'],unit['initial_condition'],str(arm))
                    strata[key][category]+=1
                    slots.append(dict(model=model,episode_id=eid,unit=unit['id'],replay=arm,
                                      category=category,disposition=disposition,source_sha256=checksum))
        assert sum(counts.values())==len(expected)
        totals.append(dict(model=model,planned=len(expected),recorded_trajectories=len(records),
                           complete_units=state['completed_units'][model],categories=dict(counts)))
    return dict(configuration_sha256=manifest['configuration_sha256'],scheduler_status=state['status'],
                scope='All candidate slots in this stopped snapshot, including deferred and never-started models; not a publication cohort',
                missingness_note='Scheduling gaps are not model failures. Task order can make partial coverage unbalanced across dimension, size, language or prompt.',
                models=totals,slots=slots,
                strata=[dict(model=k[0],dimension=k[1],n=k[2],language=k[3],condition=k[4],replay=k[5],counts=dict(v)) for k,v in strata.items()])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=audit(args.source);args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'sealed_grid_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    categories=sorted({c for m in report['models'] for c in m['categories']})
    with (args.output/'sealed_grid_counts.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['model','planned','recorded_trajectories','complete_units',*categories]);writer.writeheader()
        for m in report['models']:
            writer.writerow({**{k:v for k,v in m.items() if k!='categories'},**{c:m['categories'].get(c,0) for c in categories}})
    print('Audited',len(report['slots']),'planned slots; raw results and publication index unchanged')


if __name__=='__main__':main()
