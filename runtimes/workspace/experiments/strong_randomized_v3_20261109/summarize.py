"""Read-only per-N graph/agreement summaries; no semantic judge or model calls."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import itertools
import json
import time

from metrics import agreement
from worker import atomic,read,sha


def summarize(root):
    m=read(root/'manifest.json');rows=[];pairs=[];all_records=[]
    for regime in m['sampling_regimes']:
        for key in m['models']:
            for unit in m['units']:
                records=[]
                for branch in unit['branches']:
                    p=root/regime/'results'/key/(unit['id']+'_'+branch['name']+'.json')
                    if not p.exists():continue
                    record=read(p)
                    s0=read(root/'shared_s0'/key/(unit['id']+'.json'))
                    assert record['s0_sha256']==s0['s0_sha256']==sha(s0['turn'])
                    assert record['turns'][1]==s0['turn']
                    assert record['configuration_sha256']==m['configuration_sha256']
                    records.append(record)
                all_records.extend(records)
                row=dict(model=key,regime=regime,unit_id=unit['id'],n=unit['n_objects'],dim=unit['dimension'],
                    planned=5,terminal=len(records),generation_complete=sum(r['status']=='complete' for r in records),
                    statuses=dict(Counter(r['status'] for r in records)),unique_s0=int(bool(records)))
                for field,prefix in [('metrics','legacy'),('strict_metrics','strict')]:
                    valid=[r for r in records if r['status']=='complete' and r[field]['valid']]
                    count=sum(r[field]['consistent'] is True for r in valid)
                    row.update({prefix+'_valid':len(valid),prefix+'_C_raw_count':count,
                        prefix+'_C_raw':count/len(valid) if valid else None,
                        prefix+'_C_effective_count':sum(r[field]['success'] is True for r in valid),
                        prefix+'_constant_label_count':sum(len({e[2] for e in r[field]['edges']})==1 for r in valid)})
                    values=[]
                    for a,b in itertools.combinations(valid,2):
                        assert a['s0_sha256']==b['s0_sha256']
                        value=agreement(a[field]['edges'],b[field]['edges'],unit['objects'],unit['dimension'])
                        values.append(value)
                        pairs.append(dict(model=key,regime=regime,unit_id=unit['id'],parser=prefix,
                            left=a['branch'],right=b['branch'],agreement=value,s0_sha256=a['s0_sha256']))
                    row[prefix+'_A']=sum(values)/len(values) if values else None
                    row[prefix+'_A_pairs']=len(values)
                rows.append(row)
    summary=dict(at=time.time(),configuration_sha256=m['configuration_sha256'],planned=600,
        terminal=len(all_records),generation_complete=sum(r['status']=='complete' for r in all_records),
        statuses=dict(Counter(r['status'] for r in all_records)),per_unit=rows,agreement_pairs=pairs,
        semantic_privacy='unknown_no_paid_judge_called',
        inferential_limit='Each model/N/dimension has only one realized S0; up to 10 branch pairs are not independent worlds',
        old_results_imported=False)
    atomic(root/'analysis/RESULTS.json',summary)
    csvpath=root/'analysis/metrics_by_n_dimension.csv';temp=csvpath.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        fields=[k for k in rows[0] if k!='statuses'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:row[k] for k in fields})
    temp.replace(csvpath)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--watch',action='store_true');a=p.parse_args();r=Path(a.root)
    while True:
        s=summarize(r)
        if s['terminal']==600:
            atomic(r/'analysis/COMPLETION_AUDIT.json',dict(status='verified',terminal=600,
                shared_original_s0_verified_for_every_record=True,configuration_sha256=s['configuration_sha256'],at=time.time()))
            break
        if not a.watch:break
        status=read(r/'status.json') if (r/'status.json').exists() else {}
        if status.get('state')=='needs_attention':
            atomic(r/'analysis/NEEDS_ATTENTION.json',dict(at=time.time(),status=status));break
        time.sleep(60)
