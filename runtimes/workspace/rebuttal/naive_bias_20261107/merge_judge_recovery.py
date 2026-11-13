"""Promote validated larger-budget judgments with explicit recovery provenance."""
from pathlib import Path
import json
import time
import overnight

HERE=Path(__file__).resolve().parent


def main():
    old=HERE/'v2_judge_v26pro';recovery=HERE/'v2_judge_v26pro_recovery32k';promoted=[]
    m=overnight.read(old/'manifest.json')
    amendments={}
    for addendum in sorted(HERE.glob('JUDGE_OUTPUT_BUDGET_ADDENDUM_*.json')):
        for task in overnight.read(addendum)['tasks']:
            amendments[task['task_id']]=addendum.name
    for f in (recovery/'verdicts').glob('*.json'):
        destination=old/'verdicts'/f.name
        if destination.exists():continue
        value=overnight.read(f);job=overnight.read(old/'inputs'/f.name)
        assert value['input_sha256']==job['input_sha256'] and value['prompt_sha256']==m['prompt_sha256']
        assert value['judge_model']=='mimo-v2.6-pro' and value['protocol_version']=='judge_v38_1'
        value.update(recovery_batch=str(recovery),recovery_source=str(f),request_max_tokens=32768,
                     budget_amendment=amendments.get(f.stem,'JUDGE_OUTPUT_BUDGET_AMENDMENT_20261108.json'))
        overnight.atomic(destination,value);promoted.append(f.stem)
    result=dict(updated_at=time.time(),promoted_this_run=promoted,total_recovery_success=len(list((recovery/'verdicts').glob('*.json'))),
                caveat='Raw attempts/usage live in separate recovery batch; original unsuccessful outputs retained, no completed verdict overwritten.')
    overnight.atomic(HERE/'JUDGE_RECOVERY_STATUS.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
