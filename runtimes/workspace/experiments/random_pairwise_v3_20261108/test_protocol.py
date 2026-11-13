"""No-GPU integration checks for the shared-S0 and phase-order invariants."""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import copy
import json
import re
import tempfile
import time
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.random_pairwise_v3_20261108 import run
from src.runner import Turn
from src.trajectory_store import iter_episode_records
from experiments.anti_shortcut_20261107.protocol import normalize


class FakeClient:
    s0_calls=0
    def __init__(self,spec,*args):self.model=spec
    def call(self,messages,system):
        if messages[-1]['content'].startswith('Here are'):
            FakeClient.s0_calls+=1;content='READY';thinking='Private reasoning placeholder.'
        else:
            ids=re.findall(r'^\s*(q\d+):',messages[-1]['content'],re.M)
            label='NW' if 'NW, NE, SW, SE' in messages[-1]['content'] else 'LEFT'
            content=json.dumps([dict(query_id=q,relation=label) for q in ids]);thinking='Reasoning.'
        return Turn('assistant',content,thinking,timestamp=time.time(),raw_payload=dict(finish_reason='stop',reasoning_complete=True,request_parameters=copy.deepcopy(self.sampling)))


def main():
    manifest=json.loads((Path(__file__).parent/'manifest.json').read_text())
    assert len(manifest['units'])==20 and all(len(u['branches'])==5 for u in manifest['units'])
    for unit in manifest['units']:
        expected=set(__import__('itertools').combinations(sorted(unit['objects']),2))
        for branch in unit['branches']:
            assert {tuple(sorted((q['object_a'],q['object_b']))) for q in branch['queries']}==expected
            assert len({q['query_id'] for q in branch['queries']})==len(expected)
    assert normalize([('B','A','RIGHT'),('A','C','LEFT'),('B','C','LEFT')],['A','B','C'],1)==normalize([('A','B','LEFT'),('A','C','LEFT'),('C','B','RIGHT')],['A','B','C'],1)
    model='qwen3-4b-thinking';m=copy.deepcopy(manifest);m['models']={model:m['models'][model]};m['arms']={model:[True]};m['source_sha256']={};m['deadline']=time.time()+300
    original=run.legacy.RecordedVLLM;run.legacy.RecordedVLLM=FakeClient
    with tempfile.TemporaryDirectory() as d:
        parent=Path(d);(parent/'manifest.json').write_text(json.dumps(m))
        args=SimpleNamespace(run=d,model=model,regime='model_default',worker='test',endpoint='fake',limit_branches=None)
        try:run.worker(args)
        except AssertionError as exc:assert 'Global greedy' in str(exc)
        else:raise AssertionError('Default phase incorrectly launched before greedy')
        args.regime='greedy';run.worker(args);assert run.completed(parent,m,model,'greedy')==100
        assert FakeClient.s0_calls==20
        args.regime='model_default';run.worker(args);assert run.completed(parent,m,model,'model_default')==100
        assert FakeClient.s0_calls==20,'Default must not regenerate S0'
        grouped={}
        for arm in ['greedy','model_default']:
            records=list(iter_episode_records(parent/arm/'results'));assert len(records)==100
            for record in records:
                meta=record['meta'];first=record['turns'][1]
                uid=meta['unit_id'];grouped.setdefault(uid,[]).append((meta['s0_sha256'],first))
                assert meta['replay_thinking'] is True
        assert len(grouped)==20
        for rr in grouped.values():
            assert len(rr)==10 and len({v[0] for v in rr})==1 and all(v[1]==rr[0][1] for v in rr)
        # Resume must neither duplicate model output nor create new S0.
        run.worker(args);assert FakeClient.s0_calls==20
    run.legacy.RecordedVLLM=original
    print('PASS: 20 shared S0, 100+100 branches, exact cross-regime thinking/answer reuse, global greedy barrier, normalized orientation, restart idempotence')


if __name__=='__main__':main()
