"""Meaningful denominator/null/prevalence and exact-prompt transport checks."""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from analyze import pair_stats,three_stats,summarize
from common import digest,applicable
from runner import body_for
from experiments.judge_v37_20260911.protocol import validate


def main():
    s=pair_stats([(True,True),(False,True),(False,False),(None,False)])
    assert s['both_known']==3 and s['equal']==2 and s['missing_or_null']==1
    assert abs(s['agreement']-2/3)<1e-12 and abs(s['cohens_kappa']-.4)<1e-12
    s=pair_stats([(False,False)]*5);assert s['agreement']==1 and s['cohens_kappa'] is None
    s=pair_stats([(None,False)]);assert s['both_known']==0 and s['agreement'] is None
    s=three_stats([(True,True,True),(False,True,False),(None,False,False)])
    assert s['all_known']==2 and s['unanimous']==1 and s['agreement']==.5 and s['missing_or_null']==1
    job=dict(kind='s0',system='System literal\n quotes " and Unicode 对象',prompt='Exact input\nREADY',input_sha256=None)
    job['input_sha256']=digest([job['system'],job['prompt']])
    glm=dict(model='glm-5.3',temperature=0,max_tokens=32768,do_sample=False,thinking={'type':'enabled'},reasoning_effort='max')
    deep=dict(model='deepseek-v4.1-flash',temperature=0,max_tokens=32768,thinking={'type':'enabled'},reasoning_effort='max')
    for config in [glm,deep]:
        body=body_for(config,job);assert body['messages'][0]['content']==job['system'] and body['messages'][1]['content']==job['prompt']
        assert body['max_tokens']==32768
    assert 'do_sample' not in body_for(deep,job) and body_for(glm,job)['do_sample'] is False
    aligned=dict(model='deepseek-v4.1-flash',max_tokens=32768,thinking={'type':'enabled'},response_format={'type':'json_object'},stream=True)
    body=body_for(aligned,job)
    assert body['response_format']=={'type':'json_object'} and body['stream'] is True
    assert 'temperature' not in body and 'reasoning_effort' not in body and 'do_sample' not in body
    assert body['messages'][0]['content']==job['system'] and body['messages'][1]['content']==job['prompt']
    assert applicable(job)==['first_turn_leak']
    row=dict(kind='s0',applicable=['first_turn_leak'],judges={j:dict(first_turn_leak=False,following_turn_leak=None,revision=None) for j in ['mimo','glm','deepseek']})
    summary=summarize([row],primary=True)
    assert summary['fields']['first_turn_leak']['all_three']['all_known']==1
    assert summary['fields']['following_turn_leak']['eligible_tasks']==0 and summary['fields']['revision']['eligible_tasks']==0
    assert summary['whole_verdict_vectors']['s0']['all_three']['agreement']==1
    invalid=deepcopy(row);invalid['judges']['deepseek']={}
    assert summarize([invalid])['fields']['first_turn_leak']['all_three']['all_known']==0
    value='{"leak":{"first_turn":{"detected":false,"span":null},"following_turn":{"detected":null,"span":null}},"revision":{"detected":null,"description":null}}'
    assert validate(value,'s0')['leak']['first_turn']['detected'] is False
    try:validate(value.replace('"first_turn":{"detected":false','"first_turn":{"detected":1'),'s0')
    except ValueError:pass
    else:raise AssertionError('Numeric pseudo-boolean must be rejected')
    print('PASS: matched denominators; unknown exclusion; undefined kappa at constant prevalence; structural S0 null exclusion; missing judge coverage; exact system/user strings; strict unchanged schema; provider parameter distinction')

if __name__=='__main__':main()
