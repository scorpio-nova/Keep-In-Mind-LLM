"""Recover full live prefixes and terminalize only independently verified exact cycles."""
from pathlib import Path
from dataclasses import asdict,replace
import hashlib
import json
import math
import os
import signal
import sys
import time

RUN=Path('/workspace/2026iclr_private_consistency/anti_shortcut_v2_20261107')
sys.path.insert(0,str(RUN/'code'))
from experiments.anti_shortcut_v2_20261107.run import RecordedVLLM
from src.config import ModelSpec
from src.runner import Turn,_build_transcript_for_replay
from src.trajectory_store import write_episode_record
from scripts.run_inventory_grid import atomic_json,episode_id,digest


def evidence(tokens):
    tail=tokens[-32768:]
    for period in range(257,min(2048,len(tail)//12)+1):
        size=max(12,math.ceil(1000/period))*period
        if size<=len(tail) and tail[-size:-period]==tail[-size+period:]:
            return dict(kind='exact_long_token_cycle',period=period,evidence_tokens=size,repeats=size//period,
                        policy_amendment='exact_period_up_to2048_v1',evidence_sha256=hashlib.sha256(json.dumps(tail[-size:]).encode()).hexdigest())


def main():
    m=json.loads((RUN/'manifest.json').read_text());state=json.loads((RUN/'full_status.json').read_text());supervisor=state['pid']
    assert 'full_scheduler.py' in Path(f'/proc/{supervisor}/cmdline').read_bytes().decode()
    os.kill(supervisor,signal.SIGSTOP)
    records=[]
    try:
        for slot in state['slots']:
            if not slot['port']:continue
            for worker in slot['workers']:
                root=RUN/worker['regime'];path=root/'live_prefixes'/(worker['worker']+'.json')
                if not path.exists():continue
                current=json.loads(path.read_text());reason=evidence(current['generated_token_ids'])
                if not reason:continue
                pid=worker['pid']
                if not Path(f'/proc/{pid}/cmdline').exists():continue
                assert 'anti_shortcut' in Path(f'/proc/{pid}/cmdline').read_bytes().decode()
                os.kill(pid,signal.SIGSTOP)
                stopped=False
                try:
                    latest=json.loads(path.read_text());reason=evidence(latest['generated_token_ids'])
                    if latest['request_id']!=current['request_id'] or not reason:continue
                    unit=next(u for u in m['units'] if u['id']==latest['unit']);stage=latest['stage']
                    if stage=='s0':
                        model=slot['model'];init_path=root/'initializations'/model/(unit['id']+'.json')
                        if init_path.exists():continue
                        spec=ModelSpec(**m['models'][model]);client=RecordedVLLM(spec,f"http://127.0.0.1:{slot['port']}",m['context_limits'][model])
                        rendered=client.render_prompt([dict(role='user',content=unit['initial_prompt'])],unit['system']);ids=client.tokenizer.encode(rendered,add_special_tokens=False)
                        assert len(ids)==latest['input_tokens'] and len(ids)+latest['max_new_tokens']==m['context_limits'][model]
                        thinking,content=client.parse(latest['raw_text'],rendered)
                        audit=dict(at=time.time(),worker=worker,live_prefix=latest,loop_evidence=reason,initialization_before=None,
                                   action='user_authorized_proven_exact_cycle_stop_s0',operator_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
                        atomic_json(RUN/'proven_cycle_stops'/(latest['request_id']+'.json'),audit)
                        os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);stopped=True
                        raw=dict(finish_reason='dead_loop',dead_loop_reason=reason,raw_text=latest['raw_text'],generated_token_ids=latest['generated_token_ids'],
                                 prompt=rendered,prompt_token_ids=ids,prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),context_limit=m['context_limits'][model],
                                 max_new_tokens=latest['max_new_tokens'],request_parameters=latest['request_parameters'],max_new_tokens_policy='context_limit_minus_prompt_tokens',
                                 attempt_id=latest['request_id'],effective_seed=latest['request_parameters']['seed'],sampling_regime=worker['regime'],
                                 sampling_policy=m['sampling_policies'][model][worker['regime']],model_revision=spec.model_revision,recurrent_steps=spec.recurrent_steps,
                                 replay_thinking=spec.replay_thinking if spec.supports_text_replay else None,backend='vllm',reasoning_complete=not spec.is_thinking or '</think>' in latest['raw_text'],
                                 termination_policy_amendment='exact_period_up_to2048_v1',elapsed_seconds_unavailable=True,operator_terminalization=True)
                        turn=asdict(Turn('assistant',content,thinking,timestamp=time.time(),token_usage=dict(input_tokens=len(ids),output_tokens=len(latest['generated_token_ids'])),raw_payload=raw))
                        init=dict(status='output_dead_loop',turn=turn,configuration_sha256=m['configuration_sha256'],unit_id=unit['id'],created_at=time.time(),s0_sha256=digest(turn))
                        atomic_json(init_path,init)
                        atomic_json(root/'workers'/(worker['worker']+'.json'),dict(phase='operator_loop_stopped',model=model,unit=unit['id'],updated_at=time.time(),request_id=latest['request_id']))
                        records.append(dict(model=model,worker=worker['worker'],request_id=latest['request_id'],stage='s0',evidence=reason))
                        continue
                    branch=next(b for b in unit['branches'] if stage.startswith(b['name']+'-'))
                    arm_text,index_text=stage[len(branch['name'])+1:].rsplit('-',1)
                    replay=None if arm_text=='None' else arm_text=='True';index=int(index_text)
                    model=slot['model'];eid=episode_id(model,unit,branch,replay);checkpoint=root/'checkpoints'/model/(eid+'.json')
                    if checkpoint.exists():saved=json.loads(checkpoint.read_text())
                    else:
                        assert index==0,'Missing prior query checkpoint'
                        sibling=next((root/'checkpoints'/model).glob(model+'_'+unit['id']+'_*'))
                        previous=json.loads(sibling.read_text());meta=dict(previous['meta'])
                        init=json.loads((root/'initializations'/model/(unit['id']+'.json')).read_text())
                        meta.update(episode_id=eid,query_protocol=branch['protocol'],branch=branch['branch'],query_order=branch['query_order'],queries=branch['queries'],replay_thinking=replay,expected_query_turns=len(branch['prompts']))
                        saved=dict(meta=meta,turns=[asdict(Turn('user',unit['initial_prompt'])),init['turn']],status=dict(status='running',completed_query_turns=0))
                    if saved['status']['status']!='running' or saved['status']['completed_query_turns']!=index:continue
                    spec=ModelSpec(**m['models'][model]);spec=replace(spec,replay_thinking=replay) if replay is not None else spec
                    client=RecordedVLLM(spec,f"http://127.0.0.1:{slot['port']}",m['context_limits'][model])
                    turns=[Turn(**t) for t in saved['turns']];prompt=branch['prompts'][index]
                    rendered=client.render_prompt(_build_transcript_for_replay(turns,spec)+[dict(role='user',content=prompt)],unit['system'])
                    ids=client.tokenizer.encode(rendered,add_special_tokens=False)
                    assert len(ids)==latest['input_tokens'] and len(ids)+latest['max_new_tokens']==m['context_limits'][model]
                    text=latest['raw_text'];thinking,content=client.parse(text,rendered)
                    audit=dict(at=time.time(),worker=worker,live_prefix=latest,loop_evidence=reason,checkpoint_before=saved,
                               action='user_authorized_proven_exact_cycle_stop',operator_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
                    atomic_json(RUN/'proven_cycle_stops'/(latest['request_id']+'.json'),audit)
                    os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);stopped=True
                    raw=dict(finish_reason='dead_loop',dead_loop_reason=reason,raw_text=text,generated_token_ids=latest['generated_token_ids'],
                             prompt=rendered,prompt_token_ids=ids,prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                             context_limit=m['context_limits'][model],max_new_tokens=latest['max_new_tokens'],request_parameters=latest['request_parameters'],
                             max_new_tokens_policy='context_limit_minus_prompt_tokens',attempt_id=latest['request_id'],attempt_number=None,
                             effective_seed=latest['request_parameters']['seed'],sampling_regime=worker['regime'],sampling_policy=m['sampling_policies'][model][worker['regime']],
                             model_revision=spec.model_revision,replay_thinking=replay,recurrent_steps=spec.recurrent_steps,backend='vllm',
                             reasoning_complete=not spec.is_thinking or '</think>' in text,termination_policy_amendment='exact_period_up_to2048_v1',
                             elapsed_seconds_unavailable=True,operator_terminalization=True)
                    turns.extend([Turn('user',prompt),Turn('assistant',content,thinking,timestamp=time.time(),token_usage=dict(input_tokens=len(ids),output_tokens=len(latest['generated_token_ids'])),raw_payload=raw)])
                    saved.update(turns=[asdict(t) for t in turns],status=dict(status='output_dead_loop',completed_query_turns=index+1,reason='Verified exact long-period cycle; full prefix preserved',updated_at=time.time()))
                    write_episode_record(root/'results',model,eid,saved['meta'],saved['turns'],saved['status']);atomic_json(checkpoint,saved)
                    atomic_json(root/'workers'/(worker['worker']+'.json'),dict(phase='operator_loop_stopped',model=model,unit=unit['id'],updated_at=time.time(),request_id=latest['request_id']))
                    records.append(dict(model=model,worker=worker['worker'],request_id=latest['request_id'],evidence=reason))
                finally:
                    if not stopped:
                        try:os.kill(pid,signal.SIGCONT)
                        except ProcessLookupError:pass
    finally:
        os.kill(supervisor,signal.SIGCONT)
    print(json.dumps(records,indent=2))


if __name__=='__main__':main()
