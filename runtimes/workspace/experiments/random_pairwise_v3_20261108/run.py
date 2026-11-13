"""Branch-locked fixed-S0 worker, preserving all raw requests and stop evidence."""
from pathlib import Path
from dataclasses import asdict,replace
import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.anti_shortcut_v2_20261107 import run as legacy
from src import native_inference
from src.config import ModelSpec
from src.runner import Turn,_build_transcript_for_replay
from src.trajectory_store import write_episode_record
from scripts.run_inventory_grid import atomic_json,digest,complete_turn,episode_id

TERMINAL=legacy.TERMINAL
original_detector=legacy.detect_loop
original_load=native_inference.load_runtime


def extended(tokens,tokenizer,expected_ids=()):
    reason=original_detector(tokens,tokenizer,expected_ids)
    if reason:return reason
    tail=tokens[-32768:]
    for period in range(257,min(2048,len(tail)//12)+1):
        size=max(12,math.ceil(1000/period))*period
        if size<=len(tail) and tail[-size:-period]==tail[-size+period:]:
            return dict(kind='exact_long_token_cycle',period=period,repeats=size//period,evidence_tokens=size,
                        evidence_sha256=hashlib.sha256(json.dumps(tail[-size:]).encode()).hexdigest())


def load(*args,**kwargs):
    model,tok,extra=original_load(*args,**kwargs)
    tok.model_input_names=[k for k in tok.model_input_names if k!='token_type_ids']
    return model,tok,extra


legacy.detect_loop=extended
native_inference.load_runtime=load


def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default


def verify(m):
    for rel,sha in m['source_sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==sha,rel


def completed(parent,m,model,regime):
    replay=m['arms'][model][0]
    expected={episode_id(model,u,b,replay) for u in m['units'] for b in u['branches']}
    return len(expected & {p.stem for p in (parent/regime/'terminal_index'/model).glob('*.json')})


def worker(args):
    parent=Path(args.run);m=read(parent/'manifest.json');verify(m)
    if args.regime=='model_default':
        assert all(completed(parent,m,model,'greedy')==m['main_sequences_per_model_per_regime'] for model in m['models']),'Global greedy barrier not satisfied'
    spec=ModelSpec(**m['models'][args.model]);replay=m['arms'][args.model][0]
    if replay is not None:spec=replace(spec,replay_thinking=True)
    run=parent/args.regime;cls=legacy.RecordedVLLM if args.endpoint else legacy.RecordedNative
    client=cls(spec,args.endpoint,m['context_limits'][spec.id]) if args.endpoint else cls(spec)
    client.progress_path=run/'workers'/(args.worker+'-request.json')
    client.prefix_path=run/'live_prefixes'/(args.worker+'.json')
    query_policy=m['sampling_policies'][spec.id][args.regime]
    client.regime=args.regime
    tasks=[(u,u['branches'][rep]) for rep in range(m['random_replicates']) for u in m['units']]
    processed=0
    for unit,branch in tasks:
        if time.time()>=m['deadline']:break
        eid=episode_id(spec.id,unit,branch,replay)
        checkpoint=run/'checkpoints'/spec.id/(eid+'.json')
        existing=read(checkpoint,{})
        if existing.get('status',{}).get('status') in TERMINAL:
            atomic_json(run/'terminal_index'/spec.id/(eid+'.json'),dict(status=existing['status']['status'],episode_id=eid))
            continue
        lockpath=run/'locks'/spec.id/(eid+'.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
        with lockpath.open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if read(checkpoint,{}).get('status',{}).get('status') in TERMINAL:continue
            init_path=parent/'shared_s0'/spec.id/(unit['id']+'.json')
            init=read(init_path)
            if init is None:
                assert args.regime=='greedy'
                ip=parent/'s0_locks'/spec.id/(unit['id']+'.lock');ip.parent.mkdir(parents=True,exist_ok=True)
                with ip.open('a') as ilock:
                    try:fcntl.flock(ilock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    init=read(init_path)
                    if init is None:
                        client.sampling=m['sampling_policies'][spec.id]['greedy'];client.regime='greedy'
                        try:
                            turn=legacy.request(client,[dict(role='user',content=unit['initial_prompt'])],unit['system'],run,spec.id,unit['id'],'s0_shared')
                            turn.raw_payload.update(v3_shared_s0=True,adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
                            init=dict(status='complete' if complete_turn(turn) else 'output_dead_loop' if turn.raw_payload.get('finish_reason')=='dead_loop' else 'incomplete_generation',turn=asdict(turn))
                        except legacy.ContextOverflow as exc:init=dict(status='context_overflow',error=str(exc))
                        init.update(configuration_sha256=m['configuration_sha256'],unit_id=unit['id'],created_at=time.time(),initialization_regime='greedy')
                        init['s0_sha256']=digest(init.get('turn',{}));atomic_json(init_path,init)
            assert init['configuration_sha256']==m['configuration_sha256'] and init['s0_sha256']==digest(init.get('turn',{}))
            saved=read(checkpoint)
            meta={k:unit[k] for k in ['dimension','n_objects','language','initial_condition','objects','scenario','rep']}
            meta.update(episode_id=eid,model_id=spec.id,provider='local',query_protocol='random_pairwise_v3',branch='pairwise',
                        query_order=branch['name'],query_order_family='random',queries=branch['queries'],
                        randomization_seed=branch['randomization_seed'],raw_C_constant_label_can_pass=branch['raw_C_constant_label_can_pass'],
                        temperature=query_policy['temperature'],sampling_regime=args.regime,sampling_policy=query_policy,
                        replay_thinking=replay,replay_ablation_applicable=spec.supports_text_replay,
                        architecture_group=spec.architecture_group,reasoning_channel=spec.reasoning_channel,
                        model_revision=spec.model_revision,backend=spec.backend,recurrent_steps=spec.recurrent_steps,
                        max_tokens=None,max_tokens_policy=m['budget_policy'],context_length=m['context_limits'][spec.id],
                        reasoning_effort=spec.reasoning_effort,unit_id=unit['id'],s0_sha256=init['s0_sha256'],
                        configuration_sha256=m['configuration_sha256'],generation_batch=m['run_id'],
                        expected_query_turns=len(branch['prompts']),latent_state_replayed=False,seed=spec.seed,
                        shared_s0_across_sampling_regimes=True,initialization_temperature=0,random_replicate=branch['name'])
            turns=[Turn(**t) for t in saved['turns']] if saved else [Turn('user',unit['initial_prompt'])]+([Turn(**init['turn'])] if 'turn' in init else [])
            if saved:assert saved['meta']['s0_sha256']==init['s0_sha256']
            status=dict(status='running',completed_query_turns=max(0,(len(turns)-2)//2))
            def save(final=False):
                record=dict(meta=meta,turns=[asdict(t) for t in turns],status=dict(status,updated_at=time.time()))
                if final:write_episode_record(run/'results',spec.id,eid,meta,record['turns'],record['status'])
                atomic_json(checkpoint,record)
                if final:atomic_json(run/'terminal_index'/spec.id/(eid+'.json'),dict(status=status['status'],episode_id=eid,s0_sha256=init['s0_sha256']))
            atomic_json(run/'workers'/(args.worker+'.json'),dict(phase='branch',model=spec.id,unit=unit['id'],branch=branch['name'],pid=os.getpid(),updated_at=time.time()))
            if init['status']!='complete':
                status.update(status='initialization_failed',s0_failure=init['status'],reason=init.get('error',init['status']));save(True)
            else:
                client.sampling=query_policy;client.regime=args.regime
                assert all(complete_turn(t) for t in turns if t.role=='assistant')
                for i,prompt in enumerate(branch['prompts'][status['completed_query_turns']:],status['completed_query_turns']):
                    if time.time()>=m['deadline']:save();return
                    messages=_build_transcript_for_replay(turns,spec)+[dict(role='user',content=prompt)]
                    try:response=legacy.request(client,messages,unit['system'],run,spec.id,unit['id'],f'{branch["name"]}-{i}')
                    except legacy.ContextOverflow as exc:status.update(status='context_overflow',reason=str(exc));break
                    response.raw_payload.update(v3_shared_s0_sha256=init['s0_sha256'],adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),loop_policy='exact_period_up_to2048_v1')
                    turns.extend([Turn('user',prompt),response]);status['completed_query_turns']=i+1
                    if not complete_turn(response):
                        status.update(status='output_dead_loop' if response.raw_payload.get('finish_reason')=='dead_loop' else 'incomplete_generation',reason='Incomplete response; raw preserved');break
                    save()
                else:status['status']='complete'
                save(True)
            processed+=1
            print(eid,status['status'],flush=True)
            if args.limit_branches and processed>=args.limit_branches:break
    atomic_json(run/'workers'/(args.worker+'.json'),dict(phase='worker_finished',model=spec.id,updated_at=time.time(),pid=os.getpid(),branches=processed))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--model',required=True);p.add_argument('--worker',required=True);p.add_argument('--regime',choices=['greedy','model_default'],required=True);p.add_argument('--endpoint');p.add_argument('--limit-branches',type=int);worker(p.parse_args())
