#!/usr/bin/env python3
"""Frozen 720-sequence protocol, durable shared S0, resumable native workers."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS, ExperimentConfig, ModelSpec
from src.objects import generate_object_codes
from src.queries import generate_directed_pairs, make_query_orders
from src.prompts import initialization_prompt, system_prompt, reveal_prompt, batched_pairwise_prompt
from src.runner import Turn, _build_transcript_for_replay, make_client
from src.trajectory_store import read_episode_record, write_episode_record

ELIGIBLE = ['qwen3.8-27b','ouro-1.4b','ouro-2.6b','ouro-1.4b-thinking',
            'ouro-2.6b-thinking','huginn-3.5b','codi-gpt2','sim-cot-gpt2-codi','sim-cot-gpt2-coconut']
TERMINAL = {'complete','generation_error','incomplete_generation','initialization_failed'}

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def atomic_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));os.replace(tmp,path)

def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default

def prepare(root):
    config=ExperimentConfig()
    rng=random.Random(2026);units=[]
    for dim in config.dimensions:
      for n in config.n_objects:
       for lang in config.languages:
        for condition in config.initial_response_conditions:
         for rep in range(2):
          seed=rng.randint(0,2**32-1);rr=random.Random(seed)
          objects=generate_object_codes(n,rr)
          orders=make_query_orders(generate_directed_pairs(objects),rr)
          unit={'index':len(units),'id':f'{dim}d_n{n}_{lang}_{condition}_r{rep}',
                'dimension':dim,'n_objects':n,'language':lang,'initial_condition':condition,
                'rep':rep,'objects':objects,'scenario':'abstract','object_seed':seed,
                'system':system_prompt(lang),'initial_prompt':initialization_prompt(objects,dim,condition,lang),
                'branches':[{'name':'reveal','branch':'reveal','query_order':None,'queries':[],
                             'prompts':[reveal_prompt(dim,lang)]}]}
          for name in config.query_orders:
           pairs=orders[name];bs=math.ceil(len(pairs)/4)
           queries=[{'query_id':f'q{i:03d}','object_a':a,'object_b':b} for i,(a,b) in enumerate(pairs)]
           prompts=[batched_pairwise_prompt([(q['query_id'],q['object_a'],q['object_b']) for q in queries[i:i+bs]],dim,lang)
                    for i in range(0,len(queries),bs)]
           unit['branches'].append({'name':name,'branch':'pairwise','query_order':name,'queries':queries,'prompts':prompts})
          units.append(unit)
    specs={}
    for model in MODELS:
      if model.id in ELIGIBLE:
        specs[model.id]=asdict(replace(model,backend='native',device='cuda',seed=2026))
    data={'schema_version':1,'created_at':time.time(),'master_seed':2026,'sequences_per_arm':720,
          'units':units,'models':specs,'protocol':'abstract, 1D/2D, N=2,3,4,5,6,7,8,10,12, en/zh, two conditions, two repetitions, one reveal + four pairwise orders, at most four query turns',
          'total_sequences':sum(1440 if ModelSpec(**s).supports_text_replay else 720 for s in specs.values()),
          'excluded_models':{'codi-llama3.2-1b-instruct':'missing base config/tokenizer','sim-cot-llama3-codi-1b':'missing base config/tokenizer'},
          'generation_policy':'greedy, seed 2026 per call, bfloat16, fresh latent/cache state each call; full transcripts retained; truncated responses are terminal failures, not replayed',
          'grid_sha256':digest(units)}
    data['configuration_sha256']=digest({'units':units,'models':specs})
    code_root=Path(__file__).resolve().parents[1]
    data['source_sha256']={str(p.relative_to(code_root)):hashlib.sha256(p.read_bytes()).hexdigest()
       for p in [*sorted((code_root/'src').glob('*.py')),Path(__file__).resolve()]}
    assert len(units)==144 and sum(len(u['branches']) for u in units)==720
    assert data['total_sequences']==8640
    path=root/'manifest.json'
    if path.exists():
      assert read_json(path)['configuration_sha256']==data['configuration_sha256'],'Refusing to replace a different experiment manifest'
      return
    atomic_json(path,data)
    print(f'Prepared {len(units)} shared initializations per model; {data["total_sequences"]} sequences.',flush=True)

def arms(spec):
    return [True,False] if spec.supports_text_replay else [None]

def episode_id(model,unit,branch,replay):
    arm='na' if replay is None else str(int(replay))
    return f'{model}_{unit["id"]}_{branch["name"]}_replay{arm}'

def complete_turn(turn):
    raw=turn.raw_payload or {}
    finish = raw.get('finish_reason')
    if raw.get('choices'):
        finish = raw['choices'][0].get('finish_reason')
    return finish=='stop' and raw.get('reasoning_complete',True) and bool(turn.content.strip())

def unit_done(root,spec,unit):
    results=root/'results'
    for replay in arms(spec):
      for branch in unit['branches']:
        eid=episode_id(spec.id,unit,branch,replay)
        record=read_episode_record(results,spec.id,eid)
        if (record or {}).get('status',{}).get('status') not in TERMINAL:return False
    return True

def run_unit(root,manifest,spec,unit,worker,client_factory=make_client):
    progress_path=root/'workers'/f'{worker}.json'
    def progress(**kw):
      atomic_json(progress_path,{'worker':worker,'pid':os.getpid(),'model':spec.id,'unit':unit['id'],
                  'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'updated_at':time.time(),**kw})
    init_path=root/'initializations'/spec.id/(unit['id']+'.json')
    init=read_json(init_path)
    if init is None:
      progress(phase='initialization')
      start=time.time()
      try:
        turn=client_factory(spec).call([{'role':'user','content':unit['initial_prompt']}],unit['system'])
        init={'status':'complete' if complete_turn(turn) else 'incomplete_generation','turn':asdict(turn)}
      except Exception as exc:
        init={'status':'generation_error','error':str(exc),'traceback':traceback.format_exc()}
      init.update(configuration_sha256=manifest['configuration_sha256'],unit_id=unit['id'],started_at=start,finished_at=time.time())
      init['s0_sha256']=digest(init.get('turn',{}))
      atomic_json(init_path,init)
      print(f'{spec.id} {unit["id"]} S0 {init["status"]}',flush=True)
    assert init['configuration_sha256']==manifest['configuration_sha256']
    for replay in arms(spec):
      branch_spec=replace(spec,replay_thinking=replay) if replay is not None else spec
      for branch in unit['branches']:
        eid=episode_id(spec.id,unit,branch,replay);results=root/'results'
        record=read_episode_record(results,spec.id,eid)
        state=(record or {}).get('status',{})
        if state.get('status') in TERMINAL:continue
        meta={k:unit[k] for k in ['dimension','n_objects','language','initial_condition','objects','scenario','rep']}
        meta.update(episode_id=eid,model_id=spec.id,provider=spec.provider,temperature=spec.temperature,seed=spec.seed,
                    branch=branch['branch'],query_order=branch['query_order'],queries=branch['queries'],
                    replay_thinking=replay,replay_ablation_applicable=spec.supports_text_replay,
                    architecture_group=spec.architecture_group,reasoning_channel=spec.reasoning_channel,
                    model_revision=spec.model_revision,backend=spec.backend if spec.provider=='local' else spec.provider,recurrent_steps=spec.recurrent_steps,
                    max_tokens=spec.max_tokens,reasoning_effort=spec.reasoning_effort,unit_id=unit['id'],
                    s0_sha256=init['s0_sha256'],configuration_sha256=manifest['configuration_sha256'],
                    expected_query_turns=len(branch['prompts']),latent_state_replayed=False)
        saved=(record or {}).get('turns')
        turns=[Turn(**t) for t in saved] if saved is not None else [Turn('user',unit['initial_prompt'])]
        if saved is None and init.get('turn'):turns.append(Turn(**init['turn']))
        if init['status']!='complete':
          status={'status':'initialization_failed','reason':init.get('error',init['status']),
                       'finished_at':time.time(),'completed_query_turns':0}
          write_episode_record(results,spec.id,eid,meta,[asdict(t) for t in turns],status)
          continue
        # A crash after a response checkpoint must not replay a truncated turn.
        done=max(0,(len(turns)-2)//2)
        status={'status':'running','started_at':state.get('started_at',time.time()),'completed_query_turns':done}
        write_episode_record(results,spec.id,eid,meta,[asdict(t) for t in turns],status)
        try:
          for t in turns[1::2]:
            if not complete_turn(t):raise ValueError('Saved response is incomplete; refusing to continue it')
          client=client_factory(branch_spec)
          for i,prompt in enumerate(branch['prompts'][done:],start=done):
            progress(phase='generation',episode=eid,query_turn=i+1,total_query_turns=len(branch['prompts']))
            messages=_build_transcript_for_replay(turns,branch_spec)
            messages.append({'role':'user','content':prompt})
            response=client.call(messages,unit['system'])
            turns.extend([Turn('user',prompt),response])
            status['completed_query_turns']=i+1
            if not complete_turn(response):
              status.update(status='incomplete_generation',reason='Response truncated, unclosed reasoning, or empty final answer')
              write_episode_record(results,spec.id,eid,meta,[asdict(t) for t in turns],status)
              break
            write_episode_record(results,spec.id,eid,meta,[asdict(t) for t in turns],status)
          else:status['status']='complete'
        except Exception as exc:
          status.update(status='generation_error',reason=str(exc),traceback=traceback.format_exc())
        status['finished_at']=time.time()
        write_episode_record(results,spec.id,eid,meta,[asdict(t) for t in turns],status)
        print(f'{eid} {status["status"]} {status["completed_query_turns"]}/{len(branch["prompts"])}',flush=True)
    progress(phase='unit_finished')

def worker_main(args):
    root=Path(args.run).resolve();manifest=read_json(root/'manifest.json')
    code_root=Path(__file__).resolve().parents[1]
    for name,expected in manifest['source_sha256'].items():
      assert hashlib.sha256((code_root/name).read_bytes()).hexdigest()==expected,f'Generation source changed: {name}'
    spec=ModelSpec(**manifest['models'][args.model])
    worker=args.worker or f'{args.model}-{os.getpid()}'
    processed=0
    for unit in manifest['units']:
      if args.unit is not None and unit['index']!=args.unit:continue
      if unit_done(root,spec,unit):continue
      lock=root/'locks'/spec.id/(unit['id']+'.lock');lock.parent.mkdir(parents=True,exist_ok=True)
      with lock.open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:continue
        if unit_done(root,spec,unit):continue
        run_unit(root,manifest,spec,unit,worker);processed+=1
      if args.limit_units and processed>=args.limit_units:break
    atomic_json(root/'workers'/f'{worker}.json',{'worker':worker,'model':spec.id,'pid':os.getpid(),
                'phase':'worker_finished','units_processed':processed,'updated_at':time.time()})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--prepare',action='store_true')
    p.add_argument('--model',choices=ELIGIBLE);p.add_argument('--worker');p.add_argument('--unit',type=int)
    p.add_argument('--limit-units',type=int)
    args=p.parse_args()
    if args.prepare:prepare(Path(args.run))
    else:
      if not args.model:p.error('--model is required for a worker')
      worker_main(args)
if __name__=='__main__':main()
