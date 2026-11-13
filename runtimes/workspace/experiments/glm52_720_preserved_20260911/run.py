#!/usr/bin/env python3
"""Complete a fixed 720-slot GLM design without mixing independent S0 states."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tarfile
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import run_experiment as experiment  # Loads the existing local API configuration.
from src.config import ExperimentConfig, MODELS
from src.objects import generate_object_codes
from src.queries import generate_directed_pairs, make_query_orders
from src.prompts import initialization_prompt, batched_pairwise_prompt, reveal_prompt, system_prompt
from src.runner import make_client, Turn, _build_transcript_for_replay
from experiments.recurrent720_20260908.api_reference_20260911.build_reference import infer_status, s0_identity

SNAPSHOT = ROOT/'experiments/recurrent720_20260908/snapshots/completed_20260911'
SPEC = next(m for m in MODELS if m.id == 'glm-5.2')
assert SPEC.temperature == 0 and SPEC.max_tokens == 8192 and SPEC.thinking_budget == 8192 and SPEC.seed is None
LOCK = threading.Lock()

def read(p): return json.loads(p.read_text())
def dump(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(a, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(p)
def sha(data): return hashlib.sha256(data).hexdigest()
def uid(dim,n,lang,condition,rep): return f'{dim}d_n{n}_{lang}_{condition}_r{rep}'
def old_prompt(objects,dim,condition,lang):
    return initialization_prompt(objects,dim,condition,lang).replace('仅回复：','仅回复三个字：').replace('“准备好了”结尾','“准备好了”三个字结尾')
def make_grid(repetitions):
    rng=random.Random(2026);cfg=ExperimentConfig();units={}
    for dim in cfg.dimensions:
        for n in cfg.n_objects:
            for lang in cfg.languages:
                for condition in cfg.initial_response_conditions:
                    for rep in range(repetitions):
                        seed=rng.randint(0,2**32-1);rr=random.Random(seed)
                        objects=generate_object_codes(n,rr)
                        orders=make_query_orders(generate_directed_pairs(objects),rr)
                        key=uid(dim,n,lang,condition,rep)
                        units[key]=dict(id=key,dimension=dim,n_objects=n,language=lang,initial_condition=condition,rep=rep,
                            objects=objects,orders=orders,task_seed=seed,initial_prompt=old_prompt(objects,dim,condition,lang))
    return units

def query_map(unit,branch):
    return [] if branch=='reveal' else [dict(query_id=f'q{i:03d}',object_a=a,object_b=b) for i,(a,b) in enumerate(unit['orders'][branch])]
def user_prompts(unit,branch):
    if branch=='reveal':return [reveal_prompt(unit['dimension'],unit['language'])]
    queries=query_map(unit,branch);size=max(1,math.ceil(len(queries)/4))
    return [batched_pairwise_prompt([(q['query_id'],q['object_a'],q['object_b']) for q in queries[i:i+size]],unit['dimension'],unit['language']) for i in range(0,len(queries),size)]

def restore_imports(manifest):
    """Rehydrate ignored imported artifacts from the existing sealed source."""
    needed={s['source_path']:s for s in manifest['slots'] if s['origin']!='completion_20260911' and any(
        not (ROOT/s['path']/name).exists() for name in ('meta.json','turns.json','status.json'))}
    if not needed:
        return
    payloads={}
    with tarfile.open(SNAPSHOT/'api_reference_raw.tar.gz','r|gz') as archive:
        for member in archive:
            parent,_,name=member.name.rpartition('/')
            if parent in needed and name in ('meta.json','turns.json'):
                data=archive.extractfile(member).read()
                assert sha(data)==needed[parent]['source_sha256'][name]
                payloads.setdefault(parent,{})[name]=data
    assert len(payloads)==len(needed) and all(len(v)==2 for v in payloads.values())
    for source,slot in needed.items():
        target=ROOT/slot['path'];target.mkdir(parents=True,exist_ok=True)
        for name,data in payloads[source].items():
            if (target/name).exists():assert (target/name).read_bytes()==data
            else:(target/name).write_bytes(data)
        turns=read(target/'turns.json');status,_=infer_status(read(target/'meta.json'),turns)
        if not (target/'status.json').exists():dump(target/'status.json',dict(status=status,imported=True))
        initfile=HERE/'initializations'/f"{slot['unit']}.json"
        if not initfile.exists():dump(initfile,dict(turns=turns[:2],s0_hash=s0_identity(turns),origin=slot['origin']))

def prepare():
    if (HERE/'manifest.json').exists():
        manifest=read(HERE/'manifest.json')
        restore_imports(manifest)
        return manifest
    # Selection depends only on launch and repetition, never observed scores.
    units=make_grid(1)
    units.update({k:v for k,v in make_grid(2).items() if v['rep']==1})
    records=read(SNAPSHOT/'api_reference_20260911/data.json')['records']
    selected=[r for r in records if r['status']!='not_collected' and
        (r['source_batch']=='glm52_current_1rep' or r['source_batch']=='glm52_current_2rep' and r['rep']==1)]
    assert len(selected)==487
    wanted={r['source_path']:r for r in selected};raw={}
    with tarfile.open(SNAPSHOT/'api_reference_raw.tar.gz','r|gz') as t:
        for member in t:
            parent,_,name=member.name.rpartition('/')
            if parent in wanted and name in ('meta.json','turns.json'):
                raw.setdefault(parent,{})[name]=t.extractfile(member).read()
    assert len(raw)==487 and all(len(v)==2 for v in raw.values())
    slots=[];observed={};initializations={}
    for path,r in wanted.items():
        content=raw[path];meta=json.loads(content['meta.json']);turns=json.loads(content['turns.json'])
        key=uid(r['dim'],r['n'],r['lang'],r['condition'],r['rep']);u=units[key]
        branch=r['order'] if r['branch']=='pairwise' else 'reveal'
        assert meta['objects']==u['objects'],(key,'objects')
        assert meta['queries']==query_map(u,branch),(key,branch,'queries')
        assert turns[0]['content']==u['initial_prompt'],(key,'initial prompt')
        users=[t['content'] for t in turns[2:] if t['role']=='user']
        expected_users=['[REVEAL_WORLD request]'] if branch=='reveal' else user_prompts(u,branch)
        assert users==expected_users[:len(users)],(key,branch,'query prompts')
        assert meta['temperature']==0 and meta['seed'] is None and meta['thinking_budget']==8192
        identity=s0_identity(turns)
        assert initializations.setdefault(key,identity)==identity,(key,'mixed S0')
        observed[key,branch]=(r,meta,turns)
    # Validate the entire import before writing any selected trajectory.
    for u in units.values():
        for branch in ['reveal',*u['orders']]:
            existing=observed.get((u['id'],branch));episode=existing[0]['episode_id'] if existing else 'glm-5.2_'+u['id']+'_'+branch+'_completion'
            target=HERE/'results/glm-5.2'/episode
            item=dict(unit=u['id'],branch=branch,episode_id=episode,path=str(target.relative_to(ROOT)),origin='completion_20260911')
            if existing:
                r,meta,turns=existing;item.update(origin=r['source_batch'],source_path=r['source_path'],source_sha256={k:sha(v) for k,v in raw[r['source_path']].items()})
                target.mkdir(parents=True,exist_ok=True)
                for name,payload in raw[r['source_path']].items():(target/name).write_bytes(payload)
                dump(target/'status.json',dict(status=r['status'],imported=True))
                if not (HERE/'initializations'/f'{u["id"]}.json').exists():
                    dump(HERE/'initializations'/f'{u["id"]}.json',dict(turns=turns[:2],s0_hash=s0_identity(turns),origin=r['source_batch']))
            slots.append(item)
    manifest=dict(series='glm52_preserved_720',created_at=time.time(),planned=720,imported=487,missing=233,
        policy='Keep later-launch r0 and early-launch r1 wholesale; exclude early r0. Preserve each S0 and all observed failures. Resume missing branches only.',
        settings=dict(model='glm-5.2',temperature=0,do_sample=False,thinking={'type':'enabled','clear_thinking':False},reasoning_effort='max',max_tokens=8192,model_seed=None,task_master_seed=2026,repetitions=2,concurrency=4,
            thinking_budget_note='8192 is the historical metadata value; the HTTP request uses max_tokens=8192 for total completion, not a separate thinking-budget parameter.'),
        protocol_note='r0 uses the original one-repetition task RNG stream; r1 uses the original two-repetition stream. Each is sampled by the same task generator. Source dates and S0 are retained; new API calls cannot pin historical server weights.',
        validation=dict(imported_objects_queries_initial_prompts_exact=487, historical_reveal_user_is_placeholder=True,shared_s0_groups_verified=len(initializations),excluded_early_r0=141),
        units=list(units.values()),slots=slots,source_sha256={p:sha((ROOT/p).read_bytes()) for p in ['src/runner.py','src/prompts.py','src/config.py','src/queries.py']})
    assert len(slots)==720 and len(units)==144
    dump(HERE/'manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k in ['planned','imported','missing','validation','settings']},ensure_ascii=False),flush=True)
    return manifest

def status_counts(manifest):
    return Counter(read(ROOT/s['path']/'status.json')['status'] if (ROOT/s['path']/'status.json').exists() else 'not_collected' for s in manifest['slots'])
def turndict(turn):return asdict(turn)
def turnobj(t):return Turn(**{k:v for k,v in t.items() if k in Turn.__dataclass_fields__})
def finish_ok(t):
    raw=t.get('raw_payload') or {};choices=raw.get('choices') or [{}]
    return choices[0].get('finish_reason') not in ('length','max_tokens') and bool((t.get('content') or '').strip())

def run_unit(unit,slots,stop):
    remaining=[s for s in slots if not (ROOT/s['path']/'status.json').exists() or read(ROOT/s['path']/'status.json')['status']=='running']
    if not remaining or stop.is_set():return
    client=make_client(SPEC);initfile=HERE/'initializations'/f'{unit["id"]}.json'
    try:
        if initfile.exists():initial=read(initfile)['turns']
        else:
            first=client.call([dict(role='user',content=unit['initial_prompt'])],system_prompt(unit['language']))
            initial=[dict(role='user',content=unit['initial_prompt']),turndict(first)]
            dump(initfile,dict(turns=initial,s0_hash=s0_identity(initial),origin='completion_20260911'))
        for slot in remaining:
            if stop.is_set():return
            path=ROOT/slot['path'];path.mkdir(parents=True,exist_ok=True)
            meta=dict(episode_id=slot['episode_id'],model_id=SPEC.id,provider=SPEC.provider,temperature=0,thinking_budget=8192,seed=None,
                scenario='abstract',dimension=unit['dimension'],n_objects=unit['n_objects'],objects=unit['objects'],language=unit['language'],initial_condition=unit['initial_condition'],
                rep=unit['rep'],branch='reveal' if slot['branch']=='reveal' else 'pairwise',query_order=None if slot['branch']=='reveal' else slot['branch'],queries=query_map(unit,slot['branch']),
                max_tokens=8192,reasoning_effort='max',thinking_clear_setting=False,replay_thinking=None,source_batch='completion_20260911',s0_sha256=s0_identity(initial))
            dump(path/'meta.json',meta)
            turns=read(path/'turns.json') if (path/'turns.json').exists() else initial.copy()
            assert turns[:2]==initial
            dump(path/'turns.json',turns);dump(path/'status.json',dict(status='running',started_at=time.time()))
            if not finish_ok(initial[1]):
                dump(path/'status.json',dict(status='incomplete_generation',reason='Initial response empty or length limited'));continue
            if len(turns)>2 and not finish_ok(turns[-1]):
                status,tags=infer_status(meta,turns)
                dump(path/'status.json',dict(status=status,generation_tags=tags,finished_at=time.time()))
                continue
            prompts=user_prompts(unit,slot['branch']);done=(len(turns)-2)//2
            for user in prompts[done:]:
                msgs=_build_transcript_for_replay([turnobj(t) for t in turns],SPEC)
                response=client.call(msgs+[dict(role='user',content=user)],system_prompt(unit['language']))
                turns.extend([dict(role='user',content=user),turndict(response)])
                dump(path/'turns.json',turns)
                if not finish_ok(turns[-1]):break
            status,tags=infer_status(meta,turns)
            dump(path/'status.json',dict(status=status,generation_tags=tags,finished_at=time.time()))
            print(json.dumps(dict(episode=slot['episode_id'],status=status),ensure_ascii=False),flush=True)
    except Exception as e:
        # Authentication/quota/model-availability errors must stop the batch,
        # not manufacture hundreds of failed model trajectories.
        stop.set()
        code=getattr(getattr(e,'response',None),'status_code',None)
        detail=getattr(e,'response',None)
        message=(detail.text[:1200] if detail is not None else str(e))
        dump(HERE/'blocked.json',dict(unit=unit['id'],at=time.time(),error=type(e).__name__,http_status=code,message=message))
        print(json.dumps(dict(blocked=True,unit=unit['id'],http_status=code,error=type(e).__name__,message=message),ensure_ascii=False),flush=True)
    finally:
        if hasattr(client,'http'):client.http.close()

def execute(manifest,concurrency):
    stop=threading.Event();byunit={u['id']:[] for u in manifest['units']}
    for s in manifest['slots']:byunit[s['unit']].append(s)
    dump(HERE/'progress.json',dict(status='running',started_at=time.time(),counts=status_counts(manifest),concurrency=concurrency))
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures=[pool.submit(run_unit,u,byunit[u['id']],stop) for u in manifest['units']]
        for f in as_completed(futures):
            f.result();counts=status_counts(manifest)
            dump(HERE/'progress.json',dict(status='blocked' if stop.is_set() else 'running',updated_at=time.time(),counts=counts,concurrency=concurrency))
    counts=status_counts(manifest)
    dump(HERE/'progress.json',dict(status='blocked' if stop.is_set() else 'finished',updated_at=time.time(),counts=counts,concurrency=concurrency))
    print(json.dumps(dict(status='blocked' if stop.is_set() else 'finished',counts=counts)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');parser.add_argument('--concurrency',type=int,default=4);args=parser.parse_args()
    manifest=prepare()
    print(json.dumps(dict(counts=status_counts(manifest),credentials_configured=bool(os.environ.get('ZHIPU_OFFICIAL_KEY')))),flush=True)
    if args.execute:execute(manifest,args.concurrency)
