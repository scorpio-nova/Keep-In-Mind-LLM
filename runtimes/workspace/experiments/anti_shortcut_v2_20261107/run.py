#!/usr/bin/env python3
"""Anti-shortcut rerun with full model context budgets; derived from local_alignment_20260926/run.py."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.config import ModelSpec, MODELS
from src.runner import Turn, _build_transcript_for_replay
from src.trajectory_store import write_episode_record
from scripts.run_inventory_grid import atomic_json, digest, complete_turn, episode_id
from experiments.recurrent720_20260908.operations.topup_20260911.topup_runner import DynamicVLLMClient, DynamicNativeClient
from experiments.anti_shortcut_v2_20261107.policies import detect_loop, vllm_sampling, VERSION

TERMINAL={'complete','incomplete_generation','initialization_failed','output_dead_loop','context_overflow'}


def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default


class RecordedVLLM(DynamicVLLMClient):
    def call(self,messages,system):
        import httpx
        prompt=self.render_prompt(messages,system)
        ids=self.tokenizer.encode(prompt,add_special_tokens=False)
        budget=self.server_max_model_len-len(ids)
        if budget<=0:raise ContextOverflow(f'Input {len(ids)} >= context {self.server_max_model_len}; no input truncation')
        body=dict(model=self.model.served_name or self.model.id,prompt=ids,max_tokens=budget,
                  seed=self.request_seed,skip_special_tokens=False,
                  add_special_tokens=False,stream=True,stream_options={'include_usage':True},return_token_ids=True)
        body.update(vllm_sampling(self.sampling));body.update(self.stop_payload())
        pieces=[];token_ids=[];finish=None;loop=None;usage={};checked=0;last=time.monotonic();start=time.monotonic()
        with httpx.Client(trust_env=False,timeout=httpx.Timeout(1800,connect=30)) as http:
            with http.stream('POST',self.endpoint+'/v1/completions',json=body) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith('data: '):continue
                    data=line[6:]
                    if data=='[DONE]':break
                    chunk=json.loads(data)
                    if chunk.get('error'):raise RuntimeError(str(chunk['error']))
                    if chunk.get('usage'):usage=chunk['usage']
                    for choice in chunk.get('choices',[]):
                        pieces.append(choice.get('text') or '')
                        token_ids.extend(choice.get('token_ids') or [])
                        if choice.get('finish_reason'):finish=choice['finish_reason']
                    text=''.join(pieces)
                    if len(token_ids)-checked>=64 or time.monotonic()-last>=10 or finish:
                        generated=token_ids if token_ids else self.tokenizer.encode(text,add_special_tokens=False)
                        loop=detect_loop(generated,self.tokenizer,self.expected_ids) if not finish else None
                        checked=len(token_ids);last=time.monotonic()
                        atomic_json(self.progress_path,dict(model=self.model.id,regime=self.regime,phase='generating',updated_at=time.time(),input_tokens=len(ids),budget=budget,output_tokens=len(generated),tail=text[-1200:],loop_evidence=loop))
                        # Persist complete prefix independently of terminal results.
                        atomic_json(self.prefix_path,dict(model=self.model.id,regime=self.regime,unit=self.unit_id,stage=self.stage,request_id=self.request_id,updated_at=time.time(),raw_text=text,generated_token_ids=generated,input_tokens=len(ids),max_new_tokens=budget,request_parameters={k:v for k,v in body.items() if k!='prompt'}))
                        if loop:finish='dead_loop';response.close();break
        raw=''.join(pieces);thinking,content=self.parse(raw,prompt)
        if finish is None:raise RuntimeError('Stream ended without a finish reason')
        # In dead-loop cancellation no final usage frame may arrive.
        count=usage.get('completion_tokens') or len(token_ids) or len(self.tokenizer.encode(raw,add_special_tokens=False))
        params={k:v for k,v in body.items() if k!='prompt'}
        return Turn('assistant',content,thinking,timestamp=time.time(),token_usage=dict(input_tokens=usage.get('prompt_tokens',len(ids)),output_tokens=count),raw_payload=dict(
            finish_reason=finish,dead_loop_reason=loop,reasoning_complete=not self.model.is_thinking or '</think>' in raw,
            raw_text=raw,prompt=prompt,prompt_token_ids=ids,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            generated_token_ids=token_ids,token_count_source='server_usage' if usage.get('completion_tokens') else 'stream_token_ids' if token_ids else 'retokenized_text',
            request_parameters=params,backend='vllm',server=self.endpoint,context_limit=self.server_max_model_len,
            max_new_tokens=budget,max_new_tokens_policy='context_limit_minus_prompt_tokens',effective_seed=self.request_seed,sampling_regime=self.regime,sampling_policy=self.sampling,loop_policy=VERSION,
            model_revision=self.model.model_revision,replay_thinking=self.model.replay_thinking if self.model.supports_text_replay else None,
            recurrent_steps=self.model.recurrent_steps,elapsed_seconds=time.monotonic()-start))


class ContextOverflow(ValueError):pass


class RecordedNative(DynamicNativeClient):
    def call(self,messages,system):
        import torch
        from transformers import StoppingCriteria,StoppingCriteriaList
        from src.native_inference import load_runtime,_device
        from src.native_prompts import render_prompt,parse_output
        spec=self.model
        model,tok,extra=load_runtime(spec.model_path,spec.prompt_format,_device(spec),spec.recurrent_steps,spec.base_model_path,spec.id)
        cfg=getattr(model.config,'text_config',model.config)
        context=int(getattr(cfg,'max_position_embeddings',getattr(cfg,'block_size',4096)))
        prompt=render_prompt(spec,messages,system,tok);ids=tok.encode(prompt,add_special_tokens=False)
        if len(ids)>=context:raise ContextOverflow(f'Input {len(ids)} >= context {context}; no input truncation')
        budget=context-len(ids);client=self
        eos=model.generation_config.eos_token_id or tok.eos_token_id
        eos=list(eos) if isinstance(eos,(tuple,list)) else [eos]
        extra_eos={'huginn':'<|end_turn|>','qwen38':'<|im_end|>'}.get(spec.prompt_format)
        if extra_eos:
            value=tok.convert_tokens_to_ids(extra_eos)
            if value is not None and value not in eos:eos.append(value)
        class Stopper(StoppingCriteria):
            evidence=None
            def __call__(self,input_ids,scores,**kwargs):
                tokens=input_ids[0,len(ids):].tolist()
                if len(tokens)%64:return False
                self.evidence=detect_loop(tokens,tok,client.expected_ids)
                raw=tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                atomic_json(client.progress_path,dict(model=spec.id,regime=client.regime,updated_at=time.time(),phase='generating',output_tokens=len(tokens),input_tokens=len(ids),budget=budget,tail=raw[-1200:],loop_evidence=self.evidence))
                atomic_json(client.prefix_path,dict(model=spec.id,regime=client.regime,unit=client.unit_id,stage=client.stage,request_id=client.request_id,updated_at=time.time(),raw_text=raw,generated_token_ids=tokens,input_tokens=len(ids),max_new_tokens=budget))
                return self.evidence is not None
        stopper=Stopper();policy=self.sampling
        kw=dict(max_new_tokens=budget,do_sample=policy['do_sample'],use_cache=True,eos_token_id=eos,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else eos[0],stopping_criteria=StoppingCriteriaList([stopper]),repetition_penalty=policy['repetition_penalty'])
        if policy['do_sample']:kw.update(temperature=policy['temperature'],top_p=policy['top_p'],top_k=max(0,policy['top_k']))
        if spec.prompt_format=='huginn':kw['num_steps']=spec.recurrent_steps
        start=time.monotonic();torch.manual_seed(self.request_seed)
        inputs=tok(prompt,add_special_tokens=False,return_tensors='pt').to(_device(spec))
        with torch.inference_mode():generated=model.generate(**inputs,**kw)
        if hasattr(generated,'sequences'):generated=generated.sequences
        tokens=generated[0,len(ids):].tolist()
        finish='dead_loop' if stopper.evidence else 'stop' if tokens and tokens[-1] in eos else 'length'
        raw=tok.decode(tokens[:-1] if finish=='stop' else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        thinking,content=parse_output(raw,thinking=spec.is_thinking,prefilled=prompt.endswith('<think>\n'))
        params={k:v for k,v in kw.items() if k!='stopping_criteria'}
        return Turn('assistant',content,thinking,timestamp=time.time(),token_usage=dict(input_tokens=len(ids),output_tokens=len(tokens)),raw_payload=dict(finish_reason=finish,dead_loop_reason=stopper.evidence,raw_text=raw,generated_token_ids=tokens,prompt=prompt,prompt_token_ids=ids,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),backend='native',model_revision=spec.model_revision,recurrent_steps=spec.recurrent_steps,reasoning_complete=not spec.is_thinking or '</think>' in raw,replay_thinking=spec.replay_thinking if spec.supports_text_replay else None,context_limit=context,max_new_tokens=budget,max_new_tokens_policy='context_limit_minus_prompt_tokens',request_parameters=params,effective_seed=self.request_seed,sampling_regime=self.regime,sampling_policy=policy,loop_policy=VERSION,elapsed_seconds=time.monotonic()-start))


def request(client,messages,system,run,model,unit,stage):
    for attempt in range(1,5):
        ident=uuid.uuid4().hex
        path=run/'attempts'/model/unit/(stage+'-'+ident+'.json')
        try:
            client.request_id=ident;client.unit_id=unit;client.stage=stage
            client.expected_ids=tuple(__import__('re').findall(r'^\s*(q\d+):',messages[-1]['content'],__import__('re').M))
            client.request_seed=int(hashlib.sha256(f'{client.model.seed}:{model}:{unit}:{stage}'.encode()).hexdigest()[:8],16)
            turn=client.call(messages,system)
            turn.raw_payload.update(attempt_id=ident,attempt_number=attempt)
            atomic_json(path,dict(status='returned',timestamp=time.time(),finish_reason=turn.raw_payload.get('finish_reason'),attempt=attempt))
            return turn
        except ContextOverflow:raise
        except Exception as exc:
            atomic_json(path,dict(status='infrastructure_error',timestamp=time.time(),attempt=attempt,error=str(exc),traceback=traceback.format_exc()))
            if attempt==4:raise
            time.sleep(min(60,5*2**attempt))


def worker(args):
    parent=Path(args.run);m=read(parent/'manifest.json');run=parent/args.regime;spec=ModelSpec(**m['models'][args.model])
    policy=m['sampling_policies'][args.model][args.regime]
    for name,h in m['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Frozen source changed: '+name)
    client_cache={}
    def client(s):
        key=s.replay_thinking
        if key not in client_cache:
            c=RecordedVLLM(s,args.endpoint,m['context_limits'][s.id]) if s.backend=='vllm' else RecordedNative(s)
            c.progress_path=run/'workers'/(args.worker+'-request.json');c.prefix_path=run/'live_prefixes'/(args.worker+'.json')
            c.sampling=policy;c.regime=args.regime;client_cache[key]=c
        return client_cache[key]
    processed=0
    for unit in m['units']:
        if args.pilot_only and unit['n_objects'] not in (4,8):continue
        done=run/'units'/spec.id/(unit['id']+'.json')
        if done.exists():continue
        lock=run/'locks'/spec.id/(unit['id']+'.lock');lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if done.exists():continue
            atomic_json(run/'workers'/(args.worker+'.json'),dict(model=spec.id,phase='unit',unit=unit['id'],updated_at=time.time(),pid=os.getpid()))
            init_path=run/'initializations'/spec.id/(unit['id']+'.json');init=read(init_path)
            if init is None:
                try:
                    turn=request(client(spec),[dict(role='user',content=unit['initial_prompt'])],unit['system'],run,spec.id,unit['id'],'s0')
                    init=dict(status='complete' if complete_turn(turn) else 'output_dead_loop' if turn.raw_payload.get('finish_reason')=='dead_loop' else 'incomplete_generation',turn=asdict(turn))
                except ContextOverflow as exc:init=dict(status='context_overflow',error=str(exc))
                # Other exceptions stop this worker; they are not saved as model failures.
                init.update(configuration_sha256=m['configuration_sha256'],unit_id=unit['id'],created_at=time.time())
                init['s0_sha256']=digest(init.get('turn',{}));atomic_json(init_path,init)
            assert init['configuration_sha256']==m['configuration_sha256']
            statuses=Counter()
            for replay in m['arms'][spec.id]:
                branch_spec=replace(spec,replay_thinking=replay) if replay is not None else spec
                for branch in unit['branches']:
                    if branch.get('protocol')=='lex_control' and spec.id not in m['pilot_models']:continue
                    eid=episode_id(spec.id,unit,branch,replay);checkpoint=run/'checkpoints'/spec.id/(eid+'.json');saved=read(checkpoint)
                    if saved and saved['status']['status'] in TERMINAL:
                        statuses[saved['status']['status']]+=1;continue
                    meta={k:unit[k] for k in ['dimension','n_objects','language','initial_condition','objects','scenario','rep']}
                    meta.update(query_protocol=branch.get('protocol','anti_shortcut_v1'),orientation_seed=unit.get('orientation_seed'),episode_id=eid,model_id=spec.id,provider='local',temperature=policy['temperature'],sampling_regime=args.regime,sampling_policy=policy,loop_policy=VERSION,seed=spec.seed,branch=branch['branch'],query_order=branch['query_order'],queries=branch['queries'],replay_thinking=replay,replay_ablation_applicable=spec.supports_text_replay,architecture_group=spec.architecture_group,reasoning_channel=spec.reasoning_channel,model_revision=spec.model_revision,backend=spec.backend,recurrent_steps=spec.recurrent_steps,max_tokens=None,max_tokens_policy=m['budget_policies'][spec.id],context_length=m['context_limits'][spec.id],reasoning_effort=spec.reasoning_effort,unit_id=unit['id'],s0_sha256=init['s0_sha256'],configuration_sha256=m['configuration_sha256'],generation_batch=m['run_id'],expected_query_turns=len(branch['prompts']),latent_state_replayed=False)
                    turns=[Turn(**t) for t in saved['turns']] if saved else [Turn('user',unit['initial_prompt'])]+([Turn(**init['turn'])] if 'turn' in init else [])
                    status=dict(status='running',completed_query_turns=max(0,(len(turns)-2)//2))
                    def save(final=False):
                        record=dict(meta=meta,turns=[asdict(t) for t in turns],status=dict(status,updated_at=time.time()))
                        # Durable append first: crash recovery can duplicate terminal records, never lose them.
                        if final:write_episode_record(run/'results',spec.id,eid,record['meta'],record['turns'],record['status'])
                        atomic_json(checkpoint,record)
                    if init['status']!='complete':
                        status.update(status='initialization_failed',reason=init.get('error',init['status']),s0_failure=init['status']);save(True)
                    else:
                        assert all(complete_turn(t) for t in turns if t.role=='assistant')
                        for i,prompt in enumerate(branch['prompts'][status['completed_query_turns']:],status['completed_query_turns']):
                            messages=_build_transcript_for_replay(turns,branch_spec)+[dict(role='user',content=prompt)]
                            try:response=request(client(branch_spec),messages,unit['system'],run,spec.id,unit['id'],f'{branch["name"]}-{replay}-{i}')
                            except ContextOverflow as exc:status.update(status='context_overflow',reason=str(exc));break
                            turns.extend([Turn('user',prompt),response]);status['completed_query_turns']=i+1
                            if not complete_turn(response):
                                status.update(status='output_dead_loop' if response.raw_payload.get('finish_reason')=='dead_loop' else 'incomplete_generation',reason='Incomplete response; inspect raw finish/channel fields');break
                            save()
                        else:status['status']='complete'
                        save(True)
                    statuses[status['status']]+=1
                    print(eid,status['status'],flush=True)
            atomic_json(done,dict(status='terminal',counts=dict(statuses),configuration_sha256=m['configuration_sha256'],finished_at=time.time()))
            processed+=1
        if args.limit_units and processed>=args.limit_units:break
    atomic_json(run/'workers'/(args.worker+'.json'),dict(model=spec.id,phase='worker_finished',updated_at=time.time(),units=processed,pid=os.getpid()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--model',required=True);p.add_argument('--worker',required=True);p.add_argument('--endpoint');p.add_argument('--limit-units',type=int);p.add_argument('--regime',choices=['greedy','model_default'],required=True);p.add_argument('--pilot-only',action='store_true');worker(p.parse_args())
