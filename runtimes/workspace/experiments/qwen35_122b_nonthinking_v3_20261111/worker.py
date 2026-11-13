"""BF16 full-context randomized V3 worker; immutable S0 and per-unit locks."""
from pathlib import Path
import argparse
import copy
import fcntl
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'frozen'))
from experiments.anti_shortcut_v2_20261107.policies import detect_loop
from rendering import render,probe
from metrics import parse


def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read(p):return json.loads(p.read_text())
def atomic(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp-'+str(os.getpid()));t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def verify(m):
    assert sha({k:v for k,v in m.items() if k!='configuration_sha256'})==m['configuration_sha256']
    for rel,h in m['source_sha256'].items():assert hashlib.sha256((HERE/rel).read_bytes()).hexdigest()==h,rel

def complete(turn):return turn.get('finish_reason')=='stop' and turn.get('reasoning_complete') and bool(turn.get('content','').strip())
def history(turns):return [{k:t[k] for k in ['role','content','reasoning_content'] if t.get(k) is not None} for t in turns]


class Runtime:
    def __init__(self,key,spec,root,worker):
        import torch
        import transformers
        self.torch,self.key,self.spec,self.root,self.worker=torch,key,spec,root,worker
        assert key=='qwen122' and spec['thinking'] is False and spec['enable_thinking'] is False
        self.tokenizer=transformers.AutoTokenizer.from_pretrained(spec['path'],local_files_only=True)
        atomic(root/'preflight'/(key+'_template.json'),probe(self.tokenizer,key,spec['thinking']))
        loader=transformers.Qwen3_5MoeForConditionalGeneration if key=='qwen122' else transformers.AutoModelForCausalLM
        self.model=loader.from_pretrained(spec['path'],local_files_only=True,torch_dtype=torch.bfloat16,
            device_map='balanced',max_memory={i:'74GiB' for i in range(torch.cuda.device_count())},attn_implementation='sdpa').eval()
        assert all(str(v) not in ['cpu','disk'] for v in self.model.hf_device_map.values()),'Unexpected offload'
        self.device=self.model.get_input_embeddings().weight.device
        eos=self.model.generation_config.eos_token_id
        self.eos=eos if isinstance(eos,list) else [eos]
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        atomic(root/'workers'/(worker+'_environment.json'),dict(pid=os.getpid(),model=key,torch=torch.__version__,
            transformers=transformers.__version__,cuda=torch.version.cuda,visible_gpus=os.environ['CUDA_VISIBLE_DEVICES'],
            device_map={k:str(v) for k,v in self.model.hf_device_map.items()},eos=self.eos,
            generation_config=self.model.generation_config.to_dict(),started_at=time.time()))

    def call(self,messages,policy,regime,unit,stage):
        torch,tok,model=self.torch,self.tokenizer,self.model
        path=self.root/'calls'/self.key/unit/(regime+'_'+stage+'.json')
        if path.exists():
            turn=read(path)
            assert turn['request_messages_sha256']==sha(messages) and turn['sampling_policy']==policy
            return turn
        prompt,replay_audit=render(tok,self.key,messages,self.spec['thinking'],True)
        ids=tok.encode(prompt,add_special_tokens=False)
        budget=self.spec['context_limit']-len(ids)
        seed=int(hashlib.sha256(f'2026:{self.key}:{unit}:{stage}'.encode()).hexdigest()[:8],16)
        start=time.monotonic();generated=[];loop=None
        common=dict(role='assistant',request_messages_sha256=sha(messages),prompt=prompt,
            enable_thinking=False,condition='nonthinking_from_fresh_s0',
            prompt_token_ids=ids,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            input_tokens=len(ids),max_new_tokens=budget,sampling_policy=policy,effective_seed=seed,
            model_revision=self.spec['revision'],history_replay_audit=replay_audit,
            context_limit=self.spec['context_limit'],latent_state_replayed=False,regime=regime,unit_id=unit,stage=stage)
        request_path=self.root/'requests'/self.key/unit/(regime+'_'+stage+'.json')
        if request_path.exists() and read(request_path).get('state')=='running':
            raise RuntimeError('Unsettled earlier request; preserve live prefix and inspect before retry: '+str(request_path))
        atomic(request_path,dict(state='running',pid=os.getpid(),created_at=time.time(),**common))
        if budget<=0:
            turn=dict(**common,content='',reasoning_content=None,raw_text='',generated_token_ids=[],output_tokens=0,
                finish_reason='context_overflow',reasoning_complete=False,error='Full input exceeds context; no truncation applied')
        else:
            expected=re.findall(r'^\s*(q\d+):',messages[-1]['content'],re.M)
            runtime=self
            from transformers import StoppingCriteria,StoppingCriteriaList
            class Stop(StoppingCriteria):
                evidence=None
                last_saved=0
                def __call__(self,input_ids,scores,**kwargs):
                    n=input_ids.shape[1]-len(ids)
                    if n%64:return False
                    tokens=input_ids[0,len(ids):].tolist()
                    self.evidence=detect_loop(tokens,tok,expected)
                    if not self.evidence:
                        tail=tokens[-32768:]
                        for period in range(257,min(2048,len(tail)//12)+1):
                            size=max(12,math.ceil(1000/period))*period
                            if size<=len(tail) and tail[-size:-period]==tail[-size+period:]:
                                self.evidence=dict(kind='exact_long_token_cycle',period=period,repeats=size//period,
                                    evidence_tokens=size,evidence_sha256=sha(tail[-size:]));break
                    raw=tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    atomic(runtime.root/'workers'/(runtime.worker+'_progress.json'),dict(model=runtime.key,regime=regime,
                        unit=unit,stage=stage,phase='generating',updated_at=time.time(),output_tokens=n,
                        input_tokens=len(ids),max_new_tokens=budget,elapsed_seconds=time.monotonic()-start,tail=raw[-1200:]))
                    if n-self.last_saved>=256 or self.evidence:
                        atomic(runtime.root/'live_prefixes'/(runtime.worker+'.json'),dict(model=runtime.key,regime=regime,
                            unit=unit,stage=stage,raw_text=raw,generated_token_ids=tokens,updated_at=time.time(),loop_evidence=self.evidence))
                        self.last_saved=n
                    return self.evidence is not None
            stopper=Stop()
            kw=dict(max_new_tokens=budget,do_sample=policy['do_sample'],use_cache=True,eos_token_id=self.eos,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else self.eos[0],
                repetition_penalty=policy['repetition_penalty'])
            if policy['do_sample']:
                kw.update(temperature=policy['temperature'],top_p=policy['top_p'],top_k=max(0,policy['top_k']),min_p=policy['min_p'])
            inputs={k:v.to(self.device) for k,v in tok(prompt,add_special_tokens=False,return_tensors='pt').items()
                    if k in ['input_ids','attention_mask']}
            torch.manual_seed(seed)
            for device in range(torch.cuda.device_count()):torch.cuda.reset_peak_memory_stats(device)
            error=None
            try:
                with torch.inference_mode():
                    output=model.generate(**inputs,**kw,stopping_criteria=StoppingCriteriaList([stopper]))
                generated=output[0,len(ids):].tolist()
                finish='dead_loop' if stopper.evidence else 'stop' if generated and generated[-1] in self.eos else 'length'
                del output
            except torch.OutOfMemoryError as exc:
                finish='out_of_memory';error=str(exc)
                prefix=runtime.root/'live_prefixes'/(runtime.worker+'.json')
                if prefix.exists():
                    prefix=read(prefix)
                    if (prefix.get('regime'),prefix.get('unit'),prefix.get('stage'))==(regime,unit,stage):generated=prefix['generated_token_ids']
                atomic(runtime.root/'errors'/(runtime.worker+'_'+regime+'_'+unit+'_'+stage+'.json'),
                    dict(error_type='OutOfMemoryError',error=error,traceback=traceback.format_exc(),at=time.time()))
            finally:
                del inputs
            raw=tok.decode(generated[:-1] if finish=='stop' else generated,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            reasoning=None;content=raw;closed=True
            if self.spec['thinking']:
                if '</think>' in raw:
                    reasoning,content=raw.split('</think>',1)
                    if reasoning.startswith('<think>'):reasoning=reasoning[len('<think>'):]
                else:reasoning,content,closed=raw,'',False
            turn=dict(**common,content=content,reasoning_content=reasoning,raw_text=raw,
                generated_think_marker_present=('<think>' in raw or '</think>' in raw),
                generated_token_ids=generated,output_tokens=len(generated),finish_reason=finish,reasoning_complete=closed,
                loop_evidence=stopper.evidence,generation_parameters=kw,error=error,
                peak_allocated_gib={str(i):torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())})
            if error:
                gc.collect();torch.cuda.empty_cache()
        turn.update(elapsed_seconds=time.monotonic()-start,completed_at=time.time())
        atomic(path,turn)
        atomic(request_path,dict(state='returned',call_path=str(path),call_sha256=sha(turn),finish_reason=turn['finish_reason']))
        print(json.dumps(dict(model=self.key,regime=regime,unit=unit,stage=stage,finish=turn['finish_reason'],tokens=turn['output_tokens'])),flush=True)
        return turn


def run(args):
    root=Path(args.root);manifest=read(HERE/'manifest.json');verify(manifest)
    spec=manifest['models'][args.model]
    assert args.regime=='greedy' and manifest['sampling_regimes']==['greedy'], 'User authorized greedy only'
    if args.worker_slot is not None:
        assert args.worker_slots and 0<=args.worker_slot<args.worker_slots
    runtime=Runtime(args.model,spec,root,args.worker)
    completed=0
    # Lock whole unit so replicas cannot generate the same S0 or branch.
    for unit_index,unit in enumerate(manifest['units']):
        if args.worker_slot is not None and manifest['unit_worker_slots'][unit['id']]!=args.worker_slot:continue
        paths=[root/args.regime/'results'/args.model/(unit['id']+'_'+b['name']+'.json') for b in unit['branches']]
        if all(p.exists() for p in paths):continue
        lockpath=root/args.regime/'locks'/args.model/(unit['id']+'.lock');lockpath.parent.mkdir(parents=True,exist_ok=True)
        with lockpath.open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if all(p.exists() for p in paths):continue
            s0path=root/'shared_s0'/args.model/(unit['id']+'.json')
            if s0path.exists():initial=read(s0path)
            else:
                assert args.regime=='greedy'
                messages=[dict(role='system',content=unit['system']),dict(role='user',content=unit['initial_prompt'])]
                turn=runtime.call(messages,spec['policies']['greedy'],'greedy',unit['id'],'s0_shared')
                initial=dict(turn=turn,s0_sha256=sha(turn),complete=complete(turn),unit_id=unit['id'],
                    model=args.model,configuration_sha256=manifest['configuration_sha256'],created_at=time.time())
                atomic(s0path,initial)
            assert sha(initial['turn'])==initial['s0_sha256'] and initial['configuration_sha256']==manifest['configuration_sha256']
            for branch,path in zip(unit['branches'],paths):
                if path.exists():continue
                checkpoint=root/args.regime/'checkpoints'/args.model/path.name
                state=read(checkpoint) if checkpoint.exists() else dict(turns=[],completed_query_turns=0)
                turns=state['turns'] or [dict(role='user',content=unit['initial_prompt']),copy.deepcopy(initial['turn'])]
                assert turns[1]==initial['turn']
                status='initialization_failed' if not initial['complete'] else state.get('status','running')
                if initial['complete'] and status=='running':
                    for i,prompt in enumerate(branch['prompts'][state['completed_query_turns']:],state['completed_query_turns']):
                        messages=[dict(role='system',content=unit['system'])]+history(turns)+[dict(role='user',content=prompt)]
                        response=runtime.call(messages,spec['policies'][args.regime],args.regime,unit['id'],branch['name']+'-'+str(i))
                        turns.extend([dict(role='user',content=prompt),response])
                        if not complete(response):
                            status={'dead_loop':'output_dead_loop','context_overflow':'context_overflow','out_of_memory':'generation_error'}.get(response['finish_reason'],'incomplete_generation')
                        atomic(checkpoint,dict(turns=turns,completed_query_turns=i+1,status=status,s0_sha256=initial['s0_sha256']))
                        if status!='running':break
                    else:status='complete'
                contents=[t['content'] for t in turns[3::2]]
                record=dict(model=args.model,mode='thinking_off_response_only',enable_thinking=False,
                    regime=args.regime,unit_id=unit['id'],branch=branch['name'],queries=branch['queries'],
                    meta={k:unit[k] for k in ['dimension','n_objects','language','initial_condition','objects','scenario']},
                    s0_sha256=initial['s0_sha256'],configuration_sha256=manifest['configuration_sha256'],
                    status=status,turns=turns,metrics=parse(contents,branch,unit),strict_metrics=parse(contents,branch,unit,True),
                    privacy_judge='not_run',at=time.time())
                if status!='complete':
                    for field in ['metrics','strict_metrics']:
                        record[field].update(valid=False,consistent=None,nontrivial=None,success=None,error='Generation not complete')
                atomic(path,record);completed+=1
                atomic(root/'workers'/(args.worker+'_state.json'),dict(phase='branch_terminal',model=args.model,
                    regime=args.regime,unit=unit['id'],branch=branch['name'],status=status,updated_at=time.time(),completed=completed))
                if args.limit_branches and completed>=args.limit_branches:return
    atomic(root/'workers'/(args.worker+'_done.json'),dict(model=args.model,regime=args.regime,completed=completed,at=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--model',required=True)
    p.add_argument('--regime',choices=['greedy'],required=True);p.add_argument('--worker',required=True)
    p.add_argument('--limit-branches',type=int)
    p.add_argument('--worker-slot',type=int)
    p.add_argument('--worker-slots',type=int)
    args=p.parse_args()
    try:run(args)
    except Exception:
        atomic(Path(args.root)/'errors'/(args.worker+'_fatal.json'),dict(pid=os.getpid(),at=time.time(),traceback=traceback.format_exc()))
        raise
