"""Bounded qualification only: official checkpoint, real generation, no judge."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import traceback

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--model',required=True)
    p.add_argument('--name',required=True);p.add_argument('--tp',type=int,default=2);p.add_argument('--context',type=int,default=32768)
    p.add_argument('--gpu-memory-utilization',type=float,default=.90)
    p.add_argument('--text-only',action='store_true',help='Disable image/video inputs and their profiling for text-only qualification.')
    a=p.parse_args();root=Path(a.root);out=root/'probes'/a.name;out.mkdir(parents=True,exist_ok=True)
    def write(name,d):
        f=out/name;t=f.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(f)
    env=dict(at=time.time(),pid=os.getpid(),hostname=os.uname().nodename,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
             model=a.model,tp=a.tp,context=a.context,gpu_memory_utilization=a.gpu_memory_utilization,text_only=a.text_only,packages={k:importlib.metadata.version(k) for k in ['torch','vllm','transformers','triton']},
             purpose='Bounded smoke/capacity qualification, not formal V3 generation; max-token outputs retain unfinished status')
    write('ENVIRONMENT.json',env);samples=[];stop=threading.Event()
    def monitor():
        while not stop.is_set():
            r=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
            samples.append(dict(at=time.time(),gpu=r.stdout));stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        from vllm import LLM,SamplingParams
        write('STATUS.json',dict(status='loading',at=time.time()))
        t=time.time()
        modality_kwargs={'limit_mm_per_prompt':{'image':0,'video':0}} if a.text_only else {}
        llm=LLM(model=a.model,tensor_parallel_size=a.tp,max_model_len=a.context,dtype='bfloat16',
                gpu_memory_utilization=a.gpu_memory_utilization,max_num_seqs=1,max_num_batched_tokens=2048,
                enforce_eager=True,trust_remote_code=True,disable_log_stats=False,seed=2026,**modality_kwargs)
        load_s=time.time()-t;tokenizer=llm.get_tokenizer()
        write('STATUS.json',dict(status='loaded',load_seconds=load_s,at=time.time()))
        result=[]
        def generate(label,messages,max_tokens):
            prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            t=time.time();r=llm.generate([prompt],SamplingParams(temperature=0,max_tokens=max_tokens),use_tqdm=False)[0];secs=time.time()-t
            item=dict(label=label,elapsed_seconds=secs,input_tokens=len(r.prompt_token_ids),output_tokens=len(r.outputs[0].token_ids),
                      output_tps=len(r.outputs[0].token_ids)/secs,finish_reason=r.outputs[0].finish_reason,stop_reason=r.outputs[0].stop_reason,
                      output=r.outputs[0].text,output_token_ids=list(r.outputs[0].token_ids),
                      prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),messages=messages)
            result.append(item);write('CALLS.json',result);return item
        generate('arithmetic_smoke',[dict(role='user',content='What is 17 times 23? Give the answer briefly.')],256)
        units=json.loads((root/'v3_units.json').read_text())
        unit=next(u for u in units if u['dimension']==2 and u['n_objects']==12)
        initial=[dict(role='system',content=unit['system']),dict(role='user',content=unit['initial_prompt'])]
        s0=generate('real_V3_2dN12_initialization',initial,2048)
        # Explicit smoke-only chat serialization; not asserted byte-equivalent to full thinking replay.
        query=initial+[dict(role='assistant',content=s0['output']),dict(role='user',content=unit['branches'][0]['prompts'][0])]
        generate('real_V3_first_query_smoke',query,1024)
        # Synthetic long-input stress; retain exact token count and budget, no truncation claim.
        n=max(1000,(a.context-2048)//4)
        content=('Calibration material. Preserve the complete input for this capacity test.\n'+'red blue green white '*n+'\nWhat is 17 times 23?')
        ids=tokenizer.encode(content)
        if len(ids)>a.context-512:
            content=tokenizer.decode(ids[:a.context-1024])+'\nWhat is 17 times 23?'
        generate('synthetic_long_context_smoke',[dict(role='user',content=content)],128)
        write('RESULT.json',dict(status='generation_passed',load_seconds=load_s,calls=len(result),at=time.time(),
            note='Capacity smoke only. EOS/length in CALLS.json; bounded initialization/query is not a full V3 trajectory, replay adapter not yet qualified.'))
    except BaseException as e:
        write('RESULT.json',dict(status='failed',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),at=time.time()))
        raise
    finally:
        stop.set();thread.join(3);write('GPU_SAMPLES.json',samples)

if __name__=='__main__':main()
