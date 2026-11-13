"""Durable sequential GPU qualification; only this task's process groups are owned."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
OLD_PY='/workspace/2026iclr_private_consistency/llm-private-consistency/.runtime/vllm0112/bin/python'
NEW_PY=str(ROOT/'venv/bin/python')
COMPAT=str(ROOT/'cuda-compat/usr/local/cuda-13.0/compat')
GPT_NAME='gptoss120b_mxfp4_tp2_32k_r2_libcuda'
GPT64_NAME='gptoss120b_mxfp4_tp1_64k_r1'
KIMI_NAME='kimi27_int4_tp8_32k_r4_cuda130_curand'

def runtime_env(python):
    env=os.environ.copy()
    driver_dir=COMPAT if python==NEW_PY and Path(COMPAT).exists() else '/usr/lib/x86_64-linux-gnu'
    env['LD_LIBRARY_PATH']=driver_dir+':'+env.get('LD_LIBRARY_PATH','')
    env['TRITON_LIBCUDA_PATH']=driver_dir
    if python==NEW_PY:
        toolkit=ROOT/'toolchains/cuda130/nvidia/cu13'
        env.update(CUDA_HOME=str(toolkit),CUDA_PATH=str(toolkit),FLASHINFER_NVCC=str(toolkit/'bin/nvcc'),
                   CUDACXX=str(toolkit/'bin/nvcc'),MAX_JOBS='8',NVCC_THREADS='2',
                   FLASHINFER_WORKSPACE_BASE=str(ROOT/'kernel_cache_cuda130'),
                   TRITON_CACHE_DIR=str(ROOT/'triton_cache_cuda130'))
        env['LD_LIBRARY_PATH']=driver_dir+':'+str(toolkit/'lib')+':'+env.get('LD_LIBRARY_PATH','')
        env['PATH']=str(toolkit/'bin')+':'+env.get('PATH','')
    return env

def gpu_available(gpus):
    if (ROOT/'PAUSE_GPU_PROBES').exists():return False
    processes=subprocess.run(['ps','-eo','args'],capture_output=True,text=True)
    # User explicitly asked to let this entire experiment finish first.
    if 'random_pairwise_selective_cyclic_20261110/strong/worker.py' in processes.stdout:return False
    r=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
    if r.returncode:return False
    try:used={int(line.split(',')[0]):int(line.split(',')[1]) for line in r.stdout.strip().splitlines()}
    except (ValueError,IndexError):return False
    return all(used.get(int(i),999999)<256 for i in gpus.split(','))

def write(name,value):
    path=ROOT/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def ready(repo):
    p=ROOT/(repo.replace('/','--')+'_download.json')
    return p.exists() and json.loads(p.read_text()).get('status')=='complete'
def new_env_ready():
    r=subprocess.run([NEW_PY,'-c','import vllm,torch;assert vllm.__version__=="0.33.0";assert torch.cuda.is_available()'],capture_output=True,text=True,env=runtime_env(NEW_PY))
    if r.returncode:(ROOT/'new_env_check.log').write_text(r.stdout+r.stderr)
    return r.returncode==0
def run(repo,name,python,gpus,tp,context,memory=.90,text_only=False):
    model=ROOT/'models'/repo.replace('/','--')
    env=runtime_env(python);env.update(CUDA_VISIBLE_DEVICES=gpus,TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn')
    cmd=[python,'-u',str(ROOT/'probe_vllm.py'),'--root',str(ROOT),'--model',str(model),
         '--name',name,'--tp',str(tp),'--context',str(context),'--gpu-memory-utilization',str(memory)]
    if text_only:cmd.append('--text-only')
    with (ROOT/(name+'.log')).open('w') as log:
        p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write('ACTIVE_PROBE.json',dict(name=name,pid=p.pid,command=cmd,gpus=gpus,started=time.time()))
        try:code=p.wait(timeout=7200)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(30)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            code=124
    return dict(name=name,exit_code=code,finished=time.time())

def main():
    lock=(ROOT/'qualification.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=ROOT/'QUALIFICATION_STATUS.json'
    state=json.loads(previous.read_text()) if previous.exists() else dict(started=time.time(),probes=[])
    state.update(pid=os.getpid(),hostname=os.uname().nodename,restarted=time.time(),status='waiting_downloads')
    write('QUALIFICATION_STATUS.json',state)
    completed={key for key,name in [('gptoss',GPT_NAME),('gptoss64',GPT64_NAME),('kimi',KIMI_NAME)] if any(p['name']==name for p in state['probes'])}
    while len(completed)<3:
        if 'gptoss' not in completed and ready('openai/gpt-oss-120b') and gpu_available('0,1,2,3,4,5,6,7'):
            state['status']='gptoss_running';write('QUALIFICATION_STATUS.json',state)
            state['probes'].append(run('openai/gpt-oss-120b',GPT_NAME,OLD_PY,'0,1',2,32768))
            completed.add('gptoss');state['status']='waiting_kimi';write('QUALIFICATION_STATUS.json',state)
        if 'gptoss' in completed and 'gptoss64' not in completed and ready('openai/gpt-oss-120b') and gpu_available('0,1,2,3,4,5,6,7'):
            state['status']='gptoss64_running';write('QUALIFICATION_STATUS.json',state)
            state['probes'].append(run('openai/gpt-oss-120b',GPT64_NAME,OLD_PY,'0',1,65536,.96))
            completed.add('gptoss64');state['status']='waiting_kimi';write('QUALIFICATION_STATUS.json',state)
        if 'kimi' not in completed and ready('moonshotai/Kimi-K2.7-Code') and gpu_available('0,1,2,3,4,5,6,7') and new_env_ready():
            assert json.loads((ROOT/'operations/v0003_cuda130/PREFLIGHT_ROPE_SAMPLING.json').read_text())['passed'], 'Actual FlashInfer rope+sampling repair preflight required'
            assert not (ROOT/'probes'/KIMI_NAME).exists(), 'Preserve prior attempt; investigate before relaunch'
            state['status']='kimi_running';write('QUALIFICATION_STATUS.json',state)
            state['probes'].append(run('moonshotai/Kimi-K2.7-Code',KIMI_NAME,NEW_PY,'0,1,2,3,4,5,6,7',8,32768,.96,True))
            completed.add('kimi');state['status']='post_probe';write('QUALIFICATION_STATUS.json',state)
        if len(completed)<3:
            state['last_check']=time.time()
            state['gpu_available']={g:gpu_available(g) for g in ['0,1','0,1,2,3,4,5,6,7']}
            state['status']='waiting_downloads_or_idle_gpus'
            write('QUALIFICATION_STATUS.json',state)
            time.sleep(20)
    state.update(status='primary_probes_finished',finished=time.time())
    write('QUALIFICATION_STATUS.json',state)
    (ROOT/'FINAL_GPU_STATE.txt').write_text(subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout)

if __name__=='__main__':main()
