"""Dispatch only audited missing continuations on observed idle GPUs 2..7."""
from pathlib import Path
from collections import Counter
import fcntl
import json
import os
import subprocess
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/workspace/2026iclr_private_consistency/llm-private-consistency')
SPECS = [('qwen3.8-27b',1,'qwen38',3), ('qwen3-4b-thinking',1,'vllm0112',3), ('nemotron-nano-9b',1,'vllm0112',3), ('ouro-2.6b-thinking',2,'vllm0112',3), ('nanbeige33',2,'qwen38',3), ('qwen122',4,'qwen38',3)]


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(p)


def free_lock(p):
    with p.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False


def main():
    locks = []
    for name in ['rotation.lock', 'single27_dispatch.lock', 'recovery_gpu_queue.lock']:
        lock = (HERE / name).open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    active, launches, errors, first_ready = {}, [], {}, {}
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        for name, item in list(active.items()):
            if item['process'].poll() is not None:
                item['exit_code'] = item['process'].returncode
                launches.append({k: v for k, v in item.items() if k != 'process'})
                if item['exit_code']:
                    errors[name] = item['exit_code']
                del active[name]
        phase_path = HERE / 'SOL_STATUS.json'
        phase = json.loads(phase_path.read_text())['phase'] if phase_path.exists() else 'awaiting_sync'
        semantic_done = phase in ['review_complete']
        memory = {int(a): int(b) for a, b in (line.split(',') for line in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True).splitlines())}
        allocated = {g for x in active.values() for g in x['gpus']}
        free = [g for g in range(2, 8) if memory.get(g, 999999) < 500 and g not in allocated]
        waiting = {}
        for name, needed, runtime, minimum in SPECS:
            ready = []
            for row in manifest['inputs']:
                if row['model'] != name:
                    continue
                jid = row['id']
                clean = HERE / 'cleaned' / (jid + '.json')
                if (HERE / 'continuations/clean' / (jid + '.json')).exists() or (HERE / 'errors' / (jid + '.json')).exists():
                    continue
                if clean.exists() and json.loads(clean.read_text())['status'] == 'passed':
                    ready.append(jid)
            waiting[name] = len(ready)
            if not ready:
                first_ready.pop(name, None)
                continue
            first_ready.setdefault(name, time.time())
            if name in active or name in errors or len(free) < needed:
                continue
            if len(ready) < minimum and not semantic_done and time.time() - first_ready[name] < 600:
                continue
            if not free_lock(HERE / 'model_locks' / (name + '.lock')):
                continue
            gpus, free = free[:needed], free[needed:]
            command = [str(BASE / '.runtime' / runtime / 'bin/python'), '-u', str(HERE / 'infer_full_v3.py'), '--model', name]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str, gpus)), HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2',
                       PYTHONDONTWRITEBYTECODE='1', VLLM_NO_USAGE_STATS='1', VLLM_WORKER_MULTIPROC_METHOD='spawn',
                       LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu:' + os.environ.get('LD_LIBRARY_PATH', ''))
            log = HERE / 'logs' / (name + '-network-recovery-' + str(time.time_ns()) + '.log')
            with log.open('a') as out:
                process = subprocess.Popen(command, env=env, cwd=HERE, stdout=out, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=True)
            active[name] = dict(model=name, pid=process.pid, process=process, gpus=gpus,
                                at=time.time(), command=command, ready=len(ready), log=str(log))
        done = semantic_done and not active and not any(waiting.values())
        write(HERE / 'RECOVERY_GPU_STATUS.json', dict(phase='completed' if done else 'running', at=time.time(), pid=os.getpid(),
              semantic_phase=phase, active={k: {a: b for a, b in v.items() if a != 'process'} for k, v in active.items()},
              launches=launches, errors=errors, waiting=waiting,
              policy='Only GPUs2..7 if actual memory<500MiB; shared locks; batch ready contexts; no changed model parameters'))
        if done:
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
