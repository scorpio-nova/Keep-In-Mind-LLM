"""Run ready inference batches and return idle GPUs to other authorized models."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/workspace/2026iclr_private_consistency/llm-private-consistency')
SPECS = [('ouro-2.6b-thinking', 2, 'vllm0112'), ('nanbeige33', 2, 'qwen38'),
         ('qwen3-4b-thinking', 1, 'vllm0112'), ('nemotron-nano-9b', 1, 'vllm0112'), ('qwen122', 4, 'qwen38')]


def write(p, x):
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, indent=2))
    t.replace(p)


def main():
    lock = (HERE / 'rotation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    m = json.loads((HERE / 'manifest.json').read_text())
    rows = {name: [r for r in m['inputs'] if r['model'] == name] for name, _, _ in SPECS}
    active, launches, errors, last = {}, [], {}, {}
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        for name, item in list(active.items()):
            if item['process'].poll() is not None:
                item['exit_code'] = item['process'].returncode
                launches.append({k: v for k, v in item.items() if k != 'process'})
                if item['exit_code']:
                    errors[name] = item['exit_code']
                del active[name]
                last[name] = time.time()
        memory = {int(a): int(b) for a, b in (l.split(',') for l in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True).splitlines())}
        allocated = {g for x in active.values() for g in x['gpus']}
        free = [g for g in range(2, 8) if memory.get(g, 999999) < 500 and g not in allocated]
        waiting = {}
        for name, count, runtime in SPECS:
            if name in active or name in errors:
                continue
            existing_path = HERE / 'workers' / (name + '.json')
            if existing_path.exists():
                existing = json.loads(existing_path.read_text())
                cmdline = Path('/proc/' + str(existing.get('pid', -1)) + '/cmdline')
                if cmdline.exists() and b'infer_full' in cmdline.read_bytes():
                    continue
            gatepath = HERE / 'gates' / (name + '.json')
            gate = json.loads(gatepath.read_text()) if gatepath.exists() else None
            if gate is not None and not gate['passed']:
                continue
            ready = []
            for row in rows[name]:
                p = HERE / 'cleaned' / (row['id'] + '.json')
                if not p.exists() or (HERE / 'continuations/clean' / (row['id'] + '.json')).exists():
                    continue
                if json.loads(p.read_text())['status'] == 'passed':
                    ready.append(row['id'])
            waiting[name] = len(ready)
            if gate is not None and not ready:
                continue
            if len(free) < count or time.time() - last.get(name, 0) < 45:
                continue
            gpus, free = free[:count], free[count:]
            command = [str(BASE / '.runtime' / runtime / 'bin/python'), '-u', str(HERE / 'infer_full_v3.py'), '--model', name]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str, gpus)), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1',
                       VLLM_NO_USAGE_STATS='1', VLLM_WORKER_MULTIPROC_METHOD='spawn',
                       LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu:' + os.environ.get('LD_LIBRARY_PATH', ''))
            log = HERE / 'logs' / (name + '-rotation-' + str(time.time_ns()) + '.log')
            with log.open('a') as f:
                p = subprocess.Popen(command, env=env, cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
            active[name] = dict(model=name, pid=p.pid, process=p, gpus=gpus, at=time.time(), command=command, ready=len(ready), log=str(log))
        write(HERE / 'ROTATION_STATUS.json', dict(at=time.time(), active={k: {a: b for a, b in v.items() if a != 'process'} for k, v in active.items()},
              previous_launches=launches, errors=errors, waiting_ready=waiting, policy='GPUs0/1 excluded; idle waiting workers yield after45sec; keep generated outputs'))
        annotations_terminal = all((HERE / 'cleaned' / (row['id'] + '.json')).exists() and
            json.loads((HERE / 'cleaned' / (row['id'] + '.json')).read_text())['status'] not in ['delegated_pending','delegated_to_global']
            for row in m['inputs'])
        if annotations_terminal and not active and not any(waiting.values()):
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
