"""Dispatch audited ready batches on the separately authorized single A800."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/workspace/2026iclr_private_consistency/llm-private-consistency')
NAME = 'qwen3.8-27b'


def write(path, value):
    p = path.with_suffix('.tmp')
    p.write_text(json.dumps(value, indent=2))
    p.replace(path)


def main():
    lock = (HERE / 'single27_dispatch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    rows = [r for r in manifest['inputs'] if r['model'] == NAME]
    process, launches = None, []
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            launches[-1]['exit_code'] = process.returncode
            if process.returncode:
                write(HERE / 'SINGLE27_DISPATCH_STATUS.json', dict(phase='failed', launches=launches, at=time.time()))
                return
            process = None
        ready, unannotated = [], []
        for row in rows:
            p = HERE / 'cleaned' / (row['id'] + '.json')
            if not p.exists() or json.loads(p.read_text())['status'] in ['delegated_pending','delegated_to_global']:
                unannotated.append(row['id'])
            elif json.loads(p.read_text())['status'] == 'passed' and not (HERE / 'continuations/clean' / p.name).exists() and not (HERE / 'errors' / p.name).exists():
                ready.append(row['id'])
        if process is None and (len(ready) >= 3 or ready and not unannotated):
            memory = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).splitlines()
            if all(int(v) < 500 for v in memory):
                command = [str(BASE / '.runtime/qwen38/bin/python'), '-u', str(HERE / 'infer_full_v3.py'), '--model', NAME]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
                log = HERE / 'logs' / ('single27-batch-' + str(time.time_ns()) + '.log')
                with log.open('a') as f:
                    process = subprocess.Popen(command, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT,
                                               stdin=subprocess.DEVNULL, start_new_session=True)
                launches.append(dict(pid=process.pid, at=time.time(), ready=len(ready), command=command, exit_code=None, log=str(log)))
        write(HERE / 'SINGLE27_DISPATCH_STATUS.json', dict(phase='running', launches=launches, ready=len(ready),
              unannotated=len(unannotated), at=time.time()))
        if not unannotated and not ready and process is None:
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
