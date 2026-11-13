"""Synchronize the explicit recovery overlay and collect evidence without changing baselines."""
from pathlib import Path
from collections import Counter
import fcntl
import hashlib
import io
import json
import os
import shlex
import subprocess
import tarfile
import time

HERE = Path(__file__).resolve().parent
REC = HERE / 'network_recovery_20261112'
REMOTE = '/workspace/2026iclr_private_consistency/cot_redaction_20261111/full'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o',
       'UserKnownHostsFile=' + str(HERE.parent / 'known_hosts'), '-p', '30854', 'root@127.0.0.1']
sys_path = str(HERE)
import sys
sys.path.insert(0, sys_path)
from core import write


def main():
    lock = (HERE / 'driver.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    known = {}
    while True:
        errors = []
        paths = list((HERE / 'cleaned').glob('*.json')) + [REC / 'STATUS.json', REC / 'PLAN.json']
        hashes = {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        fresh = [p for p in paths if known.get(str(p.relative_to(HERE))) != hashes[str(p.relative_to(HERE))]]
        try:
            if fresh:
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
                    for p in fresh:
                        tar.add(p, arcname=str(p.relative_to(HERE)))
                subprocess.run(SSH + ['tar -xzf - -C ' + REMOTE], input=buffer.getvalue(), capture_output=True, timeout=60, check=True)
                known.update(hashes)
            script = '''from pathlib import Path
import tarfile,sys
r=Path(ROOT)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
 for name in ['continuations','gates','workers','errors','RECOVERY_GPU_STATUS.json']:
  p=r/name
  if p.exists():tar.add(p,arcname=name)
'''.replace('ROOT', repr(REMOTE))
            result = subprocess.run(SSH + ['python3 -c ' + shlex.quote(script)], capture_output=True, timeout=90, check=True)
            dest = HERE / 'remote/eight_a800'
            with tarfile.open(fileobj=io.BytesIO(result.stdout), mode='r:gz') as tar:
                # Validate entries and replace each complete file atomically: readers must
                # never observe tar's truncate-then-write window on existing JSON evidence.
                for member in tar.getmembers():
                    target = (dest / member.name).resolve()
                    if dest.resolve() not in target.parents or not (member.isfile() or member.isdir()):
                        raise ValueError('Unsafe remote archive member: ' + member.name)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    data = tar.extractfile(member).read()
                    if target.suffix == '.json':
                        json.loads(data)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(target.name + '.sync-' + str(os.getpid()) + '.tmp')
                    temporary.write_bytes(data)
                    temporary.replace(target)
        except Exception as exc:
            errors.append(repr(exc))
        annotations = Counter(json.loads(p.read_text())['status'] for p in (HERE / 'cleaned').glob('*.json'))
        semantic = json.loads((REC / 'STATUS.json').read_text())
        gpu_path = HERE / 'remote/eight_a800/RECOVERY_GPU_STATUS.json'
        gpu = json.loads(gpu_path.read_text()) if gpu_path.exists() else {}
        plan = json.loads((REC / 'PLAN.json').read_text())
        missing = []
        for row in plan['tasks']:
            p = HERE / 'cleaned' / (row['id'] + '.json')
            if json.loads(p.read_text())['status'] == 'passed':
                base = HERE / 'remote/eight_a800'
                if not all((base / 'continuations' / a / p.name).exists() for a in ['full', 'clean']) and not (base / 'errors' / p.name).exists():
                    missing.append(row['id'])
        done = not errors and semantic['phase'] in ['completed', 'api_stopped', 'canary_failed'] and not missing and gpu.get('phase') == 'completed'
        value = dict(phase='settled_recovery_needs_analysis' if done else 'running', pid=os.getpid(), at=time.time(),
                     recovery_phase=semantic['phase'], annotations=dict(annotations), passed_missing_generation=missing,
                     errors=errors, gpu=gpu, original_snapshot='network_recovery_20261112/baseline')
        write(REC / 'DRIVER_STATUS.json', value)
        write(HERE / 'STATUS.json', value)
        if done:
            break
        time.sleep(45)


if __name__ == '__main__':
    main()
