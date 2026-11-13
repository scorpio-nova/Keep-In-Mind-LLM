"""Transfer immutable audited edits and collect remote evidence until settled."""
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
REMOTE = '/workspace/2026iclr_private_consistency/cot_redaction_20261111/full'
HOSTS = [('eight_a800', ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'UserKnownHostsFile=' + str(HERE.parent / 'known_hosts'), '-p', '30854', 'root@127.0.0.1'])]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def main():
    lock = (HERE / 'driver.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    known = {host: {} for host, _ in HOSTS}
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        states, errors = {}, []
        edits = {p.name: p for p in (HERE / 'cleaned').glob('*.json')}
        for host, ssh in HOSTS:
            try:
                hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in edits.items()}
                fresh = {name for name, digest in hashes.items() if known[host].get(name) != digest}
                if fresh:
                    buffer = io.BytesIO()
                    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
                        for name in fresh:
                            archive.add(edits[name], arcname='cleaned/' + name)
                    subprocess.run(ssh + ['tar -xzf - -C ' + REMOTE], input=buffer.getvalue(), capture_output=True, timeout=60, check=True)
                    known[host].update({name: hashes[name] for name in fresh})
                script = '''from pathlib import Path
import tarfile,sys
r=Path(ROOT)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz')as tf:
 for name in ['continuations','gates','workers','errors','SCHEDULER_STATUS.json','ROTATION_STATUS.json']:
  p=r/name
  if p.exists():tf.add(p,arcname=name)
'''.replace('ROOT', repr(REMOTE))
                result = subprocess.run(ssh + ['python3 -c ' + shlex.quote(script)], capture_output=True, timeout=90, check=True)
                dest = HERE / 'remote' / host
                dest.mkdir(parents=True, exist_ok=True)
                with tarfile.open(fileobj=io.BytesIO(result.stdout), mode='r:gz') as archive:
                    archive.extractall(dest, filter='data')
                workers = {}
                for p in (dest / 'workers').glob('*.json'):
                    workers[p.stem] = json.loads(p.read_text())
                states[host] = workers
            except Exception as exc:
                errors.append(dict(host=host, error=repr(exc)))
        counts = Counter(json.loads(p.read_text())['status'] for p in edits.values())
        continuations = list((HERE / 'remote').glob('*/continuations/*/*.json'))
        status = dict(phase='running', pid=os.getpid(), at=time.time(), annotations=dict(counts), continuation_files=len(continuations),
                      workers=states, errors=errors)
        semantic = HERE / 'SEMANTIC_STATUS.json'
        if semantic.exists():
            status['semantic_phase'] = json.loads(semantic.read_text())['phase']
        all_workers = {k: v for group in states.values() for k, v in group.items()}
        manifest = json.loads((HERE / 'manifest.json').read_text())
        settled = {'completed', 'failed', 'gate_failed', 'deadline'}
        # A yielding worker is intentional: settlement depends on saved per-context evidence.
        settlement = {}
        base = HERE / 'remote/eight_a800'
        for model in manifest['models']:
            gatepath = base / 'gates' / (model + '.json')
            gate = json.loads(gatepath.read_text()) if gatepath.exists() else None
            pending_annotation, pending_generation, terminal = [], [], []
            for row in manifest['inputs']:
                if row['model'] != model:
                    continue
                jid = row['id']
                editpath = HERE / 'cleaned' / (jid + '.json')
                if not editpath.exists():
                    pending_annotation.append(jid)
                    continue
                edit = json.loads(editpath.read_text())
                if edit['status'] in ['delegated_pending', 'delegated_to_global']:
                    pending_annotation.append(jid)
                    continue
                if edit['status'] != 'passed':
                    terminal.append(jid)
                    continue
                has_outputs = all((base / 'continuations' / arm / (jid + '.json')).exists() for arm in ['full','clean'])
                has_error = (base / 'errors' / (jid + '.json')).exists()
                if has_outputs or has_error or gate is not None and not gate['passed']:
                    terminal.append(jid)
                else:
                    pending_generation.append(jid)
            settlement[model] = dict(annotation_pending=len(pending_annotation), generation_pending=len(pending_generation),
                                     terminal=len(terminal), gate=gate)
        status['model_settlement'] = settlement
        aux_path = HERE / 'SEMANTIC_AUX_STATUS.json'
        if aux_path.exists():
            status['semantic_aux_phase'] = json.loads(aux_path.read_text())['phase']
        global_path = HERE / 'SEMANTIC_GLOBAL_STATUS.json'
        if global_path.exists():
            status['semantic_global_phase'] = json.loads(global_path.read_text())['phase']
        semantic_phase = status.get('semantic_phase')
        if not errors and status.get('semantic_global_phase') in ['completed','api_stopped'] and semantic_phase in ['completed','api_stopped'] and all(not s['annotation_pending'] and not s['generation_pending'] for s in settlement.values()):
            status['phase'] = 'settled_needs_analysis'
        write(HERE / 'STATUS.json', status)
        if status['phase'] != 'running':
            break
        time.sleep(45)


if __name__ == '__main__':
    main()
