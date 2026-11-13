"""Run the frozen51-case audit supplement in an isolated GPU/output workspace."""
from pathlib import Path
import fcntl
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
SUP = HERE / 'audit_correction_v2_20261112'
REMOTE = '/workspace/2026iclr_private_consistency/cot_redaction_20261111/full'
DEST = REMOTE + '/supplements/audit_correction_v2_20261112'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o',
       'UserKnownHostsFile=' + str(HERE.parent / 'known_hosts'), '-p', '30854', 'root@127.0.0.1']
sys.path.insert(0, str(HERE))
from core import write


def state(phase, **kwargs):
    write(SUP / 'INFERENCE_STATUS.json', dict(phase=phase, pid=os.getpid(), at=time.time(), **kwargs))


def prepare():
    source_manifest = json.loads((HERE / 'manifest.json').read_text())
    plan = json.loads((SUP / 'PLAN.json').read_text())
    assert hashlib.sha256((HERE / 'manifest.json').read_bytes()).hexdigest() == plan['source_manifest_sha256']
    ids = {r['id'] for r in plan['tasks']}
    manifest = dict(source_manifest, protocol='audit_correction_v2_original51_failure_cohort',
                    inputs=[r for r in source_manifest['inputs'] if r['id'] in ids],
                    parent_manifest_sha256=plan['source_manifest_sha256'],
                    scope='Conditional original51 audit-failure supplement; no primary success-rate replacement')
    write(SUP / 'manifest.json', manifest)
    for name in ['inputs', 'reference']:
        target = SUP / name
        if not target.exists():
            target.symlink_to(HERE / name, target_is_directory=True)
    queue = (HERE / 'recovery_gpu_queue.py').read_text()
    specs = "SPECS = [('qwen3-4b-thinking',1,'vllm0112',1), ('nemotron-nano-9b',1,'vllm0112',1), ('ouro-2.6b-thinking',2,'vllm0112',1), ('nanbeige33',2,'qwen38',1), ('qwen122',4,'qwen38',1)]"
    queue, count = re.subn(r'SPECS = \[.*?\]\n\n', specs + '\n\n', queue, count=1, flags=re.S)
    assert count == 1
    queue = queue.replace("HERE / 'network_recovery_20261112/STATUS.json'", "HERE / 'AUDIT_STATUS.json'")
    queue = queue.replace("['completed', 'api_stopped', 'canary_failed']", "['audited_needs_generation', 'api_stopped']")
    compile(queue, 'supplement_gpu_queue.py', 'exec')
    (SUP / 'supplement_gpu_queue.py').write_text(queue)
    for name in ['infer_full_v3.py', 'core.py']:
        shutil.copy2(HERE / name, SUP / name)
    shutil.copytree(HERE / 'src', SUP / 'src', dirs_exist_ok=True)
    shutil.copy2(SUP / 'STATUS.json', SUP / 'AUDIT_STATUS.json')
    return manifest


def deploy(manifest):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        for name in ['manifest.json', 'PLAN.json', 'AUDIT_STATUS.json', 'supplement_gpu_queue.py', 'infer_full_v3.py', 'core.py', 'src', 'cleaned']:
            path = SUP / name
            if path.exists():
                archive.add(path, arcname=name)
    subprocess.run(SSH + ['mkdir -p ' + DEST + ' && tar -xzf - -C ' + DEST], input=buffer.getvalue(),
                   capture_output=True, timeout=60, check=True)
    code = '''from pathlib import Path
import json,shutil,subprocess,time,hashlib
root=Path(ROOT);r=Path(DEST)
for n in ['inputs','reference','model_locks']:
 p=r/n
 if not p.exists():p.symlink_to(root/n,target_is_directory=True)
for n in ['rotation.lock','single27_dispatch.lock']:
 p=r/n
 if not p.exists():p.symlink_to(root/n)
for n in ['logs','workers','errors','continuations/full','continuations/clean']:(r/n).mkdir(parents=True,exist_ok=True)
shutil.copytree(root/'gates',r/'gates',dirs_exist_ok=True)
m=json.loads((r/'manifest.json').read_text())
ids={x['id'] for x in m['inputs']}|{x for s in m['models'].values() for x in s['pilot_ids']}
cache={}
for jid in ids:
 p=root/'continuations/full'/(jid+'.json');q=r/'continuations/full'/p.name
 if p.exists():
  if not q.exists():shutil.copy2(p,q)
  cache[jid]=hashlib.sha256(q.read_bytes()).hexdigest()
(r/'FULL_CACHE_PROVENANCE.json').write_text(json.dumps(dict(parent=str(root),sha256=cache),indent=2))
launch=r/'INFERENCE_LAUNCH.json'
if launch.exists():
 old=json.loads(launch.read_text());print(json.dumps(old));raise SystemExit(0)
with (r/'logs/queue.log').open('a') as log:
 p=subprocess.Popen(['python3','-u',str(r/'supplement_gpu_queue.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
record=dict(pid=p.pid,at=time.time(),workspace=str(r),script='supplement_gpu_queue.py',sha256=hashlib.sha256((r/'supplement_gpu_queue.py').read_bytes()).hexdigest(),excluded_gpus=[0,1])
launch.write_text(json.dumps(record,indent=2));print(json.dumps(record))
'''.replace('ROOT', repr(REMOTE)).replace('DEST', repr(DEST))
    result = subprocess.run(SSH + ['python3 -c ' + shlex.quote(code)], capture_output=True, text=True, timeout=30, check=True)
    write(SUP / 'INFERENCE_LAUNCH.json', json.loads(result.stdout))


def collect():
    code = '''from pathlib import Path
import tarfile,sys
r=Path(DEST)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
 for name in ['continuations','gates','workers','errors','RECOVERY_GPU_STATUS.json','INFERENCE_LAUNCH.json','FULL_CACHE_PROVENANCE.json']:
  p=r/name
  if p.exists():tar.add(p,arcname=name)
'''.replace('DEST', repr(DEST))
    result = subprocess.run(SSH + ['python3 -c ' + shlex.quote(code)], capture_output=True, timeout=90, check=True)
    dest = SUP / 'remote/eight_a800'
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode='r:gz') as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            assert dest.resolve() in target.parents and (member.isfile() or member.isdir())
        tar.extractall(dest)
    return dest


def main():
    singleton = (SUP / 'inference_driver.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        status = json.loads((SUP / 'STATUS.json').read_text())
        if status['phase'] == 'blocked_by_priority1':
            state('blocked_by_priority1')
            return
        if status['phase'] in ['audited_needs_generation', 'api_stopped']:
            break
        state('waiting_audit_confirmation')
        time.sleep(30)
    manifest = prepare()
    deploy(manifest)
    while True:
        try:
            dest = collect()
            import analyze_full
            analyze_full.HERE = SUP
            analyze_full.main()
            result = json.loads((SUP / 'RESULTS.json').read_text())
            lines = ['# 原51项审计失败：定向纠正v2补充结果', '',
                     '预定全51原失败子集，额外纠正一次并独立审计；不覆盖原版失败分母，不代表全398输入的新版方法评估。',
                     '待测模型、greedy、BF16、完整历史、fresh KV、2048输出预算不变。旧版CLEAN未复用；相同原始前缀FULL缓存记录来源。', '',
                     '| 模型 | 原失败子集 | v2审计通过 | v2审计失败 | 配对可评分 | 标签变化/关系 |',
                     '|---|---:|---:|---:|---:|---:|']
            for row in result['summaries']:
                if not row['frozen_contexts']:
                    continue
                c = row['counts']
                lines.append(f"| {row['model']} | {row['frozen_contexts']} | {c.get('edit_passed',0)} | {c.get('edit_audit_failed',0)} | {c.get('paired_contexts',0)} | {c.get('changed_relations',0)}/{c.get('paired_relations',0)} |")
            audit_status = json.loads((SUP / 'STATUS.json').read_text())
            lines += ['', '独立审计阶段：' + audit_status['phase'] + '；全51状态：' + str(audit_status.get('counts', {})),
                      '未通过/未完成审计、生成失败、格式失败均单列；可评分配对条件与主实验相同。每模型仍仅4个S0，固定前缀不拼为在线多轮consistency。']
            (SUP / 'REPORT.md').write_text('\n'.join(lines) + '\n')
            gpu = json.loads((dest / 'RECOVERY_GPU_STATUS.json').read_text())
            missing = []
            for row in manifest['inputs']:
                p = SUP / 'cleaned' / (row['id'] + '.json')
                if p.exists() and json.loads(p.read_text())['status'] == 'passed':
                    if not all((dest / 'continuations' / arm / p.name).exists() for arm in ['full','clean']) and not (dest / 'errors' / p.name).exists():
                        missing.append(row['id'])
            done = gpu['phase'] == 'completed' and not missing
            state('settled_needs_backup_and_resource_verification' if done else 'generating', missing=missing, gpu=gpu)
            if done:
                break
        except Exception as exc:
            state('collection_error_retrying', error=repr(exc))
        time.sleep(45)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        state('engineering_error', error=repr(exc))
        raise
