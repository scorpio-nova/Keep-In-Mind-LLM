"""Continuously transfer explicitly reviewed Sol edits into a separate GPU workspace."""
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
SOL = HERE / 'sol_review_20261112'
PARENT = '/workspace/2026iclr_private_consistency/cot_redaction_20261111/full'
REMOTE = PARENT + '/supplements/sol_review_20261112'
SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','-o',
       'UserKnownHostsFile='+str(HERE.parent/'known_hosts'),'-p','30854','root@127.0.0.1']
sys.path.insert(0,str(HERE))
from core import write


def state(phase, **kwargs):
    write(SOL/'INFERENCE_STATUS.json',dict(phase=phase,pid=os.getpid(),at=time.time(),**kwargs))


def prepare():
    plan=json.loads((SOL/'PLAN.json').read_text());m=json.loads((HERE/'manifest.json').read_text())
    assert hashlib.sha256((HERE/'manifest.json').read_bytes()).hexdigest()==plan['source_manifest_sha256']
    ids={x['id'] for x in plan['tasks']}
    m=dict(m,protocol=plan['version'],inputs=[r for r in m['inputs'] if r['id'] in ids],
           scope='Sol editing and same-assistant self-review on169 selected prior failures, not independent MiMo audit')
    write(SOL/'manifest.json',m)
    for name in ['inputs','reference']:
        if not (SOL/name).exists():(SOL/name).symlink_to(HERE/name,target_is_directory=True)
    for name in ['core.py','infer_full_v3.py']:shutil.copy2(HERE/name,SOL/name)
    shutil.copytree(HERE/'src',SOL/'src',dirs_exist_ok=True)
    queue=(HERE/'recovery_gpu_queue.py').read_text()
    specs="SPECS = [('qwen3.8-27b',1,'qwen38',3), ('qwen3-4b-thinking',1,'vllm0112',3), ('nemotron-nano-9b',1,'vllm0112',3), ('ouro-2.6b-thinking',2,'vllm0112',3), ('nanbeige33',2,'qwen38',3), ('qwen122',4,'qwen38',3)]"
    queue,n=re.subn(r'SPECS = \[.*?\]\n\n',specs+'\n\n',queue,count=1,flags=re.S);assert n==1
    queue=queue.replace("HERE / 'network_recovery_20261112/STATUS.json'","HERE / 'SOL_STATUS.json'")
    queue=queue.replace("['completed', 'api_stopped', 'canary_failed']","['review_complete']")
    compile(queue,'sol_gpu_queue.py','exec');(SOL/'sol_gpu_queue.py').write_text(queue)


def sync(names):
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz') as tar:
        for name in names:tar.add(SOL/name,arcname=name)
    subprocess.run(SSH+['mkdir -p '+REMOTE+' && tar -xzf - -C '+REMOTE],input=buffer.getvalue(),capture_output=True,check=True,timeout=60)


def launch_remote():
    code='''from pathlib import Path
import subprocess,fcntl,shutil,json,time,hashlib
root=Path(PARENT);r=Path(REMOTE)
for name in ['inputs','reference','model_locks']:
 if not (r/name).exists():(r/name).symlink_to(root/name,target_is_directory=True)
for name in ['rotation.lock','single27_dispatch.lock']:
 if not (r/name).exists():(r/name).symlink_to(root/name)
for name in ['workers','logs','errors','continuations/full','continuations/clean']:(r/name).mkdir(parents=True,exist_ok=True)
shutil.copytree(root/'gates',r/'gates',dirs_exist_ok=True)
m=json.loads((r/'manifest.json').read_text());ids={x['id'] for x in m['inputs']}|{j for x in m['models'].values() for j in x['pilot_ids']};cache={}
for jid in ids:
 p=root/'continuations/full'/(jid+'.json');q=r/'continuations/full'/p.name
 if p.exists():
  if not q.exists():shutil.copy2(p,q)
  cache[jid]=hashlib.sha256(q.read_bytes()).hexdigest()
(r/'FULL_CACHE_PROVENANCE.json').write_text(json.dumps(dict(parent=str(root),sha256=cache),indent=2))
launch=r/'SOL_GPU_LAUNCH.json'
if launch.exists():
 old=json.loads(launch.read_text());cmd=Path('/proc')/str(old['pid'])/'cmdline'
 if cmd.exists() and b'sol_gpu_queue.py' in cmd.read_bytes():print(json.dumps(old));raise SystemExit(0)
 raise RuntimeError('Prior Sol queue stopped; inspect before relaunch')
locks=[]
for name in ['rotation.lock','single27_dispatch.lock','recovery_gpu_queue.lock']:
 p=(r/name).open('a');fcntl.flock(p,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(p)
for p in locks:p.close()
with (r/'logs/sol-queue.log').open('a') as log:
 p=subprocess.Popen(['python3','-u',str(r/'sol_gpu_queue.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
record=dict(pid=p.pid,at=time.time(),workspace=str(r),gpu0_1_excluded=True,script='sol_gpu_queue.py',sha256=hashlib.sha256((r/'sol_gpu_queue.py').read_bytes()).hexdigest());launch.write_text(json.dumps(record,indent=2));print(json.dumps(record))
'''.replace('PARENT',repr(PARENT)).replace('REMOTE',repr(REMOTE))
    result=subprocess.run(SSH+['python3 -c '+shlex.quote(code)],capture_output=True,text=True,check=True,timeout=30)
    write(SOL/'GPU_LAUNCH.json',json.loads(result.stdout))


def collect():
    code='''from pathlib import Path
import tarfile,sys
r=Path(REMOTE)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
 for name in ['continuations','gates','workers','errors','RECOVERY_GPU_STATUS.json','SOL_GPU_LAUNCH.json','FULL_CACHE_PROVENANCE.json']:
  p=r/name
  if p.exists():tar.add(p,arcname=name)
'''.replace('REMOTE',repr(REMOTE))
    result=subprocess.run(SSH+['python3 -c '+shlex.quote(code)],capture_output=True,check=True,timeout=90)
    dest=SOL/'remote/eight_a800';dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as tar:
        for member in tar.getmembers():
            path=(dest/member.name).resolve()
            assert dest.resolve() in path.parents and (member.isfile() or member.isdir())
            if member.isdir():path.mkdir(parents=True,exist_ok=True);continue
            data=tar.extractfile(member).read()
            if path.suffix=='.json':json.loads(data)
            path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.sync.tmp');temp.write_bytes(data);temp.replace(path)
    return dest


def report():
    import analyze_full
    analyze_full.HERE=SOL;analyze_full.main()
    results=json.loads((SOL/'RESULTS.json').read_text());review=json.loads((SOL/'STATUS.json').read_text())
    lines=['# Sol直接编辑与自审：独立版本','',
           '**同一Sol助手编辑并自审，未通过独立checker；不得与MiMo审计通过率混报。**',
           '冻结169个当前失败/待恢复前缀，保留全部原失败；只删原CoT整行，历史final response和问题不变。',
           f"已逐行自审接受{review['reviewed']}/169，待审{review['pending']}；新增MiMo调用0。",'',
           '| 模型 | 固定失败子集 | Sol自审接受 | 可评分配对 | 标签变化/关系 |',
           '|---|---:|---:|---:|---:|']
    for row in results['summaries']:
        c=row['counts'];lines.append(f"| {row['model']} | {row['frozen_contexts']} | {c.get('edit_passed',0)} | {c.get('paired_contexts',0)} | {c.get('changed_relations',0)}/{c.get('paired_relations',0)} |")
    lines+=['','该子集与短文本先审顺序存在选择效应，不能据此宣称完整六模型结论。BF16/greedy/2048/freshKV及原模板不变。原版CLEAN不复用，FULL缓存可按来源SHA复用。',
            '固定前缀的response标签变化，不是在线多轮consistency。候选保留可能留下信息；同助手自审不等于独立验证。']
    (SOL/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    lock=(SOL/'inference_driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare();shutil.copy2(SOL/'STATUS.json',SOL/'SOL_STATUS.json')
    sync(['PLAN.json','manifest.json','SOL_STATUS.json','core.py','infer_full_v3.py','src','sol_gpu_queue.py','cleaned'])
    launch_remote();known={}
    while True:
        try:
            shutil.copy2(SOL/'STATUS.json',SOL/'SOL_STATUS.json')
            files=[*list((SOL/'cleaned').glob('*.json')),SOL/'SOL_STATUS.json'];fresh=[]
            for p in files:
                name=str(p.relative_to(SOL));digest=hashlib.sha256(p.read_bytes()).hexdigest()
                if known.get(name)!=digest:fresh.append(name);known[name]=digest
            if fresh:
                try:sync(fresh)
                except Exception:
                    for name in fresh:known.pop(name,None)
                    raise
            dest=collect();report();gpu=json.loads((dest/'RECOVERY_GPU_STATUS.json').read_text())
            accepted=list((SOL/'cleaned').glob('*.json'));missing=[p.stem for p in accepted
                if not all((dest/'continuations'/a/p.name).exists() for a in ['full','clean']) and not (dest/'errors'/p.name).exists()]
            state('review_and_generation_in_progress',self_reviewed=len(accepted),pending_review=169-len(accepted),missing_generation=missing,gpu=gpu,independent_audit=False)
            if json.loads((SOL/'STATUS.json').read_text())['phase']=='review_complete' and gpu['phase']=='completed' and not missing:
                state('settled_needs_backup_and_resource_check',independent_audit=False);return
        except Exception as exc:state('engineering_error_retrying',error=repr(exc))
        time.sleep(45)


if __name__=='__main__':
    try:main()
    except Exception as exc:state('engineering_error',error=repr(exc));raise
