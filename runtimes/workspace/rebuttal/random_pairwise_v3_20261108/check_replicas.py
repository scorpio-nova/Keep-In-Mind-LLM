"""Read-only evidence for supplemental workers on otherwise idle GPU cards."""
from pathlib import Path
import json
import subprocess

HERE=Path(__file__).resolve().parent
SCRIPT=r'''
from pathlib import Path
import json,hashlib,time,subprocess
r=Path('/workspace/2026iclr_private_consistency/random_pairwise_v3_20261108')
e=r/'operational_amendments/idle_gpu_replicas_20261108_1430';m=json.loads((r/'manifest.json').read_text())
deployment=json.loads((e/'DEPLOYMENT.json').read_text());status=json.loads((e/'status.json').read_text())
source_ok=hashlib.sha256((e/'greedy_idle_gpu_replicas.py').read_bytes()).hexdigest()==deployment['source_sha256']
out=dict(at=time.time(),deployment=deployment,status=status,source_verified=source_ok,workers=[],gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader'],text=True))
for slot in status['slots']:
 for w in slot['workers']:
  item=dict(model=slot['model'],gpu=slot['gpu'],worker=w['name'],pid=w['pid'],alive=Path('/proc/'+str(w['pid'])).exists())
  p=r/'greedy/live_prefixes'/(w['name']+'.json')
  if p.exists():
   d=json.loads(p.read_text());item.update(tokens=len(d.get('generated_token_ids',[])),age_seconds=time.time()-d['updated_at'],input_tokens=d['input_tokens'],max_new_tokens=d['max_new_tokens'],stage=d['stage'],full_budget_valid=d['input_tokens']+d['max_new_tokens']==m['context_limits'][slot['model']])
  p=r/'logs'/(w['name']+'.log')
  if p.exists():item['log_tail']=p.read_text(errors='replace')[-1000:]
  out['workers'].append(item)
print(json.dumps(out))
'''

if __name__=='__main__':
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30043','root@127.0.0.1','python3 -'],input=SCRIPT,text=True,capture_output=True,timeout=60)
    if p.returncode:raise RuntimeError(p.stderr[-700:])
    d=json.loads(p.stdout);(HERE/'replicas_health_latest.json').write_text(json.dumps(d,indent=2));print(json.dumps(d))
