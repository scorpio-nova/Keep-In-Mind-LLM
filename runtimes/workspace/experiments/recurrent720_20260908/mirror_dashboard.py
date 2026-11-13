#!/usr/bin/env python3
"""Mirror aggregate experiment results to the user's dashboard; no CoT export or judge calls."""
from pathlib import Path
import argparse
import fcntl
import json
import io
import os
import shlex
import subprocess
import tarfile
import time
import sys
ROOT=Path(__file__).resolve().parent
VISUALIZATION=ROOT.parents[1]/'visualization'
sys.path.insert(0,str(ROOT.parents[1]))
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
     '-o','UserKnownHostsFile='+str(ROOT/'operations'/'gpu-known-hosts'),'-p','30185']
HOST='root@127.0.0.1'
REMOTE='/workspace/2026iclr_private_consistency/llm-private-consistency/experiments/recurrent720_20260908'

def atomic(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)
def render_local():
 from scripts.build_visualization import build
 build()
 return json.loads((ROOT/'dashboard_data.json').read_text())

def sync():
 names=['dashboard_data.json','manifest.json','supervisor.json']
 command='cd '+shlex.quote(REMOTE)+' && tar -czf - '+' '.join(names)
 archive=subprocess.check_output(SSH+[HOST,command],timeout=180)
 with tarfile.open(fileobj=io.BytesIO(archive),mode='r:gz') as bundle:
  for name in names:
   value=json.loads(bundle.extractfile(name).read())
   atomic(ROOT/name,value)
 data=json.loads((ROOT/'dashboard_data.json').read_text())
 for row in data['records']:
  if row.get('transcript'):
   row['remote_transcript']=REMOTE+'/'+row.pop('transcript')
 data.pop('acknowledgement_recheck',None)
 for row in data['records']:
  row.pop('s0_ready_compliant_strict',None)
 atomic(ROOT/'dashboard_data.json',data)
 data=render_local()
 supervisor=data.get('supervisor') or json.loads((ROOT/'supervisor.json').read_text())
 state={'status':supervisor.get('status'),'synced_at':time.time(),'pid':os.getpid(),'scope':'aggregate metrics and answer previews only; no full transcripts or CoT'}
 atomic(ROOT/'mirror_status.json',state);print(json.dumps(state),flush=True)
 return state['status']=='complete'
def main():
 global SSH, HOST
 p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--ssh-host');p.add_argument('--local-only',action='store_true');args=p.parse_args()
 if args.local_only:
  render_local();return
 if args.ssh_host:
  SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes']
  HOST=args.ssh_host
 handle=(ROOT/'.mirror.lock').open('a')
 try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:
  print('A dashboard mirror is already running.',flush=True);return
 while True:
  try:
   done=sync()
   if done or args.once:break
  except Exception as exc:
   atomic(ROOT/'mirror_status.json',{'status':'retrying_connection','updated_at':time.time(),'error':str(exc)[:300],'pid':os.getpid()})
   print(type(exc).__name__+': '+str(exc)[:200],flush=True)
   if args.once:raise
  time.sleep(60)
if __name__=='__main__':main()
