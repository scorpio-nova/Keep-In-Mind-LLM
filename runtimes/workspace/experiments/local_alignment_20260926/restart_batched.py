"""Archive throughput pilot and start one immutable batched production configuration."""
from pathlib import Path
import json,os,signal,shutil,time
from supervise import RUN,OP,read,alive,launch_server,atomic
state=read(RUN/'scheduler_state.json');archive=RUN/'pilot_serial';assert not archive.exists()
# Stop only the supervisor and its registered process groups.
pid=state['pid'];assert 'supervise.py' in Path(f'/proc/{pid}/cmdline').read_bytes().decode();os.kill(pid,signal.SIGTERM)
from supervise import stop
for s in state['slots']:
 if s.get('worker_pid'):stop(s['worker_pid'])
 if s.get('server_pid'):stop(s['server_pid'])
time.sleep(10)
for s in state['slots']:
 for pid in [s.get('worker_pid'),s.get('server_pid')]:
  if pid and alive(pid):
   cmd=Path(f'/proc/{pid}/cmdline').read_bytes().decode()
   assert str(OP/'run.py') in cmd or 'vllm.entrypoints.openai.api_server' in cmd
   os.killpg(pid,signal.SIGKILL)
archive.mkdir()
for name in ['manifest.json','results','initializations','checkpoints','units','attempts','workers','locks','scheduler_state.json','progress.json','initial_workers.json']:
 path=RUN/name
 if path.exists():shutil.move(str(path),str(archive/name))
shutil.copyfile(OP/'manifest.json',RUN/'manifest.json');m=read(RUN/'manifest.json')
slots=[]
for model,gpus,port in [('ouro-1.4b-thinking',[0],9300),('ouro-2.6b-thinking',[1,2],9301),('ouro-1.4b',[3],9303),('nemotron-nano-9b',[5],9305),('qwen3-4b-thinking',[4,6],9304)]:slots.append(launch_server(model,gpus,port,m))
slots.append(dict(model='huginn-3.5b',gpus=[7],port=None,server_pid=None,workers=[],started_at=time.time(),restarts=0))
state.update(slots=slots,status='starting_batched_production',history=state['history']+[dict(event='serial_pilot_archived',at=time.time())],configuration_sha256=m['configuration_sha256'])
atomic(RUN/'scheduler_state.json',state);atomic(RUN/'initial_workers.json',[])
import subprocess
p=subprocess.Popen([str(Path('/workspace/bin/python')),'-u',str(OP/'supervise.py')],stdout=(RUN/'logs/supervisor-batched.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,generation_deadline=state['generation_deadline'],configuration=m['configuration_sha256'])))
