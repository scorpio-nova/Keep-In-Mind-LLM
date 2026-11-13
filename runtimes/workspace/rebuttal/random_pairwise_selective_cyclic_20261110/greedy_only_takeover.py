"""Apply the user's greedy-only scope without interrupting an active call."""
from pathlib import Path
import json
import subprocess

HERE = Path(__file__).resolve().parent
SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30792','root@127.0.0.1']


def main():
    supervisor = (HERE/'supervise.py').read_text()
    old = "for regime in manifest['sampling_regimes']:\n            state['phase'] = regime"
    assert supervisor.count(old) == 1
    supervisor = supervisor.replace(old,"for regime in ['greedy']:\n            state['phase'] = regime")
    script = r'''
from pathlib import Path
import hashlib,json,os,signal,subprocess,time
r=Path('/workspace/2026iclr_private_consistency/random_pairwise_selective_cyclic_20261110')
op=r/'operations/v0002_greedy_only';op.mkdir(parents=True,exist_ok=False)
supervisor=SUPERVISOR
(op/'supervise.py').write_text(supervisor)
s=json.loads((r/'status.json').read_text())
pid=s['pid'];command=Path(f'/proc/{pid}/cmdline').read_bytes().decode()
assert str(r/'supervise.py')in command
os.kill(pid,signal.SIGSTOP)
s=json.loads((r/'status.json').read_text())
(op/'PREVIOUS_STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
current=s.get('current')or{}
worker=current.get('worker_pid');server=current.get('server_pid')
if worker and Path(f'/proc/{worker}/cmdline').exists():
 assert str(r/'code/experiments/selective_cyclic_20261110/run.py')in Path(f'/proc/{worker}/cmdline').read_bytes().decode()
if server and Path(f'/proc/{server}/cmdline').exists():
 assert '9781'in Path(f'/proc/{server}/cmdline').read_bytes().decode()
auth=dict(at=time.time(),reason='User requested all plotted models GREEDY selective rerun and figure refresh',
          old_supervisor_pid=pid,adopted_worker=worker,adopted_server=server,
          interrupt_active_worker=False,default_new_requests_authorized=False,
          supervisor_sha256=hashlib.sha256(supervisor.encode()).hexdigest())
(op/'AUTHORIZATION.json').write_text(json.dumps(auth,indent=2)+'\n')
os.kill(pid,signal.SIGKILL)
controller=r"""
from pathlib import Path
import json,os,signal,subprocess,time
r=Path(ROOT_REPR);op=r/'operations/v0002_greedy_only'
auth=json.loads((op/'AUTHORIZATION.json').read_text())
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
 except FileNotFoundError:return False
worker=auth['adopted_worker'];server=auth['adopted_server']
while worker and alive(worker):
 (op/'DRAIN_STATUS.json').write_text(json.dumps(dict(at=time.time(),phase='letting_original_worker_finish',worker=worker)))
 time.sleep(10)
if server and alive(server):
 command=Path(f'/proc/{server}/cmdline').read_bytes().decode();assert '9781'in command
 os.killpg(server,signal.SIGTERM)
 end=time.time()+45
 while alive(server)and time.time()<end:time.sleep(1)
 if alive(server):os.killpg(server,signal.SIGKILL)
time.sleep(8)
cmd=['python3','-u',str(op/'supervise.py'),'--run',str(r),'--repo',str(r.parent/'llm-private-consistency')]
p=subprocess.Popen(cmd,cwd=r/'code',env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdout=(op/'supervisor.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
(op/'GREEDY_ONLY_LAUNCH.json').write_text(json.dumps(dict(pid=p.pid,at=time.time(),command=cmd),indent=2)+'\n')
""".replace('ROOT_REPR',repr(str(r)))
(op/'drain_and_start.py').write_text(controller)
p=subprocess.Popen(['python3','-u',str(op/'drain_and_start.py')],cwd=r,stdout=(op/'controller.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
(op/'CONTROLLER.json').write_text(json.dumps(dict(pid=p.pid,at=time.time()),indent=2)+'\n')
print(json.dumps(dict(operation=str(op),controller_pid=p.pid,adopted_current=current)))
'''.replace('SUPERVISOR',repr(supervisor))
    result = subprocess.run(SSH+['python3 -'],input=script,text=True,capture_output=True)
    (HERE/'greedy_only_takeover.stdout').write_text(result.stdout)
    (HERE/'greedy_only_takeover.stderr').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    print(result.stdout)


if __name__ == '__main__':
    main()
