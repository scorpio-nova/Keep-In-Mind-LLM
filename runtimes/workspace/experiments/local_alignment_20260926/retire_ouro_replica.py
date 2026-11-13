"""Retire one duplicate service at saved checkpoints to honor the fixed deadline."""
import json, os, signal, time, subprocess
from supervise import RUN, OP, read, alive, stop, atomic

state = read(RUN/'scheduler_state.json')
target = [s for s in state['slots'] if s['model']=='ouro-2.6b-thinking' and s['gpus']==[3,5]]
assert len(target)==1, 'Expected exactly the authorized duplicate replica'
slot = target[0]
assert 'supervise.py' in open('/proc/{}/cmdline'.format(state['pid'])).read()
os.kill(state['pid'],signal.SIGTERM)
time.sleep(1)
try:
    # Capture exact registered requests; interruptions are not model outcomes.
    evidence = dict(at=time.time(),reason='Insufficient time for full cohort; retain one TP2 replica and give Phi its first attempt',
                    model_failure=False,slot=slot,workers=[dict(worker=w,
                    progress=read(RUN/'workers'/(w['worker']+'.json'),{}),
                    request=read(RUN/'workers'/(w['worker']+'-request.json'),{})) for w in slot['workers']])
    path=RUN/'deferred/ouro-2.6b-thinking';path.mkdir(parents=True,exist_ok=True)
    evidence_path=path/('replica_interruption-'+str(int(time.time()))+'.json')
    atomic(evidence_path,evidence)
    for w in slot['workers']:stop(w['pid'])
    deadline=time.monotonic()+60
    while any(alive(w['pid']) for w in slot['workers']) and time.monotonic()<deadline:time.sleep(1)
    assert all(not alive(w['pid']) for w in slot['workers'])
    stop(slot['server_pid'])
    deadline=time.monotonic()+60
    while alive(slot['server_pid']) and time.monotonic()<deadline:time.sleep(1)
    assert not alive(slot['server_pid'])
    override=read(RUN/'priority_override.json',{})
    override.setdefault('max_replicas',{})['ouro-2.6b-thinking']=1
    atomic(RUN/'priority_override.json',override)
    state['slots'].remove(slot)
    state['history'].append(dict(model=slot['model'],gpus=slot['gpus'],event='replica_checkpoint_pause',at=time.time(),evidence=str(evidence_path)))
    atomic(RUN/'scheduler_state.json',state)
    print('Retired duplicate Ouro service; checkpoints retained, no model failures fabricated')
finally:
    p=subprocess.Popen(['/workspace/bin/python','-u',str(OP/'supervise.py')],
                       stdout=(RUN/'logs/supervisor.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    print('scheduler',p.pid)
