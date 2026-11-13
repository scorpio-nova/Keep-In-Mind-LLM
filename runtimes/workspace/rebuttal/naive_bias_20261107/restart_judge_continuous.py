from pathlib import Path
import fcntl,json,os,signal,subprocess,sys,time
p=Path('rebuttal/naive_bias_20261107');rt=json.loads((p/'overnight_runtime.json').read_text());old=rt['judge_production_pid']
command=subprocess.run(['ps','-p',str(old),'-o','command='],capture_output=True,text=True).stdout
if 'overnight.py judge' in command:os.kill(old,signal.SIGTERM)
end=time.time()+300
while time.time()<end:
 lock=(p/'v2_judge_v26pro/runner.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_UN);lock.close();break
 except BlockingIOError:lock.close();time.sleep(2)
else:raise RuntimeError('Old judge lock still held after grace; no duplicate launch')
rt=json.loads((p/'overnight_runtime.json').read_text())
r=subprocess.Popen([sys.executable,'-u',str(p/'overnight.py'),'judge','--concurrency','20','--deadline',str(rt['target_report_at'])],stdout=(p/'judge_production_continuous.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
rt.update(judge_previous_production_pid=old,judge_production_pid=r.pid,judge_concurrency=20,judge_scheduler='continuous_refill',judge_rebalance_at=time.time());(p/'overnight_runtime.json').write_text(json.dumps(rt,indent=2)+'\n');print(r.pid,flush=True)
