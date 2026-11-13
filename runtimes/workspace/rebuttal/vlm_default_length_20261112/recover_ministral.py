"""One infrastructure recovery; failed before any prompt/generation was run."""
import subprocess
import time
from launch_qwen import ROOT,PYTHON,environment
from qwen_prepare import save

def main():
    free=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    usage={int(x.split(',')[0]):int(x.split(',')[1]) for x in free.splitlines()}
    assert usage[5]<500
    assert not list((ROOT/'results/ministral14').glob('*.json'))
    command=[PYTHON,'-u',str(ROOT/'cross_family.py'),'--model','ministral14']
    with (ROOT/'logs/ministral14_recovery.log').open('ab') as log:
        child=subprocess.Popen(command,env=environment([5]),stdout=log,stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,start_new_session=True)
        save(ROOT/'MINISTRAL_RECOVERY.json',dict(status='running',pid=child.pid,at=time.time(),
            reason='Transformers single-device placement omits hf_device_map; check actual parameter devices instead. No prompt ran in initial attempt.'))
        code=child.wait()
    save(ROOT/'MINISTRAL_RECOVERY.json',dict(status='completed' if code==0 else 'execution_error',
          exit_code=code,at=time.time(),original_failure_preserved=True))

if __name__=='__main__':main()
