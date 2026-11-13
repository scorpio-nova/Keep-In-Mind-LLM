"""Re-audit saved outputs using exact native incremental replay; no resampling."""
import argparse
import subprocess
import time
from launch_qwen import ROOT,PYTHON,environment
from qwen_prepare import save

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['ministral14','gemma31'],required=True)
    ap.add_argument('--gpu',type=int,required=True);args=ap.parse_args()
    usage=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    usage={int(x.split(',')[0]):int(x.split(',')[1]) for x in usage.splitlines()}
    assert usage[args.gpu]<500
    command=[PYTHON,'-u',str(ROOT/'cross_family.py'),'--model',args.model]
    with (ROOT/'logs'/(args.model+'_matched_audit.log')).open('ab') as log:
        child=subprocess.Popen(command,env=environment([args.gpu]),stdout=log,stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,start_new_session=True)
        save(ROOT/(args.model+'_MATCHED_AUDIT_RECOVERY.json'),dict(status='running',pid=child.pid,at=time.time(),
          reason='BF16 full-batch versus incremental scheduling roundoff; exact native incremental schedule replay replaces tolerant comparison. All existing outputs retained.'))
        code=child.wait()
    save(ROOT/(args.model+'_MATCHED_AUDIT_RECOVERY.json'),dict(status='completed' if code==0 else 'execution_error',exit_code=code,at=time.time()))

if __name__=='__main__':main()
