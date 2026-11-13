"""Read a local snapshot without scheduling new generation or judge calls."""
from pathlib import Path
import json
import subprocess
import tarfile
import time

HERE = Path(__file__).resolve().parent
SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-p','30792','root@127.0.0.1']
SCRIPT = r'''
from pathlib import Path
import io,tarfile,sys
r=Path('/workspace/2026iclr_private_consistency/random_pairwise_selective_cyclic_20261110')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tf:
 for name in ['LAUNCH.json','PREFLIGHT.json','NO_GPU_INTEGRATION_TEST.json','manifest.json','status.json','ORIGINAL_S0_REUSE.json','shared_s0','greedy/results','model_default/results','greedy/terminal_index','model_default/terminal_index','logs/supervisor.log']:
  p=r/name
  if p.exists():tf.add(p,arcname=name)
'''


def main():
    stamp = str(time.time_ns())
    archive = HERE / f'snapshot_{stamp}.tar.gz'
    with archive.open('wb') as f:
        result = subprocess.run(SSH+['python3 -'],input=SCRIPT.encode(),stdout=f,stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    target = HERE / 'snapshots' / stamp
    target.mkdir(parents=True)
    with tarfile.open(archive) as tf:
        tf.extractall(target, filter='data')
    (HERE/'snapshot_latest.json').write_text(json.dumps(dict(path=str(target.resolve()),archive=str(archive.resolve())),indent=2)+'\n')
    status = json.loads((target/'status.json').read_text())
    print(json.dumps(dict(snapshot=str(target.resolve()),phase=status['phase'],current=status['current'],counts=status['counts'],deferred=status['deferred']),ensure_ascii=False))


if __name__ == '__main__':
    main()
