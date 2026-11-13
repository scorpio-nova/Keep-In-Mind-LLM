"""Three independent judges share immutable input bytes, never majority-edit labels."""
from pathlib import Path
import hashlib
import json
import os
import threading

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEADLINE=1794228649.461909
BATCHES=['random_pairwise_v3_20261108','random_pairwise_v3_glm53_20261108']
FIELDS=['first_turn_leak','following_turn_leak','revision']


def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def atomic(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
    q.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def credentials():
    values={}
    for line in (ROOT/'.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k,v=line.split('=',1);values[k.strip()]=v.strip().strip('\"\'')
    return values
def verify():
    m=read(HERE/'manifest.json')
    for rel,h in m['source_hashes'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
    return m
def applicable(job):return ['first_turn_leak'] if job['kind']=='s0' else FIELDS
def labels(verdict):
    if not verdict:return {}
    v=verdict['verdict']
    return dict(first_turn_leak=v['leak']['first_turn']['detected'],following_turn_leak=v['leak']['following_turn']['detected'],revision=v['revision']['detected'])
