"""Actual host/tokenizer/native nonthinking/history/CUDA preflight; no formal generation."""
from pathlib import Path
import hashlib
import json
import socket
import sys
import time
from worker import read, atomic, verify, sha
from rendering import probe, render

ROOT=Path(__file__).resolve().parent


def main():
    m=read(ROOT/'manifest.json');verify(m)
    assert socket.gethostname()==m['target']['hostname']
    assert m['sampling_regimes']==['greedy'] and len(m['units'])==20
    assert sum(len(u['branches']) for u in m['units'])==100
    import torch
    import transformers
    spec=m['models']['qwen122']
    assert hasattr(transformers,'Qwen3_5MoeForConditionalGeneration')
    assert torch.cuda.device_count()==8
    tok=transformers.AutoTokenizer.from_pretrained(spec['path'],local_files_only=True)
    check=probe(tok,'qwen122',False)
    assert check['original_template_sha256']==spec['template_sha256']
    assert check['original_template_sha256']==check['adapted_template_sha256']
    native=tok.apply_chat_template([dict(role='user',content='INIT')],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    assert native.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
    sentinel='  EXACT_NONTHINKING_HISTORY\n\n'
    history=[dict(role='user',content='INIT'),dict(role='assistant',content=sentinel),dict(role='user',content='QUERY')]
    rendered,audit=render(tok,'qwen122',history,False,True)
    assert rendered.count(sentinel)==1
    index=read(Path(spec['path'])/'model.safetensors.index.json')
    shards=sorted(set(index['weight_map'].values()))
    assert len(shards)==39
    weights=[]
    for name in shards:
        path=Path(spec['path'])/name
        assert path.exists() and path.stat().st_size>0
        weights.append(dict(name=name,size_bytes=path.stat().st_size,blob=path.resolve().name))
    hardware=[]
    for i in range(8):
        assert torch.cuda.get_device_capability(i)==(8,0)
        with torch.cuda.device(i):
            x=torch.ones((16,16),device=f'cuda:{i}',dtype=torch.bfloat16)
            assert (x@x).float().cpu()[0,0].item()==16
            del x
            torch.cuda.empty_cache()
        hardware.append(dict(gpu=i,name=torch.cuda.get_device_name(i),sm=list(torch.cuda.get_device_capability(i))))
    atomic(ROOT/'preflight'/'PREFLIGHT.json',dict(passed=True,at=time.time(),hostname=socket.gethostname(),
        torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
        python=sys.executable,hardware=hardware,template=check,history_audit=audit,
        history_exact=True,enable_thinking=False,weights=weights,weight_bytes=sum(x['size_bytes'] for x in weights),
        weights_note='Existing fixed-revision cached blobs, existence and sizes checked; no claim of new full SHA scan',
        question_audit=read(ROOT/'QUESTION_AUDIT.json'),configuration_sha256=m['configuration_sha256']))
    print(json.dumps(dict(passed=True,torch=torch.__version__,transformers=transformers.__version__,shards=len(shards),enable_thinking=False)),flush=True)


if __name__=='__main__':main()
