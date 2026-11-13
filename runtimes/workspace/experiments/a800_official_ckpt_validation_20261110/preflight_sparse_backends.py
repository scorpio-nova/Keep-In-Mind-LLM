"""Installed-runtime SM80 backend eligibility, explicitly not model inference."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import traceback

def main():
    root=Path(__file__).resolve().parent
    import torch,vllm
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    result=dict(at=time.time(),pid=os.getpid(),torch=torch.__version__,vllm=vllm.__version__,
                device=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                scope='Installed backend eligibility only. No checkpoint weights loaded or generation tested.',backends=[])
    def save():
        p=root/'SPARSE_BACKEND_PREFLIGHT.json';tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(p)
    cap=DeviceCapability(*result['capability']);save()
    for backend in AttentionBackendEnum:
        if 'MLA' not in backend.name or 'SPARSE' not in backend.name:continue
        if any(x in backend.name for x in ['ROCM','XPU']):continue
        record=dict(name=backend.name,path=backend.get_path())
        try:
            cls=backend.get_class()
            record['sm80_eligible']=cls.supports_compute_capability(cap)
            source=Path(inspect.getfile(cls));record['source_file']=str(source)
            record['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        except Exception as exc:
            record.update(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        result['backends'].append(record);save()
    result['finished_at']=time.time();save()
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
