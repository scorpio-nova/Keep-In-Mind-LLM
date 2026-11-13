"""Official Z.ai transport. Full request/response evidence, no response selection."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import time
import urllib.request
import urllib.error

from src.runner import Turn
from scripts.run_inventory_grid import atomic_json

ROOT=Path(__file__).resolve().parents[2]
BASE='https://api.z.ai/api/paas/v4'


def credentials():
    values={}
    for line in (ROOT/'.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            key,value=line.split('=',1);values[key.strip()]=value.strip().strip('\"\'')
    return os.environ.get('GLM_API_KEY2') or values['GLM_API_KEY2']


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class RecordedZai:
    def __init__(self,model):self.model=model

    def call(self,messages,system):
        assert self.model.seed is None,'No documented seed support: never record an unsent seed'
        body=dict(model='glm-5.3',messages=[dict(role='system',content=system),*messages],
                  thinking=dict(type='enabled',clear_thinking=False),reasoning_effort='max',
                  max_tokens=131072,stream=False)
        if not self.sampling['do_sample']:body.update(temperature=0,do_sample=False)
        # The default arm omits all sampling overrides, using the documented API defaults.
        body['request_id']=self.request_id
        root=self.prefix_path.parents[1]
        directory=root/'api_evidence'/self.model.id/self.unit_id/self.request_id
        directory.mkdir(parents=True,exist_ok=False)
        atomic_json(directory/'request.json',body)
        started=time.time()
        evidence=dict(pid=os.getpid(),request_id=self.request_id,stage=self.stage,unit_id=self.unit_id,
                      model=self.model.id,regime=self.regime,updated_at=started,started_at=started,
                      max_new_tokens=131072,budget_policy='documented_API_output_max_131072',
                      exact_prompt_tokenization_available=False,request_sha256=digest(body),
                      history_reasoning_messages=sum('reasoning_content' in x for x in messages),
                      evidence_directory=str(directory))
        atomic_json(self.progress_path,evidence);atomic_json(self.prefix_path,evidence)
        request=urllib.request.Request(BASE+'/chat/completions',data=json.dumps(body).encode(),
                                      headers={'Authorization':'Bearer '+credentials(),'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=1800) as response:
                raw=response.read();headers=dict(response.headers);status=response.status
        except urllib.error.HTTPError as exc:
            raw=exc.read();(directory/'http_error_body.json').write_bytes(raw)
            atomic_json(directory/'http_error.json',dict(status=exc.code,at=time.time()))
            if exc.code in (401,402,403):
                raise RuntimeError('Official Z.ai authorization/quota failure HTTP '+str(exc.code)) from exc
            raise
        (directory/'response.json').write_bytes(raw)
        data=json.loads(raw);choice=data['choices'][0];message=choice['message'];usage=data.get('usage',{})
        audit=dict(evidence,finished_at=time.time(),elapsed_seconds=time.time()-started,http_status=status,
                   response_sha256=hashlib.sha256(raw).hexdigest(),response_model=data.get('model'),
                   finish_reason=choice.get('finish_reason'),usage=usage,
                   response_headers={k:v for k,v in headers.items() if k.lower() not in ['set-cookie','authorization']})
        atomic_json(directory/'audit.json',audit)
        input_tokens=usage.get('prompt_tokens')
        if input_tokens is not None and input_tokens+131072>1048576:
            raise RuntimeError('Actual provider input exceeds reserved context; evidence retained')
        payload=dict(data,finish_reason=choice.get('finish_reason'),reasoning_complete=choice.get('finish_reason')=='stop',
                     request_parameters={k:v for k,v in body.items() if k!='messages'},request_sha256=digest(body),
                     response_sha256=audit['response_sha256'],evidence_directory=str(directory),
                     backend='zai_official_api',context_limit=1048576,max_new_tokens=131072,
                     max_new_tokens_policy='documented_API_output_max_131072',
                     exact_prompt_tokenization_available=False,history_reasoning_messages=audit['history_reasoning_messages'],
                     sampling_regime=self.regime,sampling_policy=self.sampling,elapsed_seconds=audit['elapsed_seconds'],
                     model_revision='provider_alias_glm-5.3_no_immutable_revision_exposed',
                     loop_policy='API_nonstreaming_no_unverified_early_stop')
        atomic_json(self.prefix_path,dict(audit,updated_at=time.time(),phase='returned'))
        return Turn(role='assistant',content=message.get('content') or '',thinking=message.get('reasoning_content'),
                    timestamp=time.time(),token_usage=dict(input_tokens=usage.get('prompt_tokens',0),
                    output_tokens=usage.get('completion_tokens',0)),raw_payload=payload)
