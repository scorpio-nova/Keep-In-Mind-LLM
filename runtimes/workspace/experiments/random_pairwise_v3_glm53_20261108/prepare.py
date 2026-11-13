"""Explicit one-model addendum; the approved V3 questions remain byte-identical."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.config import ModelSpec
from scripts.run_inventory_grid import atomic_json,digest

HERE=Path(__file__).resolve().parent
RUN=ROOT/'rebuttal/random_pairwise_v3_glm53_20261108'


def main():
    original=ROOT/'experiments/random_pairwise_v3_20261108/manifest.json'
    m=json.loads(original.read_text());parent=m['configuration_sha256']
    m.pop('configuration_sha256');m['run_id']='random_pairwise_v3_glm53_20261108'
    m['parent_configuration_sha256']=parent;m['parent_manifest_sha256']=hashlib.sha256(original.read_bytes()).hexdigest()
    spec=ModelSpec(id='glm-5.3',provider='zhipu',temperature=0,is_thinking=True,reasoning_channel='text',
                   reasoning_effort='max',max_tokens=131072,backend='zai_official_api',
                   model_revision='provider_alias_glm-5.3_no_immutable_revision_exposed',architecture_group='standard_transformer')
    m.update(models={spec.id:asdict(spec)},arms={spec.id:[True]},context_limits={spec.id:1048576},
             total_sequences=200,total_s0_generations=20,pilot_models=[],
             budget_policy='Official API maximum output 131072; context 1048576; actual usage audited. No guessed input token count.',
             runtime_adapters={'api':'Official Z.ai https://api.z.ai/api/paas/v4; GLM_API_KEY2; max reasoning, preserved thinking'},
             phase_policy='All twelve models greedy first. API default additionally requires original eleven-model GREEDY_BARRIER.json.')
    url='https://docs.z.ai/api-reference/llm/chat-completion'
    m['sampling_policies']={spec.id:{'greedy':dict(temperature=0,do_sample=False,source='controlled_greedy'),
        'model_default':dict(temperature=1.0,top_p=.95,do_sample=True,source=url,
                             request_policy='Omit temperature/top_p/do_sample: provider defaults')}}
    sources=dict(m['source_sha256'])
    for p in list(HERE.glob('*.py'))+[RUN/'pipeline.py',ROOT/'src/config.py',ROOT/'src/runner.py']:
        sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    m['source_sha256']=sources;m['configuration_sha256']=digest(m)
    for p in [HERE/'manifest.json',RUN/'manifest.json']:
        if p.exists():assert json.loads(p.read_text())==m,'Already frozen: version changes before preparing'
        else:atomic_json(p,m)
    note=dict(at=time.time(),authorization='User: 模型加一个sota的智谱模型吧 + z.ai account links',
              added_model=spec.id,added_main_trajectories=200,added_shared_s0=20,total_models=12,
              combined_main_trajectories=2400,combined_shared_s0=240,parent_configuration_sha256=parent,
              configuration_sha256=m['configuration_sha256'],question_set_unchanged=True,
              account_specific_rate_limits='Authenticated management UI unavailable through text tools; start at two concurrent requests and honor HTTP 429 retries; no account limit invented.',
              api_loop_stop='Nonstreaming; no early cutoff without exact generated token evidence. Full output max retained.',
              docs=['https://docs.z.ai/guides/llm/glm-5.3',url],
              pricing_scope='Exactly one authorized additional model, same 200 trajectories and 20 shared S0; bounded infrastructure retries; no extra machines.')
    atomic_json(RUN/'MODEL_ADDITION.json',note)
    print(json.dumps(note))

if __name__=='__main__':main()
