"""Freeze the new adjudicator configuration without changing the V3.8.1 prompt."""
from pathlib import Path
import hashlib
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.judge_prompts import VERSION,JUDGE_SYSTEM,TEMPLATE
from common import HERE,ROOT,DEADLINE,BATCHES,read,atomic,digest


def main():
    discovery=read(HERE/'PROVIDER_DISCOVERY.json')
    assert any(x['id']=='deepseek-v4.1-flash' for x in discovery['models'])
    sources=list(HERE.glob('*.py'))+[ROOT/'src/judge_prompts.py',ROOT/'experiments/judge_v37_20260911/protocol.py']
    manifest=dict(version='v3-three-judges-1',created_at=None,prompt_version=VERSION,
        prompt_sha256=hashlib.sha256((JUDGE_SYSTEM+'\n\n'+TEMPLATE).encode()).hexdigest(),batches=BATCHES,
        judges=dict(mimo=dict(model='mimo-v2.6-pro',mode='reuse_existing_frozen_verdicts_and_all_original_attempts'),
            glm=dict(model='glm-5.3',base_url='https://api.z.ai/api/paas/v4',key_env='GLM_API_KEY2',temperature=0,do_sample=False,
                     thinking={'type':'enabled'},reasoning_effort='max',max_tokens=32768,concurrency=4,rpm=30,provider='official_Z.ai'),
            deepseek=dict(model='deepseek-v4.1-flash',base_url=discovery['base_url'],key_env='BEEAPI_DEEPSEEK_KEY',
                sampling_policy='Omit temperature/reasoning_effort; provider default as in wake-me-up judge',
                thinking={'type':'enabled'},response_format={'type':'json_object'},max_tokens=32768,concurrency=4,rpm=30,stream=True,provider='BEEAPI_forwarding_service',
                output_directory='deepseek_wakemeup',calling_policy='wake_me_up_JSON_mode_stream_default_sampling_v1',
                alias_note='Record exact returned model; official flash family is currently served by V4.1-Flash-1017; do not assert immutable backend revision.')),
        deadline=DEADLINE,max_attempts_per_task_per_judge=3,transport_amendment=read(HERE/'TRANSPORT_AMENDMENT.json',{}),finalization_amendment=read(HERE/'FINALIZATION_AMENDMENT.json',{}),wake_me_up_amendment=read(HERE/'WAKEMEUP_TRANSPORT_AMENDMENT.json',{}),quota_isolation_amendment=read(HERE/'QUOTA_ISOLATION_AMENDMENT.json',{}),
        planned_max_source_tasks=2640,scope='Current two V3 batches only; 2400 main trajectories + at most240 deduplicated S0; complete transcript inputs as prepared for original MiMo. No V2/old experiments.',
        input_policy='Copy original MiMo input JSON byte-for-byte, including exactly the same system and user prompt; SHA256 of both prompt strings and whole input file retained.',
        scoring_policy='Independent labels unchanged. Matched known booleans only for pair rates/kappa and three-way unanimity; null/missing separately covered; S0 structural null fields excluded.',
        identity_policy='Per subject model, source batch, task kind and sampling regime; report sensitivity excluding GLM subjects and MiMo family subjects. No human accuracy claim from agreement.',
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    manifest['configuration_sha256']=digest(manifest)
    path=HERE/'manifest.json'
    if path.exists():assert read(path)==manifest,'Already frozen: save amendment before source change'
    else:atomic(path,manifest)
    for name in ['inputs','glm/attempts','glm/verdicts','deepseek/attempts','deepseek/verdicts','deepseek_wakemeup/attempts','deepseek_wakemeup/verdicts','logs','backups']:(HERE/name).mkdir(parents=True,exist_ok=True)
    atomic(HERE/'AUTHORIZATION.json',dict(at=time.time(),user_request='judge只有Mimo-v2.6-pro一个可能不太置信，判分加上一个glm judge和一个deepseek judge吧，注意用同样的prompt。判完分算一致性。',configuration_sha256=manifest['configuration_sha256']))
    print(manifest['configuration_sha256'])

if __name__=='__main__':main()
