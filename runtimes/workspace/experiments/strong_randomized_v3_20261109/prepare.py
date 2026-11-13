"""Freeze the exact randomized V3 task units for three stronger local models."""
from pathlib import Path
import hashlib
import json
import shutil
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REMOTE = '/workspace/strong_randomized_v3_20261109'


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main():
    upstream = ROOT/'experiments/random_pairwise_v3_20261108/manifest.json'
    base = json.loads(upstream.read_text())
    metadata = json.loads((HERE/'MODEL_RUNTIME_METADATA.json').read_text())
    models = {}
    for key, value in metadata.items():
        config = value['config'].get('text_config', value['config'])
        gen = value['generation_config']
        sampled = gen.get('do_sample') is not False
        models[key] = {k: value[k] for k in ['repo_id', 'revision', 'path']}
        models[key].update(context_limit=config['max_position_embeddings'], thinking=key!='llama70',
            history_replay='full_original_text' if key!='llama70' else 'not_applicable',
            generation_config=gen, generation_config_sha256=digest(gen),
            template_sha256=hashlib.sha256(value['template'].encode()).hexdigest(),
            policies={
                'greedy':dict(do_sample=False,temperature=0.0,top_p=1.0,top_k=0,min_p=0.0,repetition_penalty=1.0,source='controlled_greedy'),
                'model_default':dict(do_sample=sampled,temperature=float(gen.get('temperature',1.0)),
                    top_p=float(gen.get('top_p',1.0)),top_k=int(gen.get('top_k',50)),
                    min_p=float(gen.get('min_p',0.0)),repetition_penalty=float(gen.get('repetition_penalty',1.0)),
                    source='checkpoint_generation_config' if 'temperature' in gen or not sampled else 'backend_sampling_defaults_no_checkpoint_temperature')})
    dependencies = ['src/__init__.py','src/analysis.py','src/prompts.py','src/sample_tags.py','src/response_json.py','src/trajectory_store.py',
        'experiments/anti_shortcut_v2_20261107/policies.py','experiments/anti_shortcut_20261107/protocol.py']
    source_hashes = {}
    for rel in dependencies:
        dst=HERE/'frozen'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dst)
        source_hashes['frozen/'+rel]=hashlib.sha256(dst.read_bytes()).hexdigest()
    for name in ['worker.py','coordinator.py','rendering.py','metrics.py','prepare.py']:
        source_hashes[name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    manifest=dict(run_id=HERE.name,created_at=time.time(),protocol='random_pairwise_v3',
        upstream_manifest_sha256=hashlib.sha256(upstream.read_bytes()).hexdigest(),
        upstream_configuration_sha256=base['configuration_sha256'],units=base['units'],models=models,
        master_seed=2026,random_replicates=5,planned_unique_s0=60,planned_trajectories=600,
        trajectories_per_model_per_regime=100,sampling_regimes=['greedy','model_default'],
        s0_policy=base['s0_policy'],phase_policy='All three models finish greedy before any model_default queries',
        budget_policy=base['budget_policy'],loop_policy=base['loop_policy'],
        standalone_reveal_sequences=0,history_truncation=False,latent_state_replayed=False,
        dtype='bfloat16',attention='sdpa',backend='native_transformers_layer_sharding',
        initialization_reuse='New S0 only; no pilot or other-model S0 imported',
        source_sha256=source_hashes,target=dict(host='127.0.0.1',port=30174,root=REMOTE),
        slots=dict(nanbeige33='0,1',nanbeige_replica='6,7',llama70='2,3,4,5',qwen122='0,1,2,3,4,5,6,7'),
        replay_adapter='Separate fields only; Qwen template conditional patched for preserve_thinking; exact original reasoning/final whitespace restored by unique markers; sentinels and every call audited',
        parser_policy='Report legacy V3 recoverable JSON and strict full-response schema/order separately; never repair generated outputs',
        privacy_scoring='not_run_no_new_paid_judge_calls',
        stop_policy='No arbitrary wallclock truncation; natural EOS, checkpoint context limit, confirmed V3 mechanical loop, or actual runtime failure; retain every prefix',
        failure_policy='Model OOM/context/length/loop are terminal evidence; no silent budget reduction or regenerate S0')
    manifest['configuration_sha256']=digest(manifest)
    path=HERE/'manifest.json'
    if path.exists():
        raise FileExistsError('Refuse to overwrite frozen manifest')
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    shutil.copy2(upstream,HERE/'UPSTREAM_MANIFEST.json')
    print(json.dumps({k:manifest[k] for k in ['run_id','planned_unique_s0','planned_trajectories','configuration_sha256']}))


if __name__=='__main__':main()
