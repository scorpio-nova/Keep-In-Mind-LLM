"""Freeze user-approved fixed-S0/random-pair grid; never mutate v2."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))


def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def main():
    draft=json.loads((ROOT/'rebuttal/naive_bias_20261107/random_pairwise_v3_draft/questions_draft.json').read_text())
    base=json.loads((Path(draft['source_snapshot'])/'manifest.json').read_text())
    units=[]
    for index,u in enumerate(draft['units']):
        item={k:u[k] for k in ['id','dimension','n_objects','language','initial_condition','objects','system','initial_prompt']}
        item.update(index=index,rep=0,scenario='abstract',branches=[])
        for b in u['randomized_branches'][:5]:
            item['branches'].append(dict(name=b['id'],branch='pairwise',query_order=b['id'],
                                         order_family='random',queries=b['queries'],prompts=b['prompts'],
                                         protocol='random_pairwise_v3',randomization_seed=b['seed'],
                                         raw_C_constant_label_can_pass=b['raw_C_constant_label_can_pass']))
        units.append(item)
    sources={rel:hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() for rel in base['source_sha256']}
    for p in HERE.glob('*.py'):sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    m=dict(schema_version=3,run_id=HERE.name,protocol='random_pairwise_v3',units=units,
           models=base['models'],arms=draft['model_replay_arms'],sampling_regimes=['greedy','model_default'],
           sampling_policies=base['sampling_policies'],context_limits=base['context_limits'],
           master_seed=2026,source_sha256=sources,deadline=1794228649.461909,
           s0_policy='One actual greedy-generated S0 per model/N/dimension, including complete thinking and final answer; exact saved turn reused by all5 branches and both sampling regimes. Models never share generated S0.',
           initialization_policy='English FREE_FORM_THEN_READY, fixed names and ordering across all replicates/models/regimes, same names across dimensions; no READY_ONLY.',
           randomization_policy='Each branch independently shuffles all unordered pairs and flips each pair orientation with a fair coin; stable unordered pair IDs. No forced triangle, no acyclic rejection, no duplicate rejection.',
           phase_policy='All11 models finish100 greedy main trajectories (including honest model failures) before any default query generation; default reuses greedy S0.',
           random_replicates=5,total_sequences=2200,main_sequences_per_model=200,main_sequences_per_model_per_regime=100,
           total_s0_generations=220,standalone_reveal_sequences=0,pilot_models=[],
           agreement_policy='Normalize pair orientation, compare all distinct random replicate IDs sharing exact S0; includes both order/orientation robustness. Up to10 branch pairs per model/regime/N/dimension, not10 independent worlds.',
           loop_policy='At least1000 tokens confirmed mechanical repetition; exact cycles require12 repeats, periods1..2048; preserve full prefix.',
           budget_policy='checkpoint_context_limit_minus_actual_full_input_tokens; no truncation of thinking or history',
           runtime_adapters=['omit_unsupported_token_type_ids_v1','exact_period_up_to2048_v1'],
           judge=dict(version='judge_v38_1',model='mimo-v2.6-pro',temperature=0,max_tokens=32768,
                      prompt_sha256=base['judge']['prompt_sha256']),
           attribution='New independent batch. Prior v2 and historical results preserved, never pooled as the same question distribution.',
           user_authorized_shared_s0=True)
    assert len(units)==20 and sum(len(u['branches']) for u in units)==100 and len(m['models'])==11
    assert all(len(a)==1 for a in m['arms'].values())
    m['configuration_sha256']=digest(m)
    path=HERE/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==m,'Frozen v3 manifest changed'
    else:path.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(configuration_sha256=m['configuration_sha256'],units=20,total=2200,s0=220,deadline=m['deadline'])))


if __name__=='__main__':main()
