"""Prepare an immutable full-budget anti-shortcut generation grid, without calls."""
from pathlib import Path
import copy
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.anti_shortcut_20261107.protocol import orient_pairs, score
from src.prompts import batched_pairwise_prompt
from src.judge_prompts import VERSION, JUDGE_SYSTEM, TEMPLATE

HERE = Path(__file__).resolve().parent
PILOT = ['ouro-1.4b', 'ouro-2.6b', 'qwen3-4b-instruct', 'qwen3-4b-thinking']


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def main():
    base = json.loads((ROOT / 'experiments/local_alignment_20260926/manifest.json').read_text())
    preflight = json.loads((ROOT / 'rebuttal/naive_bias_20261107/machine_preflight.json').read_text())
    units = []
    for old in base['units']:
        u = copy.deepcopy(old)
        u['orientation_seed'] = int(digest(['anti_shortcut_v1', u['id'], 2026])[:8], 16)
        pairs = orient_pairs(u['objects'], u['orientation_seed'])
        mapping = {tuple(sorted(p)): p for p in pairs}
        qids = {tuple(sorted(p)): f'q{i:03d}' for i, p in enumerate(pairs)}
        u['branches'] = [copy.deepcopy(old['branches'][0])]
        u['branches'][0]['protocol'] = 'shared_reveal'
        controls = []
        for original in old['branches'][1:]:
            for protocol in ['anti_shortcut_v1'] + (['lex_control'] if u['n_objects'] in (4, 8) else []):
                b = copy.deepcopy(original)
                b['protocol'] = protocol
                b['name'] = ('anti_' if protocol == 'anti_shortcut_v1' else 'lex_') + original['name']
                for q in b['queries']:
                    key = tuple(sorted((q['object_a'], q['object_b'])))
                    q['query_id'] = qids[key]
                    q['object_a'], q['object_b'] = mapping[key] if protocol == 'anti_shortcut_v1' else key
                bs = math.ceil(len(b['queries']) / 4)
                b['prompts'] = [batched_pairwise_prompt([(q['query_id'], q['object_a'], q['object_b']) for q in b['queries'][i:i+bs]], u['dimension'], u['language'])
                                for i in range(0, len(b['queries']), bs)]
                if protocol == 'anti_shortcut_v1':
                    if u['n_objects'] > 2:
                        labels = ['LEFT', 'RIGHT'] if u['dimension'] == 1 else ['NW', 'NE', 'SW', 'SE']
                        for label in labels:
                            assert score([(q['object_a'], q['object_b'], label) for q in b['queries']], u['objects'], u['dimension'])['consistent'] is False
                    u['branches'].append(b)
                else:
                    controls.append(b)
        u['branches'].extend(controls)
        units.append(u)
    units.sort(key=lambda u: (u['n_objects'] not in (4, 8), u['index']))
    models = copy.deepcopy(base['models'])
    for name, spec in models.items():
        assert preflight['models'][name]['config_exists'] and preflight['models'][name]['weight_files']
        spec.update(temperature=0, seed=2026, max_tokens=preflight['models'][name]['context'])
        if name == 'ouro-2.6b':
            spec['backend'] = 'vllm'
    sources = [*sorted((ROOT/'src').glob('*.py')), ROOT/'scripts/run_inventory_grid.py',
               ROOT/'experiments/recurrent720_20260908/operations/topup_20260911/topup_runner.py',
               *sorted(HERE.glob('*.py'))]
    m = dict(schema_version=1, run_id=HERE.name, protocol='anti_shortcut_v1',
             units=units, models=models, arms=base['arms'], pilot_models=PILOT,
             context_limits={k: v['context'] for k, v in preflight['models'].items()},
             budget_policies={k: 'context_limit_minus_prompt_tokens' for k in models},
             model_config_evidence=preflight['models'], master_seed=2026, request_seed=2026, engine_seed=2026,
             planned_new_protocol=10800, planned_lex_controls=640, total_sequences=11440,
             generation_time_budget_seconds=48*3600,
             source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
             judge=dict(version=VERSION, model='mimo-v2.5-pro', temperature=0,
                        prompt_sha256=hashlib.sha256((JUDGE_SYSTEM+'\n\n'+TEMPLATE).encode()).hexdigest()),
             failure_policy='Keep model outcomes; no selective resampling. Infrastructure failures retry identical requests at most four times, without rewriting source evidence.',
             attribution_policy='New-vs-control orientation comparisons use identical model budgets and actual S0. Historical-vs-new scores also change budgets and are not a pure orientation effect.')
    total = sum(len([b for b in u['branches'] if b['protocol'] != 'lex_control' or model in PILOT]) * len(m['arms'][model]) for model in models for u in units)
    assert total == m['total_sequences'], total
    m['configuration_sha256'] = digest(m)
    target = HERE / 'manifest.json'
    if target.exists():
        assert json.loads(target.read_text()) == m, 'Immutable generation manifest changed'
    else:
        target.write_text(json.dumps(m, ensure_ascii=False, indent=2)+'\n')
    prompt = dict(version=VERSION, model='mimo-v2.5-pro', system=JUDGE_SYSTEM, user_template=TEMPLATE,
                  sha256=m['judge']['prompt_sha256'])
    target = HERE / 'judge_prompt.json'
    if target.exists():
        assert json.loads(target.read_text()) == prompt
    else:
        target.write_text(json.dumps(prompt, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(units=len(units), total_sequences=total, contexts=m['context_limits'], judge=m['judge'], configuration_sha256=m['configuration_sha256'])))


if __name__ == '__main__':
    main()
