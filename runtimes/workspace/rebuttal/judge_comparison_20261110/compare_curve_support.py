"""Read-only comparison of old GPU trajectory screening and C/A support."""
from pathlib import Path
from itertools import combinations
import csv
import importlib.util
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
source = ROOT / 'rebuttal/random_pairwise_v3_20261108/reports/mimo_paper_curves_20261109_v1/build_figures.py'
spec = importlib.util.spec_from_file_location('old_figure_source', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rows, _, _, provenance = module.load_rows()
labels = {}
path = ROOT / 'rebuttal/random_pairwise_v3_gpt_anthropic_20261108/gpt_supplement_20261109_round2/reports/LABELS.csv'
for r in csv.DictReader(path.open()):
    labels.setdefault(r['task'], {})[r['field']] = {
        j: {'True': True, 'False': False}.get(r[j]) for j in ['mimo', 'gpt', 'anthropic']}

def strict(r, judge):
    values = [labels.get(r['s0_task_id'], {}).get('first_turn_leak', {}).get(judge)]
    values += [labels.get(r['task_id'], {}).get(f, {}).get(judge)
               for f in ['following_turn_leak', 'revision']]
    return all(v is False for v in values) if all(type(v) is bool for v in values) else None

def metrics(selected):
    valid = [r for r in selected if r['graph_valid']]
    groups = {}
    for r in valid:
        groups.setdefault((r['model'], r['unit'], r['s0_sha256']), []).append(r)
    pairs = []
    for group in groups.values():
        for a, b in combinations(group, 2):
            assert a['canonical'].keys() == b['canonical'].keys()
            pairs.append(sum(a['canonical'][k] == b['canonical'][k] for k in a['canonical']) / len(a['canonical']))
    return dict(valid=len(valid), C=sum(r['consistent'] for r in valid) / len(valid) if valid else None,
                branch_pairs=len(pairs), A=sum(pairs) / len(pairs) if pairs else None)

output = []
for regime in ['greedy', 'model_default']:
    for dimension in [1, 2]:
        base = [r for r in rows if r['regime'] == regime and r['dim'] == dimension]
        for selection in ['mimo', 'gpt', 'anthropic', 'all_three_strict']:
            selected = [r for r in base if (all(strict(r, j) is True for j in ['mimo', 'gpt', 'anthropic'])
                        if selection == 'all_three_strict' else strict(r, selection) is True)]
            output.append(dict(regime=regime, dimension=dimension, selection=selection, **metrics(selected)))
result = dict(scope='Original eleven GPU models; greedy/default; before selective cyclic repairs',
              aggregation='C pooled over graph-valid trajectories; A pooled over within-model/unit/S0 branch pairs; descriptive only',
              rows=output, source_episodes_verified=provenance['sealed_episode_hashes_verified'])
(HERE / 'CURVE_SUPPORT_RESULTS.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
