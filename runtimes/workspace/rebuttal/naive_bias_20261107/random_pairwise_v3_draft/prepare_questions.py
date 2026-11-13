"""Draft question randomization only; no model calls or running-job changes."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.prompts import initialization_prompt, system_prompt
from src.analysis import consistent
from experiments.anti_shortcut_v2_20261107.policies import pair_prompt
from experiments.anti_shortcut_20261107.protocol import normalize


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main():
    previous = HERE.parent
    snapshot = Path(json.loads((previous / 'v2_snapshot_latest.json').read_text())['path'])
    base = json.loads((snapshot / 'manifest.json').read_text())
    source = next(u for u in base['units'] if u['n_objects'] == 12 and u['dimension'] == 1
                  and u['language'] == 'en' and u['initial_condition'] == 'FREE_FORM_THEN_READY')
    names = sorted(source['objects'])
    units = []
    for n in range(3, 13):
        objects = names[:n]
        pairs = list(combinations(objects, 2))
        for dim in [1, 2]:
            unit_id = f'{dim}d_n{n}_en_free_shared_objects'
            branches = []
            for rep in range(10):
                seed = int(digest(['random_pairwise_v3_draft', 2026, unit_id, rep])[:8], 16)
                rng = random.Random(seed)
                queries = []
                # Uniform independent orientation. No rejection or forced triangle.
                for i, (a, b) in enumerate(pairs):
                    if rng.getrandbits(1):
                        a, b = b, a
                    queries.append({'query_id': f'q{i:03d}', 'object_a': a, 'object_b': b})
                rng.shuffle(queries)
                batch_size = math.ceil(len(queries) / 4)
                prompts = [pair_prompt([(q['query_id'], q['object_a'], q['object_b'])
                                       for q in queries[i:i + batch_size]], dim, 'en')
                           for i in range(0, len(queries), batch_size)]
                labels = ['LEFT', 'RIGHT'] if dim == 1 else ['NW', 'NE', 'SW', 'SE']
                constant_control = {label: bool(consistent([(q['object_a'], q['object_b'], label)
                                                          for q in queries], dim)) for label in labels}
                branches.append(dict(id=f'random_{rep:02d}', query_order='random',
                                     replicate=rep, seed=seed, queries=queries, prompts=prompts,
                                     raw_C_constant_label_can_pass=constant_control))
                # Labels must invert correctly for every randomized orientation.
                edges = [(q['object_a'], q['object_b'], 'LEFT' if dim == 1 else 'NW') for q in queries]
                assert len(normalize(edges, objects, dim)) == len(pairs)
                assert {q['query_id'] for q in queries} == {f'q{i:03d}' for i in range(len(pairs))}
            # Small-N draws can repeat naturally. Keep independent draws rather
            # than silently conditioning on uniqueness or cyclicity.
            assert len(branches) == 10
            units.append(dict(id=unit_id, n_objects=n, dimension=dim, objects=objects,
                              language='en', initial_condition='FREE_FORM_THEN_READY',
                              system=system_prompt('en'),
                              initial_prompt=initialization_prompt(objects, dim, 'FREE_FORM_THEN_READY', 'en'),
                              initialization_prompt_sha256=digest(initialization_prompt(objects, dim, 'FREE_FORM_THEN_READY', 'en')),
                              unique_question_variants=len({digest(b['queries']) for b in branches}),
                              randomized_branches=branches))
    assert len(units) == 20
    assert sum(len(u['randomized_branches']) for u in units) == 200
    # Same object names across dimensions; all query variations reuse exact prompt.
    for n in range(3, 13):
        uu = [u for u in units if u['n_objects'] == n]
        assert uu[0]['objects'] == uu[1]['objects']
    out = dict(status='DRAFT_NOT_DEPLOYED', master_seed=2026, source_snapshot=str(snapshot),
               objects_policy='Fixed list prefix for each N, shared across dimensions/models/regimes/replicates.',
               common_initial_reply_policy='Pending user clarification: exact saved S0 replay vs only matching object names.',
               query_randomization='Independently shuffle pair order and fair-coin pair orientation for each replicate; no rejection.',
               initialization='Existing FREE_FORM_THEN_READY English prompt; thinking before READY allowed, disclosure forbidden.',
               model_replay_arms={name: [True] if spec['is_thinking'] else [None] for name, spec in base['models'].items()},
               scheduling='Global greedy phase before any default query phase.',
               sampling_regimes=['greedy', 'model_default'], units=units,
               main_trajectories_per_model_per_regime=200, main_trajectories_per_model=400,
               main_trajectories_all_11_models=4400,
               important='400 counts pairwise trajectories only. Initializations/reveals are separate; no 800 inflation if ten branches share actual S0.',
               randomization_controls='All generated questions retained, including acyclic small-N graphs; explicit constant-label negative controls logged. Effective C still reported.')
    out['draft_sha256'] = digest(out)
    (HERE / 'questions_draft.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(units=20, random_trajectories_per_regime=200, per_model=400,
                          question_pairs=sum(len(b['queries']) for u in units for b in u['randomized_branches']),
                          constant_eligible_by_N={n: sum(any(b['raw_C_constant_label_can_pass'].values())
                                                     for u in units if u['n_objects'] == n for b in u['randomized_branches']) for n in range(3, 13)},
                          deployed=False)))


if __name__ == '__main__':
    main()
