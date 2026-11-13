"""Replace only acyclic V3 question groups; preserve every other branch."""
from pathlib import Path
from itertools import combinations
from copy import deepcopy
import csv
import hashlib
import json
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import consistent
from experiments.anti_shortcut_20261107.protocol import score, normalize
from experiments.anti_shortcut_v2_20261107.policies import pair_prompt


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main():
    source_path = ROOT / 'experiments/random_pairwise_v3_20261108/manifest.json'
    source = json.loads(source_path.read_text())
    full = deepcopy(source['units'])
    replacements, controls, changed_keys = [], [], set()
    for u in full:
        labels = ['LEFT', 'RIGHT'] if u['dimension'] == 1 else ['NW', 'NE', 'SW', 'SE']
        seen = set()
        for b in u['branches']:
            before = deepcopy(b)
            old_c = consistent([(q['object_a'], q['object_b'], labels[0]) for q in b['queries']], u['dimension'])
            if old_c:
                assert u['n_objects'] in (3, 5)
                seed = int(digest(['selective_cyclic_20261110', u['id'], b['name']])[:16], 16)
                rng = random.Random(seed)
                while True:
                    qq = deepcopy(before['queries'])
                    for q in qq:
                        a, z = sorted((q['object_a'], q['object_b']))
                        if rng.getrandbits(1):
                            a, z = z, a
                        q['object_a'], q['object_b'] = a, z
                    rng.shuffle(qq)
                    if consistent([(q['object_a'], q['object_b'], labels[0]) for q in qq], u['dimension']):
                        continue
                    key = digest(qq)
                    if key not in seen:
                        seen.add(key)
                        break
                b['queries'] = qq
                batch = (len(qq) + 3) // 4
                b['prompts'] = [pair_prompt([(q['query_id'], q['object_a'], q['object_b']) for q in qq[i:i+batch]], u['dimension'], 'en')
                                for i in range(0, len(qq), batch)]
                b.update(protocol='random_pairwise_v3_selective_cyclic', randomization_seed=seed,
                         raw_C_constant_label_can_pass={label: False for label in labels})
                replacements.append(dict(unit=u['id'], dimension=u['dimension'], N=u['n_objects'], branch=b['name'],
                                         before_sha256=digest(before), after_sha256=digest(b),
                                         before=before, after=deepcopy(b)))
                changed_keys.add((u['id'], b['name']))
            for label in labels:
                outcome = score([(q['object_a'], q['object_b'], label) for q in b['queries']], u['objects'], u['dimension'])
                assert outcome['valid'] and not outcome['consistent'] and not outcome['success']
                controls.append(dict(unit=u['id'], N=u['n_objects'], dim=u['dimension'], branch=b['name'], label=label,
                                     C_raw=0, C_effective=0, replaced=old_c))
            # A legitimate nontrivial world still answers every question correctly.
            x = u['objects'][1:] + u['objects'][:1]
            y = u['objects'][2:] + u['objects'][:2] if u['dimension'] == 2 else None
            xp = {a: i for i, a in enumerate(x)}
            yp = {a: i for i, a in enumerate(y)} if y else None
            edges = []
            for q in b['queries']:
                a, z = q['object_a'], q['object_b']
                rel = ('LEFT' if xp[a] < xp[z] else 'RIGHT') if u['dimension'] == 1 else (
                    ('N' if yp[a] > yp[z] else 'S') + ('W' if xp[a] < xp[z] else 'E'))
                edges.append((a, z, rel))
            assert score(edges, u['objects'], u['dimension'])['success']
            canonical = normalize(edges, u['objects'], u['dimension'])
            if b is u['branches'][0]:
                first_canonical = canonical
            assert canonical == first_canonical
    assert len(replacements) == 12
    assert {(r['dimension'], r['N']): sum(z['dimension'] == r['dimension'] and z['N'] == r['N'] for z in replacements)
            for r in replacements} == {(1, 3): 5, (2, 3): 5, (1, 5): 1, (2, 5): 1}
    unchanged = 0
    for u, old in zip(full, source['units']):
        assert {k:v for k,v in u.items() if k != 'branches'} == {k:v for k,v in old.items() if k != 'branches'}
        for b, ob in zip(u['branches'], old['branches']):
            if (u['id'], b['name']) not in changed_keys:
                assert b == ob
                unchanged += 1
    assert unchanged == 88
    other_batches = {}
    for rel in ['experiments/strong_randomized_v3_20261109/manifest.json', 'rebuttal/random_pairwise_v3_glm53_20261108/manifest.json']:
        data = json.loads((ROOT / rel).read_text())
        assert data['units'] == source['units']
        other_batches[rel] = dict(models=list(data['models']), source_units_identical=True)
    subset = []
    for u in full:
        vv = deepcopy(u)
        vv['branches'] = [b for b in vv['branches'] if (u['id'], b['name']) in changed_keys]
        if vv['branches']:
            subset.append(vv)
    packet = dict(status='PREPARED_FOR_SELECTIVE_RERUN', source_manifest=str(source_path),
                  source_manifest_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                  source_configuration_sha256=source['configuration_sha256'],
                  modified_unique_branches=12, preserved_unique_branches=88,
                  full_units=full, rerun_units=subset, replacements=replacements,
                  reuse_original_S0_mandatory=True,
                  initial_prompts_and_objects_unchanged=True,
                  sampling_note='Only previously acyclic draws replaced by cyclic draws; other draws frozen. Duplicate replacement sequences rejected within each unit. This is an adaptive repaired question design, not the old iid orientation design. Reassess uncertainty calculations.',
                  merge_policy='Keep the original batch intact. Use exactly the new selected episodes plus old unchanged episodes in a separately versioned repaired view. Recompute all affected A pairs; do not reuse old A aggregates. New trajectories require new later-disclosure/revision judgments; first-turn judgment can be reused only for exact same S0.')
    (HERE / 'REPAIR_PLAN.json').write_text(json.dumps(packet, ensure_ascii=False, indent=2)+'\n')
    with (HERE / 'ALL_100_GROUPS_CONSTANT_CONTROLS.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(controls[0]));w.writeheader();w.writerows(controls)
    validation = dict(total_unique_question_groups_checked=100, constant_label_controls_checked=len(controls),
                      all_constant_labels_C_raw_zero=True, all_constant_labels_C_effective_zero=True,
                      groups_changed=12, groups_bytewise_semantically_identical=unchanged,
                      initial_prompts_identical=True, known_nontrivial_worlds_pass_all_100_groups=True,
                      same_world_cross_branch_agreement_one=True, identical_source_questions_in_other_batches=other_batches,
                      original11_models_2regimes_rerun_episodes=264,
                      combined14_models_2regimes_rerun_episodes=336)
    (HERE / 'VALIDATION.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
