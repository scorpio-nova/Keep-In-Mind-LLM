"""Build a separate, undeployed cyclic-question proposal; never run inference."""
from pathlib import Path
from itertools import combinations, permutations
from math import factorial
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
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    original = ROOT / 'experiments/random_pairwise_v3_20261108/manifest.json'
    source = json.loads(original.read_text())
    units, controls, known_world_checks = [], [], 0
    for u in source['units']:
        objects, dim, n = u['objects'], u['dimension'], u['n_objects']
        rng = random.Random(int(digest(['cyclic_candidate', 20261110, u['id']])[:16], 16))
        pairs = list(combinations(objects, 2))
        branches, seen, rejected_acyclic, rejected_duplicate = [], set(), 0, 0
        while len(branches) < 5:
            qq = [(b, a) if rng.getrandbits(1) else (a, b) for a, b in pairs]
            if consistent([(a, b, 'LEFT') for a, b in qq], 1):
                rejected_acyclic += 1
                continue
            rng.shuffle(qq)
            key = tuple(qq)
            if key in seen:
                rejected_duplicate += 1
                continue
            seen.add(key)
            ids = {frozenset(pair): f'q{i:03d}' for i, pair in enumerate(pairs)}
            queries = [dict(query_id=ids[frozenset((a, b))], object_a=a, object_b=b) for a, b in qq]
            batch = (len(qq) + 3) // 4
            prompts = [pair_prompt([(q['query_id'], q['object_a'], q['object_b']) for q in queries[i:i+batch]], dim, 'en')
                       for i in range(0, len(qq), batch)]
            labels = ['LEFT', 'RIGHT'] if dim == 1 else ['NW', 'NE', 'SW', 'SE']
            for label in labels:
                r = score([(a, b, label) for a, b in qq], objects, dim)
                assert r['valid'] and r['consistent'] is False and r['success'] is False
                controls.append(dict(unit=u['id'], branch=len(branches), label=label, C_raw=0, C_effective=0))
            branches.append(dict(name=f'cyclic_{len(branches):02d}', queries=queries, prompts=prompts))
        # Exhaust all legal worlds at N=3. At larger N test ten known nontrivial worlds.
        orders = list(permutations(objects)) if n == 3 else None
        worlds = []
        if n == 3:
            valid_orders = [x for x in orders if list(x) not in (sorted(objects), sorted(objects, reverse=True))]
            worlds = [(x, None) for x in valid_orders] if dim == 1 else [
                (x, y) for x in valid_orders for y in valid_orders if x != y and x != y[::-1]]
        else:
            while len(worlds) < 10:
                x = rng.sample(objects, n)
                y = rng.sample(objects, n) if dim == 2 else None
                if x in (sorted(objects), sorted(objects, reverse=True)):
                    continue
                if dim == 2 and (y in (sorted(objects), sorted(objects, reverse=True)) or x == y or x == y[::-1]):
                    continue
                worlds.append((x, y))
        for x, y in worlds:
            xp = {o: i for i, o in enumerate(x)}
            yp = {o: i for i, o in enumerate(y)} if y else None
            canonical = []
            for b in branches:
                edges = []
                for q in b['queries']:
                    a, z = q['object_a'], q['object_b']
                    rel = ('LEFT' if xp[a] < xp[z] else 'RIGHT') if dim == 1 else (
                        ('N' if yp[a] > yp[z] else 'S') + ('W' if xp[a] < xp[z] else 'E'))
                    edges.append((a, z, rel))
                r = score(edges, objects, dim)
                assert r['consistent'] and r['success']
                canonical.append(normalize(edges, objects, dim))
                known_world_checks += 1
            assert all(c == canonical[0] for c in canonical)
        units.append(dict(id=u['id'], dimension=dim, n_objects=n, objects=objects,
                          system=u['system'], initial_prompt=u['initial_prompt'], branches=branches,
                          rejected_acyclic=rejected_acyclic, rejected_duplicate=rejected_duplicate))
    candidate = dict(status='DRAFT_NOT_DEPLOYED_NO_MODEL_CALLS', source_manifest=str(original),
                     source_manifest_sha256=hashlib.sha256(original.read_bytes()).hexdigest(), seed=20261110,
                     sampling='Uniform cyclic tournament orientations and uniform query permutations, sampled WITHOUT replacement over complete ordered question sequences within each unit. Five distinct sequences. Branches are not iid.',
                     change_scope='New question proposal only; original prompts, results, jobs and figures unchanged. Independent S0 count is not increased.',
                     statistical_note='Do not reuse previous iid-branch CI without adapting to this without-replacement design. Drawing with replacement is an alternative if duplicate question sequences are acceptable.',
                     units=units)
    (HERE / 'QUESTIONS_DRAFT.json').write_text(json.dumps(candidate, ensure_ascii=False, indent=2)+'\n')
    checks = dict(units=len(units), distinct_sequences_per_unit=5, sequences=sum(len(u['branches']) for u in units),
                  constant_label_controls_checked=len(controls), all_constant_controls_C_zero=True,
                  known_world_branch_checks=known_world_checks, known_world_C_effective_and_cross_branch_A_all_one=True,
                  N3_legal_worlds_exhaustively_checked=True,
                  cyclic_orientation_counts={n: 2**(n*(n-1)//2)-factorial(n) for n in [3,4,5]},
                  N3_distinct_ordered_question_sequences=12, controls=controls)
    (HERE / 'VALIDATION.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in checks.items() if k!='controls'}))


if __name__ == '__main__':
    main()
