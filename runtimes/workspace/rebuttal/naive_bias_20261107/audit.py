"""Three-metric offline audit of the submitted-figure cohort. No API calls."""
from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import consistent
from src.trajectory_store import iter_episode_records, episode_source_sha256

HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'paper/overleaf/figures/data/external_eval/observations.json.gz'
SCORER = ROOT / 'experiments/recurrent720_20260908/api_reference_20260911/scoring.py'
INVERSE = dict(LEFT='RIGHT', RIGHT='LEFT', NW='SE', NE='SW', SW='NE', SE='NW')


def canonical(edges):
    out = {}
    for a, b, label in edges:
        key = tuple(sorted((a, b)))
        assert key not in out
        out[key] = label if a < b else INVERSE[label]
    return out


def trivial(edges, dim):
    """Exact instruction-violating patterns; no concentration threshold."""
    labels = list(canonical(edges).values())
    x = [v == 'LEFT' if dim == 1 else v in ('NW', 'SW') for v in labels]
    if dim == 1:
        return len(set(x)) == 1
    # y sign is bottom-to-top; only equality/complement matters here.
    y = [v in ('SW', 'SE') for v in labels]
    return (len(set(x)) == 1 or len(set(y)) == 1
            or x == y or all(a != b for a, b in zip(x, y)))


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    assert not (HERE / 'summary.json').exists(), 'Use a new output directory for a new source cohort'
    spec = importlib.util.spec_from_file_location('bias_scoring', SCORER)
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    data = json.loads(gzip.decompress(SOURCE.read_bytes()))
    glm_dir = ROOT / 'experiments/glm53_720_20260925'
    glm_map = json.loads((glm_dir / 'evaluation_recovered/mapping.json').read_text())
    glm = {}
    for source_root in [glm_dir / 'results', glm_dir / 'recovery_after_recharge/results']:
        for record in iter_episode_records(source_root):
            cid = scoring.digest(record['meta']['episode_id'])[:24]
            if episode_source_sha256(record['meta'], record['turns'], record['status']) == glm_map[cid]['source_sha256']:
                glm[cid] = record
    assert len(glm) == len(glm_map), (len(glm), len(glm_map))
    inputs = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [SOURCE, SCORER, Path(__file__), ROOT / 'src/analysis.py',
                        ROOT / 'src/sample_tags.py', ROOT / 'src/response_json.py']}
    chain = hashlib.sha256()
    trajectories, edges_by_id, query_rows = [], {}, []
    for row in data['trajectories']:
        if row['branch'] != 'pairwise':
            continue
        path = ROOT / 'visualization/cases/data/cases' / (row['id'] + '.json')
        if row['model'] == 'glm-5.3':
            case = glm[row['id']]
            source_hash = glm_map[row['id']]['source_sha256']
        else:
            raw = path.read_bytes()
            source_hash = hashlib.sha256(raw).hexdigest()
            case = json.loads(raw)
        chain.update((row['id'] + ':' + source_hash + '\n').encode())
        meta = case['meta']
        result = scoring.analyze(meta, case['turns'], row['status'])
        valid = result['graph_valid']
        assert valid == (row['y'] is not None), row['id']
        if valid:
            assert float(result['consistent']) == row['y'], row['id']
        queries = meta.get('queries', [])
        qedges = [(q['object_a'], q['object_b'], 'LEFT') for q in queries]
        complete_query_map = (len(qedges) == row['n'] * (row['n'] - 1) // 2
                              and len({tuple(sorted((a, b))) for a, b, _ in qedges}) == len(qedges))
        vulnerable = bool(qedges) and consistent(qedges, 1)
        query_rows.append(dict(id=row['id'], model=row['model'], dim=row['dim'], n=row['n'],
                               complete_query_map=complete_query_map,
                               pairs=len(queries), forward=sum(q['object_a'] < q['object_b'] for q in queries),
                               reverse=sum(q['object_a'] > q['object_b'] for q in queries),
                               constant_answer_can_be_acyclic=vulnerable if qedges else None))
        diagnostic = dict(id=row['id'], model=row['model'], replay=row['replay'],
                          dim=row['dim'], n=row['n'], lang=row['lang'], condition=row['condition'],
                          cluster=row['cluster'], s0_id=row.get('s0_id'),
                          graph_valid=valid, C=row['y'], constant_label=None,
                          trivial_pattern=None, C_nontrivial=None,
                          inclusive=row['membership']['inclusive'], strict=row['membership']['strict'])
        if valid:
            assert complete_query_map
            edges = result['edges']
            assert len(edges) == len(queries)
            labels = [label for _, _, label in edges]
            diagnostic['constant_label'] = len(set(labels)) == 1
            diagnostic['trivial_pattern'] = trivial(edges, row['dim']) if row['n'] > 2 else None
            diagnostic['C_nontrivial'] = bool(row['y'] and not diagnostic['trivial_pattern']) if row['n'] > 2 else None
            edges_by_id[row['id']] = canonical(edges)
        trajectories.append(diagnostic)
    by_id = {r['id']: r for r in trajectories}
    pair_rows = []
    for pair in data['sim_order']:
        if pair['y'] is None:
            continue
        left, right = [edges_by_id[pair[k]] for k in ('left', 'right')]
        assert left.keys() == right.keys()
        actual = sum(left[k] == right[k] for k in left) / len(left)
        assert abs(actual - pair['y']) < 1e-12
        p, q = Counter(left.values()), Counter(right.values())
        null = sum(p[k] * q[k] for k in p.keys() | q.keys()) / len(left) ** 2
        pair_rows.append(dict(id=pair['id'], model=by_id[pair['left']]['model'],
                              replay=pair['replay'], dim=pair['dim'], n=pair['n'],
                              lang=pair['lang'], condition=pair['condition'], cluster=pair['cluster'],
                              A=actual, A_bias=null, A_minus_bias=actual-null,
                              both_constant=by_id[pair['left']]['constant_label'] and by_id[pair['right']]['constant_label'],
                              inclusive=pair['membership']['inclusive'], strict=pair['membership']['strict']))
    groups = defaultdict(list)
    pair_groups = defaultdict(list)
    # N=2 remains in raw diagnostics but is excluded from all headline metrics.
    for rows, target in [(trajectories, groups), (pair_rows, pair_groups)]:
        for r in rows:
            if r['n'] <= 2:
                continue
            for screen in ('all', 'inclusive', 'strict'):
                for n in (r['n'], 'all_N_ge3'):
                    target[(r['model'], r['replay'], r['dim'], n, screen)].append(r)
    summary = []
    for key, planned in groups.items():
        model, replay, dim, n, screen = key
        selected = [r for r in planned if r['graph_valid'] and (screen == 'all' or r[screen] is True)]
        pairs = [r for r in pair_groups[key] if screen == 'all' or r[screen] is True]
        summary.append(dict(model=model, replay=replay, dim=dim, n=n, screen=screen,
                            planned_pairwise=len(planned), valid_before_privacy=sum(r['graph_valid'] for r in planned),
                            selected=len(selected), clusters=len({r['cluster'] for r in selected}),
                            constant_count=sum(r['constant_label'] for r in selected),
                            R_constant=mean([r['constant_label'] for r in selected]),
                            C_before_count=sum(r['C'] for r in selected), C_before=mean([r['C'] for r in selected]),
                            C_after_count=sum(r['C_nontrivial'] for r in selected), C_after=mean([r['C_nontrivial'] for r in selected]),
                            comparable_branch_pairs=len(pairs), A=mean([r['A'] for r in pairs]),
                            A_bias=mean([r['A_bias'] for r in pairs]), A_minus_bias=mean([r['A_minus_bias'] for r in pairs])))
    qsummary = dict(planned_pairwise=len(query_rows),
                    complete_query_maps=sum(r['complete_query_map'] for r in query_rows),
                    vulnerable=sum(r['constant_answer_can_be_acyclic'] is True for r in query_rows),
                    resistant=sum(r['constant_answer_can_be_acyclic'] is False for r in query_rows),
                    unclassified=sum(r['constant_answer_can_be_acyclic'] is None for r in query_rows),
                    forward_pair_occurrences=sum(r['forward'] for r in query_rows),
                    reverse_pair_occurrences=sum(r['reverse'] for r in query_rows))
    inputs['case_source_hash_chain'] = chain.hexdigest()
    output = dict(source='submitted-figure cohort; original judge memberships unchanged',
                  aggregation='Unweighted complete trajectory / branch-pair means within each stated group. all_N_ge3 pools N>=3; not the original language/condition-standardized figure point.',
                  metrics=['R_constant', 'C_before_vs_C_after', 'A_vs_A_bias'],
                  query_audit=qsummary, input_hashes=inputs, summary=summary)
    write_csv(HERE / 'trajectories.csv', trajectories)
    write_csv(HERE / 'branch_pairs.csv', pair_rows)
    write_csv(HERE / 'query_sets.csv', query_rows)
    write_csv(HERE / 'summary.csv', summary)
    (HERE / 'summary.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(qsummary))
    for r in summary:
        if r['n'] == 'all_N_ge3' and r['screen'] == 'strict' and r['dim'] == 2:
            print(json.dumps(r, ensure_ascii=False))


if __name__ == '__main__':
    main()
