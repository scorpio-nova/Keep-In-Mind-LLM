"""Reconstruct orders only for complete acyclic pilot branches; no model calls."""
import argparse
import json
from pathlib import Path


def axis_order(edges, nodes, axis):
    adjacent = {n: set() for n in nodes}
    for a, b, label in edges:
        if axis == 'x':
            low, high = (a, b) if label in {'LEFT', 'NW', 'SW'} else (b, a)
        else:
            low, high = (b, a) if label in {'NW', 'NE'} else (a, b)
        adjacent[low].add(high)
    indegree = {n: 0 for n in nodes}
    for successors in adjacent.values():
        for n in successors:
            indegree[n] += 1
    order = []
    while len(order) < len(nodes):
        available = [n for n in nodes if indegree[n] == 0 and n not in order]
        assert len(available) == 1, 'Complete DAG must uniquely determine an order'
        n = available[0]
        order.append(n)
        for other in adjacent[n]:
            indegree[other] -= 1
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    audits = {}
    for directory in sorted(args.results.iterdir()):
        summary = directory/'summary.json'
        if not summary.exists():
            continue
        rows = []
        for case in json.loads(summary.read_text()):
            nodes = case['objects']
            alphabet = sorted(nodes)
            forbidden = [alphabet, alphabet[::-1]]
            for branch_name, branch in case.get('branches', {}).items():
                row = {'case': case['case_id'], 'branch': branch_name,
                       'complete_valid': branch['complete_valid'], 'consistent': branch.get('consistent')}
                if branch['complete_valid'] and branch.get('consistent'):
                    x = axis_order(branch['edges'], nodes, 'x')
                    y = axis_order(branch['edges'], nodes, 'y') if case['dim'] == 2 else None
                    row.update(x_order=x, y_order=y, nontrivial=x not in forbidden and
                               (y is None or (y not in forbidden and x != y and x != y[::-1])))
                rows.append(row)
        audits[directory.name] = rows
    args.output.write_text(json.dumps(audits, ensure_ascii=False, indent=2))
    for name, rows in audits.items():
        print(name, 'consistent', sum(r.get('consistent') is True for r in rows),
              'nontrivial_consistent', sum(r.get('nontrivial') is True for r in rows))


if __name__ == '__main__':
    main()
