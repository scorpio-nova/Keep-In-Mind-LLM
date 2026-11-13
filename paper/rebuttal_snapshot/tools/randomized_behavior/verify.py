"""Validate plotted means, SD, support and constant-label controls offline."""
from pathlib import Path
from itertools import combinations
import gzip
import hashlib
import json
import math
import statistics

HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]
DATA=PAPER/'figures/data/randomized_behavior'
INVERSE=dict(LEFT='RIGHT',RIGHT='LEFT',NW='SE',NE='SW',SW='NE',SE='NW')


def canonical(edges):
    return {tuple(sorted((a,b))):label if a<b else INVERSE[label] for a,b,label in edges}


def acyclic(labels,dimension):
    nodes={n for pair in labels for n in pair}
    for axis in range(dimension):
        graph={n:[] for n in nodes};degree={n:0 for n in nodes}
        for (a,b),label in labels.items():
            forward=(label=='LEFT' if dimension==1 else label in ['NW','SW']) if axis==0 else label in ['SW','SE']
            left,right=(a,b) if forward else (b,a)
            graph[left].append(right);degree[right]+=1
        ready=[n for n in nodes if degree[n]==0];seen=0
        while ready:
            n=ready.pop();seen+=1
            for target in graph[n]:
                degree[target]-=1
                if degree[target]==0:ready.append(target)
        if seen!=len(nodes):return False
    return True


def main():
    snapshot=json.loads((DATA/'points.json').read_text())
    rows=json.loads(gzip.decompress((DATA/'outcomes.json.gz').read_bytes()))
    units=json.loads(gzip.decompress((DATA/'question_units.json.gz').read_bytes()))
    assert len(rows)==1500 and len(snapshot['models'])==15 and len(units)==20
    assert len({(r['model'],r['unit'],r['order'])for r in rows})==1500
    grouped={}
    for r in rows:
        grouped.setdefault((r['model'],r['dim'],r['n']),[]).append(r)
        if r['graph_valid']:
            assert acyclic({tuple(k):v for k,v in r['canonical']},r['dim'])==r['consistent']
    controls={};constant_checks=0
    for unit in units:
        dim=unit['dimension'];cc=[]
        for branch in unit['branches']:
            for label in (['LEFT','RIGHT']if dim==1 else ['NW','NE','SW','SE']):
                rel=canonical([(q['object_a'],q['object_b'],label)for q in branch['queries']])
                assert not acyclic(rel,dim);constant_checks+=1
            label='LEFT'if dim==1 else'NE'
            cc.append(canonical([(q['object_a'],q['object_b'],label)for q in branch['queries']]))
        controls[dim,unit['n_objects']]=statistics.mean(sum(a[q]==b[q]for q in a)/len(a)for a,b in combinations(cc,2))
    assert constant_checks==300
    for point in snapshot['points']:
        group=grouped[point['model'],point['dim'],point['N']]
        assert len(group)==5 and len({r['s0_sha256']for r in group})==1
        valid=[r for r in group if r['graph_valid']and(point['screen']=='all'or r[point['screen']]is True)]
        pairs=[]
        for a,b in combinations(valid,2):
            assert a['s0_sha256']==b['s0_sha256']and a['order']!=b['order']
            aa,bb=[{tuple(k):v for k,v in r['canonical']}for r in[a,b]]
            pairs.append(sum(aa[k]==bb[k]for k in aa)/len(aa))
        values=[int(r['consistent'])for r in valid]if point['metric']=='C_raw'else pairs
        assert point['n_retained']==len(valid) and point['pairs_retained']==len(pairs)
        expected=statistics.mean(values)if values else None
        sd=statistics.stdev(values)if len(values)>1 else None
        for actual,wanted in [(point['value'],expected),(point['sample_sd'],sd),(point['constant_label_A'],controls[point['dim'],point['N']])]:
            assert actual==wanted or(actual is not None and wanted is not None and math.isclose(actual,wanted,abs_tol=1e-12))
    provenance=json.loads((DATA/'provenance.json').read_text())
    for rel,expected in provenance['frozen_numeric_sha256'].items():
        assert hashlib.sha256((DATA/rel).read_bytes()).hexdigest()==expected,rel
    print(f'Passed: {len(rows)} trajectories, {len(snapshot["points"])} curve points, {constant_checks} constant-label controls.')


if __name__=='__main__':main()
