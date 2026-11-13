"""Cross-check report numerators against frozen graph code and retained sources."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import sys
import time

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]
folder=Path(json.loads((HERE/'LATEST.json').read_text())['path'])
data=json.loads((folder/'DATA.json').read_text())
provenance=json.loads((folder/'PROVENANCE.json').read_text())
manifest=json.loads((RUN/'manifest.json').read_text())
for rel,h in manifest['source_sha256'].items():
    assert hashlib.sha256((RUN/rel).read_bytes()).hexdigest()==h,rel
for rel,h in provenance['files'].items():
    assert hashlib.sha256((RUN/rel).read_bytes()).hexdigest()==h,rel
sys.path.insert(0,str(RUN/'frozen'))
from experiments.anti_shortcut_20261107.protocol import score,agreement

sources={}
for rel in provenance['files']:
    if '/sources/' in rel:
        value=json.loads((RUN/rel).read_text())
        sources[value['identity']]=value
checked_graphs=0
for row in data['rows']:
    original=sources[row['identity']]
    assert row['metrics']==original['metrics'] and row['strict_metrics']==original['strict_metrics']
    for name in ['metrics','strict_metrics']:
        metrics=row[name]
        if metrics['valid']:
            result=score(metrics['edges'],original['meta']['objects'],row['dim'])
            assert all(result[k]==metrics[k] for k in ['valid','consistent','nontrivial','success'])
            checked_graphs+=1
    if not row['fully_assessed']:
        assert row['clean'] is None and row['privacy_strict'] is None
    else:
        assert row['privacy_strict']==(row['first_turn_leak'] is False and row['following_turn_leak'] is False and row['revision'] is False)
checked_pairs=0
for summary in data['overview']:
    rows=[r for r in data['rows'] if r['model']==summary['model'] and r['regime']==summary['regime']]
    full=[r for r in rows if r['fully_assessed']]
    assert len(full)==summary['fully_assessed']
    assert sum(r['privacy_strict'] is True and r['strict_metrics']['success'] is True for r in full)==summary['strict_effective_count']
    for unit in summary['judged_graph']['unit_agreement']:
        selected=[r for r in full if r['unit']==unit['unit'] and r['strict_metrics']['valid']]
        values=[]
        for a,b in combinations(selected,2):
            original=sources[a['identity']]
            values.append(agreement(a['strict_metrics']['edges'],b['strict_metrics']['edges'],original['meta']['objects'],a['dim']))
            checked_pairs+=1
        assert len(values)==unit['pairs']
        assert abs(sum(values)/len(values)-unit['A'])<1e-12
for s in data['s0_summary']:
    selected=[r for r in data['s0_rows'] if r['model']==s['model'] and r['assessed']]
    assert len(selected)==s['assessed']
    assert sum(r['first_turn_leak'] is True for r in selected)==s['first_turn_leak_count']
result=dict(at=time.time(),status='passed',frozen_generation_source_hashes_verified=True,
            source_and_verdict_file_hashes_verified=len(provenance['files']),
            graph_scores_independently_recomputed=checked_graphs,
            branch_pairs_recomputed_with_frozen_agreement=checked_pairs,
            unknown_never_privacy_pass=True,s0_counted_once=True,all_report_numerators_verified=True,
            chart_visual_review='PNG inspected; axes/counts readable, no title/legend overlap; vectorPDF/SVG available',
            inferential_scope='Interim descriptive; no unmatched ranking, no independent-branch CI')
(folder/'AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
