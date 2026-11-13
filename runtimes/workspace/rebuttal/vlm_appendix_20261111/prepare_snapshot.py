"""Freeze existing VLM scores for the manuscript; never call inference APIs."""
from pathlib import Path
import gzip
import hashlib
import importlib.util
import json
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'paper/overleaf/figures/data/vlm'
OUT.mkdir(parents=True, exist_ok=True)
sources = {}

def read(relative):
    path = ROOT / relative
    sources[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())

api_root = 'rebuttal/ir3d_n40_20261108'
manifest = read(api_root + '/manifest.json')
api = read(api_root + '/spatial_scoring_v1_20261108/scores.json')
old_intersection = read(api_root + '/intersection_analysis_20261110/analysis.json')
arms = ['G2_note', 'G3_image', 'G4_image_note']
snapshot = dict(version=1, scenes=manifest['cases'], api={}, state={}, sources=sources)
for rid, run in api['runs'].items():
    settings = {}
    for path in (ROOT / api_root / 'runs' / run['source_run'] / 'requests').glob('*.json'):
        request = json.loads(path.read_text())
        settings.setdefault(request['stage'], set()).add(json.dumps(request['settings'], sort_keys=True))
    rows = [{k:r.get(k) for k in ['case_id','arm','n_gt_objects','state','relation_f1',
            'left_right_f1','front_behind_f1','object_f1','position_mean_pixels']}
            for r in run['results']]
    assert len(rows) == 120 and len({(r['case_id'],r['arm']) for r in rows}) == 120
    valid = [{r['case_id'] for r in rows if r['arm']==a and r['state']=='scored'} for a in arms]
    common = sorted(set.intersection(*valid))
    assert common == old_intersection['by_model'][rid]['case_ids']
    for a in arms:
        values = [r['relation_f1'] for r in rows if r['case_id'] in common and r['arm']==a]
        assert abs(sum(values)/len(values)-old_intersection['by_model'][rid]['summaries'][a]['relation_f1']) < 1e-10
    snapshot['api'][rid] = dict(rows=rows, common=common,
        settings={k:[json.loads(v) for v in sorted(vs)] for k,vs in settings.items()})

scorer_path = ROOT / 'rebuttal/hidden_full_20261109/score_full.py'
sources[str(scorer_path.relative_to(ROOT))] = hashlib.sha256(scorer_path.read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location('frozen_vlm_scorer', scorer_path)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
verified_raw_answers = 0
for name, folder, expected in [('prefill','hidden_full_20261109',680),
        ('process','hidden_ready_full_20261110',480),('description','hidden_describe_full_20261110',680)]:
    base = 'rebuttal/' + folder
    data = read(base + '/scoring/scores.json')
    protocol = read(base + '/protocol.json')
    audit = read(base + '/FINAL_AUDIT.json')
    dm = read(base + '/data/manifest.json')
    assert audit['status']=='passed' and len(data['rows'])==expected
    assert not data['missing'] and not data.get('errors', data.get('execution_errors'))
    assert {(c['case_id'],c['image_sha256']) for c in dm['cases']} == {(c['case_id'],c['image_sha256']) for c in manifest['cases']}
    assert Counter(c['n_objects'] for c in dm['cases']) == {n:5 for n in range(3,11)}
    gt = {}
    for case in dm['cases']:
        raw = read(base + '/data/' + case['ground_truth'])
        gt[case['case_id']] = [(o['color'],o['shape']) for o in sorted(raw['objects'],key=lambda o:o['pixel_coords'][0])]
    data['rows']=[row for row in data['rows'] if row['kind']!='cvrr8']
    protocol['models'].pop('cvrr8', None)
    for key in list(protocol):
        if key.startswith('cvrr'):protocol.pop(key)
    if 'arms_by_kind' in protocol:protocol['arms_by_kind'].pop('cvrr8', None)
    if 'expected_answers' in protocol:protocol['expected_answers']=len(data['rows'])
    if 'expected_preparations' in protocol:protocol['expected_preparations']=80
    if 'limitations' in protocol:protocol['limitations']=[x for x in protocol['limitations'] if 'CVRR' not in x]
    for row in data['rows']:
        raw = read(base + '/results/' + row['kind'] + '/' + row['case_id'] + '_' + row['arm'] + '.json')
        independent = scorer.score(raw['answer'],gt[row['case_id']])
        for k in ['object_f1','horizontal_type_pair_f1','valid_output','exact_ordered_scene']:
            assert independent[k] == row[k], (name,row['case_id'],row['arm'],k)
        verified_raw_answers += 1
    # Sanitize deployment paths; retain public immutable checkpoint identifiers.
    protocol['models'] = {k:{f:v for f,v in model.items() if f!='path'} for k,model in protocol['models'].items()}
    keep = ['kind','case_id','n_objects','arm','hit_token_budget','valid_output',
        'exact_ordered_scene','object_f1','horizontal_type_pair_f1']
    snapshot['state'][name] = dict(rows=[{k:r[k] for k in keep} for r in data['rows']],protocol=protocol)

assert verified_raw_answers == 1440
snapshot['verification'] = dict(raw_state_answers_rescored=verified_raw_answers,
    api_rows=1080, api_common_sets_match_existing_analysis=True,
    same_40_images_across_studies=True, independent_unit='scene', new_inference_calls=0)
encoded = json.dumps(snapshot,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
(OUT/'scores.json.gz').write_bytes(gzip.compress(encoded,mtime=0))
(ROOT/'rebuttal/vlm_appendix_20261111/SNAPSHOT_AUDIT.json').write_text(json.dumps(snapshot['verification'],indent=2)+'\n')
print(json.dumps(snapshot['verification']))
