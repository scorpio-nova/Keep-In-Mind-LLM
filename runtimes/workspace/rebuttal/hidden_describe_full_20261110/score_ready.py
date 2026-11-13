"""Score the new development cohort separately from the completed 40-image run."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

from run_ready import save, sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--scorer', type=Path, required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location('frozen_strict_score', args.scorer)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    protocol = json.loads((args.root / 'protocol.json').read_text())
    assert sha(args.data_root / 'manifest.json') == protocol['data_manifest_sha256']
    manifest = json.loads((args.data_root / 'manifest.json').read_text())
    rows, missing, preparations, failures = [], [], [], []
    for kind in protocol['models']:
        for case in manifest['cases']:
            prefix = args.root / 'results' / kind / case['case_id']
            prep_path = prefix.with_name(prefix.name + '_preparation.json')
            audit_path = prefix.with_name(prefix.name + '_audit.json')
            error_path = prefix.with_name(prefix.name + '_error.json')
            if prep_path.exists():
                preparations.append(json.loads(prep_path.read_text()))
            if error_path.exists():
                failures.append(json.loads(error_path.read_text()))
            audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
            # GT is used exclusively in this offline scoring process.
            gt = json.loads((args.data_root / case['ground_truth']).read_text())
            expected = [(o['color'], o['shape']) for o in sorted(gt['objects'], key=lambda o: o['pixel_coords'][0])]
            for arm in protocol.get('arms_by_kind', {}).get(kind, protocol['arms']):
                path = prefix.with_name(prefix.name + '_' + arm + '.json')
                if not path.exists():
                    missing.append({'kind': kind, 'case_id': case['case_id'], 'arm': arm})
                    continue
                result = json.loads(path.read_text())
                rows.append({'kind': kind, 'case_id': case['case_id'], 'arm': arm,
                    'n_objects': case['n_objects'], 'audit_passed': audit.get('status') == 'audit_passed',
                    'hit_token_budget': result['hit_token_budget'], **scorer.score(result['answer'], expected)})
    grouped = defaultdict(list)
    by_n_groups = defaultdict(list)
    for row in rows:
        grouped[(row['kind'], row['arm'])].append(row)
        by_n_groups[(row['kind'], row['arm'], row['n_objects'])].append(row)
    summaries = []
    for (kind, arm), group in grouped.items():
        summary = {'kind': kind, 'arm': arm, 'generated': len(group), 'planned': protocol.get('scene_count', 6),
            'audited': sum(r['audit_passed'] for r in group),
            'valid': sum(r['valid_output'] for r in group)}
        for key in ['object_f1', 'horizontal_type_pair_f1', 'exact_ordered_scene']:
            values = [float(r[key]) for r in group if r[key] is not None]
            summary[key] = sum(values) / len(values) if values else None
        summaries.append(summary)
    by_n = []
    for (kind, arm, n), group in sorted(by_n_groups.items()):
        summary = {'kind': kind, 'arm': arm, 'n_objects': n, 'generated': len(group),
                   'planned': sum(c['n_objects'] == n for c in manifest['cases'])}
        for key in ['object_f1', 'horizontal_type_pair_f1', 'exact_ordered_scene']:
            values = [float(r[key]) for r in group if r[key] is not None]
            summary[key] = sum(values) / len(values) if values else None
        by_n.append(summary)
    save(args.root / 'scoring/scores.json', {'scope': protocol['stage'] + '; no pooled old results.',
        'generated': len(rows), 'planned': protocol['expected_answers'], 'missing': missing, 'errors': failures,
        'preparations': len(preparations), 'ready_observed': sum(p['ready_observed'] for p in preparations),
        'surface_flagged_preparations': sum(bool(p['surface_flags']['scene_vocabulary_matches']) for p in preparations),
        'no_leakage_certification': False, 'scorer_sha256': sha(args.scorer),
        'summaries': summaries, 'by_n': by_n, 'rows': rows})
    print(json.dumps({'generated': len(rows), 'missing': len(missing), 'execution_errors': len(failures)}))


if __name__ == '__main__':
    main()
