"""Refresh read-only local summaries after syncing the remote task evidence."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for script, output in [('summarize_pilots.py', 'PILOT_SUMMARY.json'),
                       ('audit_nontrivial.py', 'NONTRIVIAL_AUDIT.json')]:
    subprocess.run([sys.executable, str(root/script), '--results', str(root/'remote/results'),
                    '--output', str(root/output)], check=True)
summary = json.loads((root/'PILOT_SUMMARY.json').read_text())
audits = json.loads((root/'NONTRIVIAL_AUDIT.json').read_text())
rows, environments, acquisitions = [], {}, {}
for name, result in summary.items():
    manifest = json.loads((root/'remote/results'/name/'manifest.json').read_text())
    acquisitions[manifest['model']['repo_id']] = manifest['model']
    if result['status'] == 'completed':
        environments[name] = {k: manifest.get(k) for k in ['model', 'sampling', 'packages', 'dtype',
            'attention', 'cuda_visible_devices', 'device_map', 'runner_sha256', 'protocol_sources',
            'gpu_peak_allocated_gib']}
    if not name.endswith('_nonthinking'):
        continue
    rows.append({'model': name, 'status': result['status'], 's0': result['case_attempts'],
        'calls': result['calls'], 'natural_stop': result['finish_reasons'].get('stop', 0),
        'strict_json': result['pairwise_json'], 'schema_and_id_order': result['pairwise_schema_and_order'],
        'planned_branches': 16, 'attempted_branches': result['attempted_branches'],
        'complete_branches': result['complete_branches'],
        'consistent_nontrivial': sum(x.get('nontrivial') is True for x in audits.get(name, [])),
        'given_world_correct_out_of_15': [round(x['relation_accuracy']*15)
             if x['relation_accuracy'] is not None else None for x in result['given_world_controls']],
        'scope': '4 fixed development initializations; no canonical semantic judge'})
for filename, data in [('MODEL_COMPARISON.json', rows), ('COMPLETED_ENVIRONMENTS.json', environments),
                       ('ACQUISITION_SUMMARY.json', acquisitions)]:
    (root/filename).write_text(json.dumps(data, ensure_ascii=False, indent=2))
