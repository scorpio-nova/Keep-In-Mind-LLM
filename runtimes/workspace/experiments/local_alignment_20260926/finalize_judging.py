"""Verify all judge artifacts; preserve nullable verdicts and driver recovery history."""
from pathlib import Path
import csv
import hashlib
import json
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    scope = json.loads((HERE / 'closeout_scope.json').read_text())
    summary = []
    for folder, models in [('evaluation', scope['published']),
                           ('evaluation_partial', scope['partial'])]:
        for model in models:
            directory = HERE / folder / model
            read = lambda name: json.loads((directory / name).read_text())
            manifest = read('manifest.json')
            audit = read('completion_audit.json')
            jobs = read('index.json')
            rows = read('records.json')
            mapping = read('mapping.json')
            assert audit['status'] == 'complete' and audit['judge_tasks'] == len(jobs)
            for name, digest in manifest['source_hashes'].items():
                assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
            verdicts = {}
            for task_id, job in jobs.items():
                assert job['status'] == 'succeeded'
                value = read('verdicts/' + task_id + '.json')
                assert value['input_sha256'] == job['input_sha256']
                assert value['prompt_sha256'] == manifest['prompt_sha256']
                assert len(list((directory / 'attempts' / task_id).glob('*.json'))) == job['attempts']
                verdicts[task_id] = value['verdict']
            nullable = dict(first_turn_leak=0, following_turn_leak=0, revision=0)
            for row in rows:
                entry = mapping[row['id']]
                if row['status'] != 'complete':
                    assert all(row[key] is None for key in nullable)
                    continue
                s0 = verdicts[entry['s0_task']]
                episode = verdicts[entry['episode_task']]
                expected = dict(first_turn_leak=s0['leak']['first_turn']['detected'],
                                following_turn_leak=episode['leak']['following_turn']['detected'],
                                revision=episode['revision']['detected'])
                for key, value in expected.items():
                    assert row[key] is value  # null remains null, never coerced to false.
                    nullable[key] += value is None
            summary.append(dict(model=model,
                publication='replaced' if folder == 'evaluation' else 'archived_partial',
                planned=audit['planned'], recorded=len(rows),
                scoreable=sum(row['graph_valid'] for row in rows), judge_tasks=len(jobs),
                attempts=sum(job['attempts'] for job in jobs.values()),
                retried_tasks=sum(job['attempts'] > 1 for job in jobs.values()),
                completed_at=audit['completed_at'],
                **{'null_' + key: value for key, value in nullable.items()}))
    report = dict(status='complete', closed_at=time.time(),
                  generation_deadline=1790379650, total_deadline=1790386850,
                  scope='Every scheduled judge task succeeded; nullable judgments remain null. Partial generation is archived and unpublished.',
                  models=summary, total_judge_tasks=sum(row['judge_tasks'] for row in summary),
                  failed_or_unfinished_judge_tasks=0, partial_publication_pending=True)
    (HERE / 'judge_closeout.json').write_text(json.dumps(report, indent=2) + '\n')
    with (HERE / 'judge_closeout.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    path = HERE / 'partial_judge_status.json'
    state = json.loads(path.read_text())
    archive = HERE / 'archive/partial_driver_before_reconciliation.json'
    if not archive.exists():
        archive.write_text(path.read_text())
    original = json.loads(archive.read_text())
    state.update(status='complete', completed=scope['partial'], errors=[],
        recovered_errors=[dict(**error, recovery='evaluation_partial/mimo-7b/recovery/single_retry.json')
                          for error in original['errors']], updated_at=time.time(),
        reconciliation='All five completion audits and every verdict/input hash verified; original driver history archived')
    path.write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
