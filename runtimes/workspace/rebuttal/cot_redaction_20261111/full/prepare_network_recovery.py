"""Freeze a transport-only recovery cohort; never erase an original attempt."""
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent
REC = HERE / 'network_recovery_20261112'
sys.path.insert(0, str(HERE))
from core import write, sha, apply_annotations
from semantic_full import context, validate_check, repair_once


def main():
    assert not (REC / 'PLAN.json').exists(), 'Already frozen; inspect, do not reset'
    REC.mkdir(exist_ok=True)
    snapshot = REC / 'baseline'
    snapshot.mkdir(exist_ok=False)
    for name in ['cleaned', 'initial_edits']:
        shutil.copytree(HERE / name, snapshot / name)
    for name in ['manifest.json', 'RESULTS.json', 'REPORT.md', 'FINAL_REPORT.md',
                 'STATUS.json', 'COVERAGE_AND_FAILURES.json', 'RUN_SETTLEMENT.json']:
        shutil.copy2(HERE / name, snapshot / name)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    tasks = []
    for row in manifest['inputs']:
        jid = row['id']
        prior = json.loads((snapshot / 'cleaned' / (jid + '.json')).read_text())
        if prior['status'] != 'annotation_error':
            continue
        job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
        assert sha(job) == row['input_sha256'] and job['closure']['status'] == 'ok'
        if not (HERE / 'semantic_responses/editor' / (jid + '.json')).exists():
            stage = 'editor'
        elif not (HERE / 'semantic_responses/checker' / (jid + '.json')).exists():
            apply_annotations(job, json.loads((HERE / 'semantic_responses/editor' / (jid + '.json')).read_text())['parsed'])
            stage = 'checker'
        else:
            stage = 'rechecker_reason_confirmation'
            source = HERE / 'rechecker_reason_sources' / (jid + '.json')
            assert source.exists() and validate_check(json.loads(source.read_text())['verdict'], job)
            annotation = json.loads((HERE / 'semantic_responses/editor' / (jid + '.json')).read_text())['parsed']
            check = json.loads((HERE / 'semantic_responses/checker' / (jid + '.json')).read_text())['parsed']
            validate_check(check, job)
            repair_once(job, apply_annotations(job, annotation), check)
        attempts = []
        for req in sorted((HERE / 'requests' / stage / jid).glob('[12].json')):
            errpath = req.with_name(req.stem + '_error.json')
            assert errpath.exists(), f'Unresolved attempt must be inspected: {req}'
            err = json.loads(errpath.read_text())
            assert any(k in str(err) for k in ['SSLEOFError', 'IncompleteRead', 'ConnectTimeout', 'TimeoutError', 'timed out']), err
            attempts.append(dict(request=str(req.relative_to(HERE)), sha256=hashlib.sha256(req.read_bytes()).hexdigest(), error=err))
        assert len(attempts) == 2
        tasks.append(dict(row, resume_stage=stage, segments=len(job['segments']), original_attempts=attempts,
                          baseline_status_sha256=hashlib.sha256((snapshot / 'cleaned' / (jid + '.json')).read_bytes()).hexdigest()))
    assert len(tasks) == 163
    plan = dict(version='transport-recovery-v1', at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                authorization='Human: 可以的，按你说的优先级处理 (2026-11-12, after prioritised recovery proposal)',
                original_manifest_sha256=hashlib.sha256((HERE / 'manifest.json').read_bytes()).hexdigest(),
                cohort_selection='All and only 163 original annotation_error contexts with exhausted transport-failure stage',
                resume_stage_counts=dict(Counter(t['resume_stage'] for t in tasks)), tasks=tasks,
                new_attempt_cap_per_stage=2, prior_attempts_untouched=True,
                cached_successes_reused_by_request_hash=True, prompt_and_edit_policy_unchanged=True,
                max_concurrency=8, rpm_cap=30, request_start_gap_seconds=2.1,
                circuit='First transport/HTTP failure stops all new starts; healthy in-flight results saved. No auto clear.',
                repair='At most original one checker-directed repair and one independent recheck; confirmation-only job has no further edit',
                source_exclusions_and_history_conflicts_not_regenerated=True,
                original_51_audit_failures_not_retried=True,
                maximum_new_requests=970,
                scope='Fixed original-history prefix responses. Online rollout requires a separate frozen protocol.')
    write(REC / 'PLAN.json', plan)
    write(REC / 'STATUS.json', dict(phase='prepared', total=len(tasks), completed=0, rows={}))
    print(json.dumps({k: v for k, v in plan.items() if k != 'tasks'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
