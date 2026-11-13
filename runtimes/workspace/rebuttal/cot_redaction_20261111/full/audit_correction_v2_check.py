"""One additional correction of all51 original audit failures, reported separately."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import fcntl
import hashlib
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
REC = HERE / 'audit_correction_v2_20261112'
sys.path.insert(0, str(HERE))
import semantic_network_recovery as api
from core import write, sha
from semantic_full import context, validate_check


def run(row, checker, plan):
    jid = row['id']
    output = REC / 'cleaned' / (jid + '.json')
    if output.exists():
        return json.loads(output.read_text())['status']
    if api.STOP.is_set():
        return 'blocked_by_circuit'
    try:
        job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
        assert sha(job) == row['input_sha256']
        value = json.loads((REC / 'candidates' / (jid + '.json')).read_text())
        assert sha(value) == row['candidate_sha256']
        data = dict(context(job), cleaned_cots=[dict(turn=i, text=t.get('thinking'))
                    for i, t in enumerate(value['turns']) if t['role'] == 'assistant'])
        verdict = api.call(jid, 'audit_v2_confirmation', checker, data)
        passed = validate_check(verdict, job)
        value.update(status='passed' if passed else 'audit_failed', semantic_check=verdict,
                     recovery_version=plan['version'], no_further_correction=True,
                     temperature='provider_default_omitted', output_length='provider_default_omitted')
        write(output, value)
        return value['status']
    except api.CircuitOpen:
        return 'blocked_by_circuit'
    except api.UnknownAttempt as exc:
        api.trip(jid, 'audit_v2_confirmation', exc)
        return 'unknown_attempt_needs_review'
    except Exception as exc:
        write(REC / 'errors' / (jid + '.json'), dict(id=jid, error=repr(exc), at=time.time()))
        return 'annotation_error'


def main():
    plan = json.loads((REC / 'PLAN.json').read_text())
    def state(phase, rows):
        write(REC / 'STATUS.json', dict(phase=phase, pid=os.getpid(), at=time.time(), total=51,
              completed=len(rows), rows=rows, counts=dict(Counter(rows.values())), method_version=plan['version']))
    singleton = (REC / 'runner.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        phase = json.loads((HERE / 'network_recovery_20261112/STATUS.json').read_text())['phase']
        driver = HERE / 'network_recovery_20261112/DRIVER_STATUS.json'
        format_path = HERE / 'network_recovery_20261112/FORMAT_STATUS.json'
        format_done = format_path.exists() and json.loads(format_path.read_text())['phase'] == 'completed'
        if phase in ['api_stopped', 'canary_failed']:
            state('blocked_by_priority1', {})
            return
        if phase == 'completed' and format_done and driver.exists() and json.loads(driver.read_text())['phase'] == 'settled_recovery_needs_analysis':
            break
        state('prepared_waiting_network_recovery', {})
        time.sleep(45)
    locks = []
    for name in ['semantic.lock', 'semantic_global.lock', 'semantic_recovery.lock']:
        lock = (HERE / name).open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    api.REC = REC
    api.PLAN = plan
    assert not (REC / 'CIRCUIT.json').exists(), 'Review circuit before resuming'
    assert hashlib.sha256((HERE / 'manifest.json').read_bytes()).hexdigest() == plan['source_manifest_sha256']
    manifest = json.loads((HERE / 'manifest.json').read_text())
    checker = (HERE / 'checker_prompt.txt').read_text()
    assert hashlib.sha256(checker.encode()).hexdigest() == manifest['checker']['prompt_sha256']
    rows = {}
    state('running_independent_confirmation', rows)
    tasks = sorted(plan['tasks'], key=lambda r: len(json.loads((HERE / 'inputs' / (r['id'] + '.json')).read_text())['segments']))
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(run, row, checker, plan): row for row in tasks}
        for future in as_completed(futures):
            row = futures[future]
            rows[row['id']] = future.result()
            state('circuit_draining' if api.STOP.is_set() else 'running_independent_confirmation', rows)
    state('api_stopped' if api.STOP.is_set() else 'audited_needs_generation', rows)
    lines = ['# 原51项审计失败：新增一次定向纠正补充版本', '',
             '原版51项仍计audit_failed；本补充固定全51队列，仅按原最终checker的missed/overdeleted纠正一次，再独立审计，失败不追加编辑。',
             '结果是失败子集上的补充方法诊断，不能替换原版398分母或声称原版全通过。', '',
             str(dict(Counter(rows.values()))), '',
             '审计通过仍需在独立输出目录生成FULL/CLEAN并按原2048预算分析；不得复用原删改版本的CLEAN。']
    (REC / 'REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
