"""Recover API failures after recharge without altering original results/judgments."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.glm53_720_20260925 import run_relaxed as generation, evaluate
from scripts.run_inventory_grid import atomic_json, complete_turn
from src.runner import Turn
from src.trajectory_store import iter_episode_records, episode_source_sha256

RECOVERY = HERE/'recovery_after_recharge'
OUTPUT = HERE/'evaluation_recovered'


def state(phase, **extra):
    atomic_json(HERE/'recovery_status.json', dict(phase=phase, pid=os.getpid(), updated_at=time.time(), **extra))


def prepare_recovery():
    if (RECOVERY/'recovery_plan.json').exists():
        return json.loads((RECOVERY/'recovery_plan.json').read_text())
    staging = HERE/'recovery_after_recharge.preparing'
    assert not staging.exists(), 'Inspect interrupted preparation before continuing'
    staging.mkdir()
    original = list(iter_episode_records(HERE/'results', generation.SPEC.id))
    assert len(original) == 1440
    plan = dict(created_at=time.time(), concurrency=4, max_tokens=131072,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                original_statuses=dict(Counter(r['status']['status'] for r in original)),
                preserved_complete={r['episode_id']:generation.source_hash(r) for r in original if r['status']['status']=='complete'},
                recovered_episodes=[r['episode_id'] for r in original if r['status']['status']!='complete'],
                preserved_s0={}, new_s0_units=[])
    shutil.copytree(HERE/'initializations', staging/'initializations')
    for f in (staging/'initializations'/generation.SPEC.id).glob('*.json'):
        init=json.loads(f.read_text())
        if init['status']=='complete':
            plan['preserved_s0'][str(f.relative_to(staging))]=hashlib.sha256(f.read_bytes()).hexdigest()
        else:
            assert not init.get('turn'), 'A realized failed S0 needs explicit handling'
            plan['new_s0_units'].append(f.stem)
            f.unlink()  # Only remove the recovery copy of an API failure with no response.
    shard=staging/'results'/generation.SPEC.id/'episodes.jsonl'
    shard.parent.mkdir(parents=True)
    with shard.open('w') as out:
        for record in original:
            status=record['status']['status']
            if status=='initialization_failed':
                assert record['meta']['unit_id'] in plan['new_s0_units']
                continue  # Generate these branches from the first successful shared S0.
            if status!='complete':
                assert status in ('generation_error','incomplete_generation')
                if status=='incomplete_generation':
                    record['turns']=generation.retry_prefix(record)
                assert all(complete_turn(Turn(**t)) for t in record['turns'] if t['role']=='assistant')
                record['status']=dict(status='running',started_at=time.time(),completed_query_turns=(len(record['turns'])-2)//2)
                record['source_sha256']=generation.source_hash(record)
            saved={k:record[k] for k in ('episode_id','model_id','meta','turns','status','source_sha256')}
            saved.update(schema_version=1,record_type='episode')
            out.write(json.dumps(saved,ensure_ascii=False)+'\n')
    atomic_json(staging/'recovery_plan.json',plan)
    staging.rename(RECOVERY)
    return plan


def main():
    with (HERE/'recovery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=prepare_recovery()
        assert plan['runner_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        manifest=generation.prepare(HERE)
        amendment=json.loads((HERE/'budget_amendment.json').read_text())
        records={r['episode_id']:r for r in iter_episode_records(RECOVERY/'results')}
        state('generation', concurrency=4, max_tokens=131072, failed_samples_to_recover=len(plan['recovered_episodes']))
        generation.execute(RECOVERY,manifest,amendment,records,4)
        for eid,h in plan['preserved_complete'].items():
            assert generation.source_hash(records[eid])==h, eid
        for name,h in plan['preserved_s0'].items():
            assert hashlib.sha256((RECOVERY/name).read_bytes()).hexdigest()==h, name
        assert len(records)==1440
        counts=dict(Counter(r['status']['status'] for r in records.values()))
        atomic_json(RECOVERY/'completion_audit.json',dict(status='verified',counts=counts,
            preserved_complete=len(plan['preserved_complete']),preserved_s0=len(plan['preserved_s0']),
            replay_counts={str(arm):dict(Counter(r['status']['status'] for r in records.values() if r['meta']['replay_thinking']==arm)) for arm in (False,True)}))
        state('waiting_for_original_judge',generation_counts=counts)
        # Let the existing judge finish; never run duplicate requests concurrently.
        with (HERE/'pipeline.lock').open('a') as old_lock, (HERE/'evaluation/.lock').open('a') as old_judge_lock:
            fcntl.flock(old_lock,fcntl.LOCK_EX)
            fcntl.flock(old_judge_lock,fcntl.LOCK_EX)
            manifest,rows,mapping=evaluate.prepare(list(records.values()),OUTPUT)
            index=json.loads((OUTPUT/'index.json').read_text())
            reused=0
            (OUTPUT/'verdicts').mkdir(exist_ok=True)
            for jid,entry in index.items():
                source=HERE/'evaluation/verdicts'/f'{jid}.json'
                if not source.exists():continue
                value=json.loads(source.read_text())
                assert value['input_sha256']==entry['input_sha256']
                assert value['prompt_sha256']==evaluate.PROMPT_SHA
                target=OUTPUT/'verdicts'/source.name
                if not target.exists():shutil.copy2(source,target)
                reused+=1
            atomic_json(OUTPUT/'recovery_provenance.json',dict(reused_original_verdicts=reused,
                recovery_plan=str(RECOVERY/'recovery_plan.json'),generation_counts=counts))
            state('evaluation',reused_original_verdicts=reused,total_jobs=len(index))
            engine=evaluate.engine
            engine.HERE,engine.CONCURRENCY=OUTPUT,8
            engine.VERSION=evaluate.VERSION
            engine.JUDGE_SYSTEM,engine.TEMPLATE=evaluate.PROMPT['system'],evaluate.PROMPT['user_template']
            engine.prepare=lambda:manifest
            engine.run()
            evaluate.publish(OUTPUT,rows,mapping)
            state('complete',report=str(OUTPUT/'REPORT.md'),generation_counts=counts)


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        state('failed',error_type=type(exc).__name__,error=str(exc))
        raise
