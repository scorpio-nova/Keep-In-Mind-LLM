#!/usr/bin/env python3
"""User-authorized budget amendment, preserving the original frozen experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.glm53_720_20260925.run import prepare, SPEC
from scripts import run_inventory_grid as grid
from src.runner import ZhipuClient, Turn
from src.trajectory_store import iter_episode_records, write_episode_record, episode_source_sha256

MAX_TOKENS = 131072
SPEC_RELAXED = replace(SPEC, max_tokens=MAX_TOKENS)
POLICY = 'provider_max_131072_after_user_amendment'


class LongOutputClient(ZhipuClient):
    def __init__(self, spec):
        super().__init__(spec)
        import httpx
        self.http.timeout = httpx.Timeout(1800.0, connect=30.0)


def source_hash(record):
    return episode_source_sha256(record['meta'], record['turns'], record['status'])


def retry_prefix(record):
    """Discard only the final length-truncated request/response pair."""
    turns = record['turns']
    assert record['status']['status'] == 'incomplete_generation'
    assert len(turns) >= 4 and len(turns) % 2 == 0
    assert turns[-2]['role'] == 'user' and turns[-1]['role'] == 'assistant'
    assert turns[-1]['raw_payload']['choices'][0]['finish_reason'] == 'length'
    prefix = deepcopy(turns[:-2])
    assert all(grid.complete_turn(Turn(**t)) for t in prefix if t['role'] == 'assistant')
    return prefix


def prepare_amendment(root, manifest, records):
    target = root / 'budget_amendment.json'
    if target.exists():
        amendment = json.loads(target.read_text())
        assert amendment['base_configuration_sha256'] == manifest['configuration_sha256']
        assert amendment['runner_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return amendment
    archive = root / 'before_budget_amendment'
    archive.mkdir(exist_ok=True)
    # Durable original evidence is preserved before appending any retry checkpoint.
    for name in ('manifest.json', 'pipeline_status.json', 'launch.json', 'pipeline.py', 'evaluate.py'):
        if (root / name).exists():
            shutil.copy2(root / name, archive / name)
    for name in ('results', 'initializations'):
        shutil.copytree(root / name, archive / name, dirs_exist_ok=True)
    retries = {}
    for record in records.values():
        if record['status']['status'] == 'incomplete_generation':
            prefix = retry_prefix(record)
            retries[record['episode_id']] = dict(original_source_sha256=source_hash(record),
                                                retained_query_turns=(len(prefix)-2)//2)
    amendment = dict(policy=POLICY, authorized_at=time.time(), max_tokens=MAX_TOKENS,
        api_default_max_tokens=65536, provider_max_tokens=131072,
        documentation='https://docs.bigmodel.cn/cn/guide/start/concept-param',
        reason='User requested removal of experiment token cap for remaining calls and retries of truncated samples',
        retry_policy='Retry only the failed turn, preserving all complete prefix turns and shared S0; one amended attempt per original truncation',
        base_configuration_sha256=manifest['configuration_sha256'],
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        snapshot='before_budget_amendment', original_statuses=dict(Counter(r['status']['status'] for r in records.values())),
        retry_episodes=retries,
        preserved_complete={k: source_hash(r) for k, r in records.items() if r['status']['status']=='complete'},
        preserved_initializations={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
                                   for f in (root/'initializations'/SPEC.id).glob('*.json')},
        interpretation='Mixed output budgets. Original configuration hash identifies the base protocol; amendment hash identifies changed calls. Do not claim uniformly matched budgets.')
    amendment['amendment_sha256'] = grid.digest(amendment)
    grid.atomic_json(target, amendment)
    return amendment


def execute(root, manifest, amendment, records, concurrency, client_factory=LongOutputClient):
    mutex = threading.RLock()
    def read_cached(results, model_id, episode_id, **kwargs):
        assert Path(results) == root/'results' and model_id == SPEC.id
        with mutex:
            return deepcopy(records.get(episode_id))
    def write_cached(results, model_id, episode_id, meta, turns, status, **kwargs):
        meta = dict(meta, generation_amendment_sha256=amendment['amendment_sha256'],
                    generation_budget_policy=POLICY, max_tokens=MAX_TOKENS,
                    retried_truncation=episode_id in amendment['retry_episodes'])
        with mutex:
            path = write_episode_record(results, model_id, episode_id, meta, turns, status, **kwargs)
            records[episode_id] = deepcopy(dict(episode_id=episode_id, model_id=model_id,
                                               meta=meta, turns=turns, status=status))
            return path
    for eid, info in amendment['retry_episodes'].items():
        record = records[eid]
        # An already resumed or newly truncated attempt must never be reset again.
        if source_hash(record) != info['original_source_sha256']:
            continue
        prefix = retry_prefix(record)
        write_cached(root/'results', SPEC.id, eid, record['meta'], prefix,
                     dict(status='running', started_at=time.time(), completed_query_turns=(len(prefix)-2)//2,
                          retry_of_source_sha256=info['original_source_sha256']))
    with patch.object(grid, 'read_episode_record', read_cached), patch.object(grid, 'write_episode_record', write_cached):
        units = [u for u in manifest['units'] if not grid.unit_done(root, SPEC_RELAXED, u)]
        retry_units = {records[eid]['meta']['unit_id'] for eid in amendment['retry_episodes']}
        units.sort(key=lambda u: u['id'] not in retry_units)
        print(json.dumps(dict(phase='amended_generation', pending_units=len(units), concurrency=concurrency,
                              max_tokens=MAX_TOKENS, retry_episodes=len(amendment['retry_episodes']))), flush=True)
        def work(unit):
            grid.run_unit(root, manifest, SPEC_RELAXED, unit, f"glm53-{unit['index']}", client_factory=client_factory)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(work, units))
    for eid, expected in amendment['preserved_complete'].items():
        assert source_hash(records[eid]) == expected, f'Completed original changed: {eid}'
    for name, expected in amendment['preserved_initializations'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, f'Shared S0 changed: {name}'
    grid.atomic_json(root/'budget_amendment_audit.json', dict(status='verified',
        preserved_complete=len(amendment['preserved_complete']), preserved_s0=len(amendment['preserved_initializations']),
        retry_statuses={eid:records[eid]['status']['status'] for eid in amendment['retry_episodes']},
        final_statuses=dict(Counter(r['status']['status'] for r in records.values())),
        amendment_sha256=amendment['amendment_sha256']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--accept-unseeded-api', action='store_true')
    parser.add_argument('--concurrency', type=int, default=8)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error('concurrency must be positive')
    manifest = prepare(HERE)
    with (HERE/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = {r['episode_id']:r for r in iter_episode_records(HERE/'results', SPEC.id)}
        amendment = prepare_amendment(HERE, manifest, records)
        if not args.execute:
            print(json.dumps(dict(policy=POLICY, max_tokens=MAX_TOKENS, retries=len(amendment['retry_episodes']),
                                  preserved_complete=len(amendment['preserved_complete']))))
            return
        if not args.accept_unseeded_api:
            parser.error('--accept-unseeded-api required')
        execute(HERE, manifest, amendment, records, args.concurrency)


if __name__ == '__main__':
    main()
