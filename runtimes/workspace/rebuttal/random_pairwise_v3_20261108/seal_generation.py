"""Seal the completed GPU batch without finalizing account-blocked judging."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.trajectory_store import iter_episode_records, episode_source_sha256, canonical_bytes


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    snapshot = Path(json.loads((HERE / 'snapshot_latest.json').read_text())['path'])
    manifest = json.loads((snapshot / 'manifest.json').read_text())
    summary = json.loads((HERE / 'INITIAL_RESULTS.json').read_text())
    assert summary['snapshot'] == str(snapshot) and summary['terminal'] == summary['planned'] == 2200
    assert json.loads((snapshot / 'status.json').read_text())['phase'] == 'complete'
    for rel, h in manifest['source_sha256'].items():
        assert sha((ROOT / rel).read_bytes()) == h, rel
    for rel, h in json.loads((snapshot / 'snapshot_manifest.json').read_text())['hashes'].items():
        assert sha((snapshot / rel).read_bytes()) == h, rel
    old = json.loads((HERE / 'PRE_REPLICAS_RESULT_HASHES.json').read_text())['source_hashes']
    hashes = {}; shared = defaultdict(set); budgets = 0; statuses = Counter()
    for regime in manifest['sampling_regimes']:
        records = list(iter_episode_records(snapshot / regime / 'results'))
        assert len(records) == 1100
        for r in records:
            assert r['source_sha256'] == episode_source_sha256(r['meta'], r['turns'], r['status'])
            key = regime + '/' + r['episode_id']; hashes[key] = r['source_sha256']
            if regime == 'greedy' and r['episode_id'] in old:
                assert old[r['episode_id']] == r['source_sha256']
            statuses[r['status']['status']] += 1
            initial = [t for t in r['turns'] if t['role'] == 'assistant']
            if initial:
                shared[(r['model_id'], r['meta']['unit_id'])].add(sha(canonical_bytes(initial[0])))
            for t in initial:
                raw = t.get('raw_payload') or {}
                if 'prompt_token_ids' in raw:
                    assert len(raw['prompt_token_ids']) + raw['max_new_tokens'] == raw['context_limit']
                    budgets += 1
    assert len(hashes) == 2200 and len(shared) == 220 and all(len(v) == 1 for v in shared.values())
    assert all(hashes['greedy/' + key] == value for key, value in old.items())
    valid = sum(c['valid'] for c in summary['coverage'])
    result = dict(at=time.time(), generation_complete=True, overall_experiment_complete=False,
        snapshot=str(snapshot), configuration_sha256=manifest['configuration_sha256'],
        original_deadline=manifest['deadline'], planned=2200, terminal=2200, unrecorded=0,
        parseable=valid, not_parseable=2200-valid, statuses=dict(statuses),
        generation_noncomplete=2200-statuses['complete'], complete_but_unparseable=statuses['complete']-valid,
        by_regime={arm:dict(terminal=sum(c['terminal'] for c in summary['coverage'] if c['regime']==arm),
            parseable=sum(c['valid'] for c in summary['coverage'] if c['regime']==arm)) for arm in manifest['sampling_regimes']},
        coverage=summary['coverage'], frozen_sources_verified=len(manifest['source_sha256']),
        old_930_results_unchanged=True, full_shared_s0_groups_verified=len(shared),
        assistant_turn_occurrences_full_budget_verified=budgets, episode_source_hashes=hashes,
        note='GPU generation only. Actual failures retained. Judge coverage is interim; GLM generation/default and two added judges remain account-blocked. No global SOURCE_TASKS_SEALED or final judging claim.')
    path = HERE / 'GENERATION_COMPLETE.json'
    if path.exists():
        previous = json.loads(path.read_text())
        assert previous['episode_source_hashes'] == hashes, 'Sealed GPU results changed'
        print(json.dumps(dict(already_sealed=True, terminal=2200, parseable=valid)))
        return
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    (HERE / 'GENERATION_COMPLETE.md').write_text(
        '# GPU V3 generation completed\n\n'
        f'2200/2200 terminal; {valid} parseable; {2200-valid} not parseable. '
        f"Generation non-complete: {result['generation_noncomplete']}; complete records with incomplete/invalid parsing: {result['complete_but_unparseable']}.\n\n"
        'All 11 models have greedy100/default100 terminal. Full S0 reuse, native input/output budgets, frozen sources and the original930 result hashes verified. '
        'Detailed local C/A by model/N/dimension remains in INITIAL_RESULTS.md/json.\n\n'
        'This seals GPU generation only. Official GLM default100 and added GLM/DeepSeek judges await the already reported account recovery; judge consistency remains interim. Automation continues.\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['episode_source_hashes','coverage']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
