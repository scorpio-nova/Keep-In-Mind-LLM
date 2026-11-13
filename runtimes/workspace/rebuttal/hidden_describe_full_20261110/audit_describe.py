"""Frozen-cohort, file-integrity and interface audit; no model calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    manifest = json.loads((ROOT / 'data/manifest.json').read_text())
    status = json.loads((ROOT / 'FULL_STATUS.json').read_text())
    scores = json.loads((ROOT / 'scoring/scores.json').read_text())
    assert status['status'] == 'generation_completed'
    assert status['answers'] == scores['generated'] == 680
    assert not scores['errors'] and not scores['missing']
    assert all(j['returncode'] == 0 for j in status['jobs'])
    assert digest(ROOT / 'data/manifest.json') == protocol['data_manifest_sha256']
    assert Counter(c['n_objects'] for c in manifest['cases']) == {n: 5 for n in range(3, 11)}
    assert len({c['image_sha256'] for c in manifest['cases']}) == 40
    for c in manifest['cases']:
        assert digest(ROOT / 'data' / c['image']) == c['image_sha256']
    source = json.loads((ROOT / 'remote/base8/SOURCE_FREEZE.json').read_text())
    for name, expected in source.items():
        path = ROOT / name if name.startswith('data/') else ROOT / 'remote/base8' / name
        assert digest(path) == expected, name
    for name in ['run_ready.py', 'run_cvrr_describe.py', 'protocol.json', 'launch_full.py']:
        assert digest(ROOT / name) == source[name]
    counts = Counter()
    max_noop, max_cvrr_noop = 0, 0
    seen = set()
    for kind, arms in protocol['arms_by_kind'].items():
        for case in manifest['cases']:
            cid = case['case_id']; prefix = ROOT / 'results' / kind
            records = {}
            names = [f'{cid}_preparation.json', f'{cid}_audit.json', *[f'{cid}_{a}.json' for a in arms]]
            for name in names:
                path = prefix / name
                assert path.read_bytes() == (ROOT / 'remote' / kind / 'results' / kind / name).read_bytes()
                x = json.loads(path.read_text())
                assert x['kind'] == kind and x['case_id'] == cid and x['image_sha256'] == case['image_sha256']
                assert x['protocol_sha256'] == digest(ROOT / 'protocol.json')
                records[name] = x
                counts['verified_result_files'] += 1
            prep = records[f'{cid}_preparation.json']; audit = records[f'{cid}_audit.json']
            assert prep['all_emitted_tokens_consumed_into_cache'] and not prep['question_seen_during_preparation']
            initial, length = prep['initial_prefix_length'], prep['branch_prefix_length']
            assert prep['prefix_token_ids'][:initial] == prep['initial_token_ids']
            assert prep['prefix_token_ids'][initial:initial+prep['preparation_tokens']] == prep['preparation_token_ids']
            assert length == initial + prep['preparation_tokens'] + len(prep['synthetic_closure_token_ids'])
            assert audit['status'] == 'audit_passed' and audit['source_cache_unchanged']
            counts['descriptions'] += 1; counts['scene_audits'] += 1
            if kind == 'cvrr8':
                assert prep['visual_positions'] == []
                assert prep['native_generation_first_tokens_identical']
                assert audit['native_description_decode_prefix_identical']
                assert audit['no_original_visual_rows_in_continuation_cache']
                assert audit['continuation_and_reset_same_prefix_token_ids']
                assert audit['continuation_rebuild_noop_max_abs_logits'] <= 1e-5
                max_cvrr_noop = max(max_cvrr_noop, audit['continuation_rebuild_noop_max_abs_logits'])
                counts['CVRR_native_prefix_and_continuation_checks'] += 1
            else:
                assert audit['matched_reset_uses_exact_prefix_token_ids'] and audit['matched_reset_uses_original_MRoPE']
                assert audit['visible_noop_max_abs_logits'] < .003
                assert audit['visual_KV_noise_max_abs_logits'] == 0
                max_noop = max(max_noop, audit['visible_noop_max_abs_logits'])
                counts['Qwen_noop_and_visual_noise_checks'] += 1
            for arm in arms:
                answer = records[f'{cid}_{arm}.json']
                assert answer['status'] == 'generated'
                key = kind, cid, arm
                assert key not in seen; seen.add(key); counts['answers'] += 1
                if kind == 'cvrr8':
                    if arm in ['C_description_KV', 'C_description_reset_matched']:
                        assert not answer['native_image_KV_present_during_continuation']
                        assert answer['source_cache_unchanged'] and answer['first_answer_computed_after_intervention']
                    continue
                expected = set(prep['visual_positions'])
                if arm == 'G_instruction_only': expected |= set(range(initial, length))
                elif arm == 'G_assistant_only': expected |= set(range(initial))
                elif arm in ['G_V_image', 'G_text_fresh']: expected = set()
                assert set(answer['blocked_prefix_positions']) == expected
                assert answer['first_answer_computed_after_intervention']
                if expected:
                    assert answer['visual_attention_max'] == 0 and answer['audited_layer_calls'] > 0
                    counts['Qwen_zero_masked_attention_conditions'] += 1
    assert counts['answers'] == 680 and counts['descriptions'] == counts['scene_audits'] == 120
    assert counts['verified_result_files'] == 920
    report = {'status': 'passed', 'counts': dict(counts), 'scenes': 40,
        'per_N': dict(Counter(c['n_objects'] for c in manifest['cases'])),
        'maximum_Qwen_noop_abs_logits': max_noop, 'maximum_CVRR_incremental_rebuild_abs_logits': max_cvrr_noop,
        'frozen_source_files_verified': len(source), 'all_worker_returncodes_zero': True,
        'result_bytes_match_remote': True, 'errors': 0, 'missing': 0,
        'description_words_expected_not_leakage_failures': True,
        'scope': 'Audit verifies logged execution and raw evidence, not correctness of model content or absence of all possible implementation bugs.'}
    (ROOT / 'FINAL_AUDIT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
