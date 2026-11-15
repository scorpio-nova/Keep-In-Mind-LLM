"""Verify transferred probe bytes, split isolation, labels and token alignment.

No language-model forward, tokenizer, cache generation or real-data accuracy
measurement is performed. Inference parity uses actual weights and synthetic
hidden inputs; raw-data checks use the included original records.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from prism_slot_probe import QueryBatch, load_pretrained
from prism_readout import load_pretrained as load_reader

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(root=ROOT):
    data = root / 'runtimes/prism_slot_probe/data'
    manifest = json.loads((data / 'manifest.json').read_text())
    for relative, record in manifest['files'].items():
        raw = (data / relative).read_bytes()
        require(len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256'],
                f'Dataset checksum mismatch: {relative}')
    models = json.loads((data.parent / 'prism_slot_probe/models/manifest.json').read_text())
    inference = {}
    for dimension in (1, 2):
        model = load_pretrained(dimension)
        rec = models['models'][f'{dimension}d']
        arrays = {}
        for name in ('basis', 'weights'):
            stream = io.BytesIO()
            np.save(stream, getattr(model, name), allow_pickle=False)
            digest = hashlib.sha256(stream.getvalue()).hexdigest()
            require(digest == rec['exported_arrays'][name]['sha256'], f'{dimension}D {name} hash mismatch')
            arrays[name] = dict(shape=list(getattr(model, name).shape), dtype=str(getattr(model, name).dtype), sha256=digest)
        means = np.random.default_rng(2718).normal(size=(16, 5120))
        a, b = np.arange(16) % 12, (np.arange(16) + 3) % 12
        batch = QueryBatch(means, a, b, ['synthetic'] * 16, ['synthetic-t0'] * 16)
        prediction = model.predict(batch)
        reference = load_reader(dimension).read_means(means, a, b)
        np.testing.assert_allclose(prediction.scores, reference.scores, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(prediction.labels, reference.labels)
        inference[f'{dimension}d'] = dict(status='pass', arrays=arrays,
            original_npz_sha256=rec['sha256'], fragment_count=len(rec['parts']),
            synthetic_interface_score_max_abs_difference=float(np.abs(prediction.scores - reference.scores).max()))
    owners, results, total = {}, {}, 0
    for dataset, config in manifest['datasets'].items():
        results[dataset] = {}
        for split in config['splits']:
            folder = data / dataset / split
            queries = json.loads((folder / 'queries.json').read_text())
            original = dataset.startswith('original/')
            name = 'trajectories.jsonl.gz' if original else 'samples.jsonl'
            opener = gzip.open if original else open
            with opener(folder / name, 'rt', encoding='utf8') as stream:
                records = [json.loads(line) for line in stream]
            key = 'trajectory_id' if original else 'call_id'
            indexed = {r[key]: r for r in records}
            require(len(indexed) == len(records), 'Duplicate raw-record identity')
            for r in records:
                require(r['split'] == split, 'Raw-record split mismatch')
                for kind, value in (('unit', r['unit_id']), (key, r[key])):
                    previous = owners.setdefault((kind, value), split)
                    require(previous == split, f'{kind} crosses split boundaries')
            for q in queries:
                roster = q['objects']
                a, b = q['a_slot'], q['b_slot']
                require(0 <= a < len(roster) and 0 <= b < len(roster) and a != b, 'Invalid query slots')
                require(len(set(roster)) == len(roster), 'Duplicate roster names')
                r = indexed[q['trajectory_id'] if original else q['call_id']]
                require(q['unit_id'] == r['unit_id'], 'Unit mismatch')
                if original:
                    require(roster == r['metadata']['objects'], 'Original roster mismatch')
                    require(roster[a] == q['object_a'] and roster[b] == q['object_b'], 'Object/slot mismatch')
                    index = q['assistant_turn_index']
                    require(q['call_id'] == f"{q['trajectory_id']}::assistant_turn_{index:03d}", 'Call/turn mismatch')
                    turn = r['turns'][index]
                    require(turn['role'] == 'assistant', 'Query turn is not assistant')
                    answers = {v['query_id']: v['relation'] for v in json.loads(turn['content'])}
                    require(answers[q['query_id']] == q['label'], 'Label differs from raw answer')
                    raw = turn['raw_payload']
                    prompt, generated = raw['prompt_input_ids'], raw['generated_token_ids']
                    require(len(prompt) == q['prompt_length'], 'Original prompt length mismatch')
                    require(len(prompt) <= q['answer_position'] <= len(prompt) + len(generated), 'Answer position outside saved tokens')
                else:
                    require(roster == r['objects'], 'Positive-control roster mismatch')
                    require([roster[a], roster[b]] == r['query_objects'] == q['query_objects'], 'Positive-control slot mismatch')
                    require(q['label'] == r['target_relation'], 'Positive-control target mismatch')
                    order = r['layout']['x_order_left_to_right']
                    expected = 'RIGHT' if order.index(roster[a]) > order.index(roster[b]) else 'LEFT'
                    require(q['label'] == expected, 'Positive-control label differs from explicit layout')
                    prompt, generated = r['input_ids'], []
                    require(q['answer_position'] == len(prompt) == r['prompt_length'], 'Positive-control answer position mismatch')
                    require(prompt[-4:] == r['window_token_ids'], 'Positive-control W4 token mismatch')
                require(q['answer_position'] >= 4, 'Short answer-pre window')
                require(all(type(t) is int and t >= 0 for t in prompt + generated), 'Invalid token IDs')
            observed = dict(n_queries=len(queries), n_units=len({q['unit_id'] for q in queries}),
                n_trajectories=len({q['trajectory_id'] for q in queries}), label_counts=dict(Counter(q['label'] for q in queries)))
            require(observed == config['counts'][split], f'Dataset counts differ: {dataset}/{split}')
            results[dataset][split] = observed
            total += len(queries)
    require(total == manifest['total_queries'] == 31050, 'Total query count mismatch')
    return dict(schema_version=1, checked_date='2026-11-15', status='pass', total_queries=total,
        dataset_files_verified=len(manifest['files']), datasets=results, models=inference,
        split_isolation='passed, including shared units across original and positive-control data',
        original_labels_and_token_alignment='passed against included source records',
        real_hidden_arrays_included=False, real_data_accuracy_independently_reproduced=False,
        limitation='Inference parity uses real weights with synthetic hidden inputs. Real hidden caches, original gradients and historical collection/search orchestration remain absent.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Optional new JSON audit file')
    args = parser.parse_args()
    result = check()
    rendered = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(rendered)
    print(rendered, end='')
