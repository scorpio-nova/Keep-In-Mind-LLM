"""Read-only remote pilot audit. Run with the frozen code's Python environment."""
import collections
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.request

RUN = Path('/workspace/2026iclr_private_consistency/anti_shortcut_20261107')
sys.path.insert(0, str(RUN / 'code'))
from src.analysis import build_pairwise_edges, parse_batched_relations
from src.trajectory_store import episode_source_sha256
from experiments.anti_shortcut_20261107.protocol import score

now = time.time()
m = json.loads((RUN / 'manifest.json').read_text())
status = json.loads((RUN / 'pilot_status.json').read_text())
deployment = json.loads((RUN / 'deployment.json').read_text())
out = dict(checked_at=now, pilot_status=status, deployment=deployment, models={},
           frozen_source_mismatches=[p for p, h in m['source_sha256'].items()
                                     if hashlib.sha256((RUN/'code'/p).read_bytes()).hexdigest() != h])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for slot in status['slots']:
    name = slot['model']
    latest = {}
    bad_lines = 0
    path = RUN/'results'/name/'episodes.jsonl'
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
                latest[r['episode_id']] = r
            except json.JSONDecodeError:
                bad_lines += 1
    d = dict(terminal_units=len(list((RUN/'units'/name).glob('*.json'))),
             records=len(latest), bad_jsonl_lines=bad_lines,
             statuses=dict(collections.Counter(r['status']['status'] for r in latest.values())),
             by_protocol={}, workers={}, calls={}, initializations={})
    units = {u['id']: u for u in m['units']}
    integrity_errors = []
    for eid, r in latest.items():
        meta = r['meta']
        if r['source_sha256'] != episode_source_sha256(meta, r['turns'], r['status']):
            integrity_errors.append([eid, 'source_sha256'])
        if meta['configuration_sha256'] != m['configuration_sha256']:
            integrity_errors.append([eid, 'configuration_sha256'])
        u = units[meta['unit_id']]
        branch = next(b for b in u['branches'] if b['protocol'] == meta['query_protocol']
                      and b['query_order'] == meta['query_order'])
        if meta['queries'] != branch['queries']:
            integrity_errors.append([eid, 'query_map'])
        init = json.loads((RUN/'initializations'/name/(meta['unit_id']+'.json')).read_text())
        if meta['s0_sha256'] != init['s0_sha256'] or (init.get('turn') and r['turns'][1] != init['turn']):
            integrity_errors.append([eid, 'shared_s0'])
    d['record_integrity_errors'] = integrity_errors
    calls = {}
    for r in latest.values():
        for t in r['turns']:
            raw = t.get('raw_payload') or {}
            if t['role'] == 'assistant' and raw.get('attempt_id'):
                calls[raw['attempt_id']] = t
    inits = [json.loads(p.read_text()) for p in (RUN/'initializations'/name).glob('*.json')]
    d['initializations'] = dict(total=len(inits), statuses=dict(collections.Counter(i['status'] for i in inits)))
    for i in inits:
        t = i.get('turn', {})
        raw = t.get('raw_payload') or {}
        if raw.get('attempt_id'):
            calls[raw['attempt_id']] = t
    budget_errors = []
    for k, t in calls.items():
        raw = t['raw_payload']
        if raw['max_new_tokens'] + len(raw['prompt_token_ids']) != raw['context_limit'] or raw['request_parameters']['temperature'] != 0:
            budget_errors.append(k)
    times = [t['raw_payload']['elapsed_seconds'] for t in calls.values()]
    tokens = [t.get('token_usage', {}).get('output_tokens', 0) for t in calls.values()]
    d['calls'] = dict(unique=len(calls), budget_errors=budget_errors,
                      finish_reasons=dict(collections.Counter(t['raw_payload']['finish_reason'] for t in calls.values())),
                      summed_seconds=sum(times), median_seconds=statistics.median(times) if times else None,
                      max_seconds=max(times, default=None), output_tokens=sum(tokens), max_output_tokens=max(tokens, default=None))
    for protocol in ['anti_shortcut_v1', 'lex_control', 'shared_reveal']:
        rs = [r for r in latest.values() if r['meta']['query_protocol'] == protocol]
        g = dict(records=len(rs), statuses=dict(collections.Counter(r['status']['status'] for r in rs)))
        if protocol != 'shared_reveal':
            scored = []
            invalid = []
            for r in rs:
                if r['status']['status'] != 'complete':
                    continue
                meta = r['meta']
                texts = [t['content'] for t in r['turns'][2:] if t['role'] == 'assistant']
                answers = [a for text in texts for a in parse_batched_relations(text)]
                qids = [a['query_id'] for a in answers]
                expected = {q['query_id'] for q in meta['queries']}
                edges = build_pairwise_edges(texts, meta['queries'])
                s = score(edges, meta['objects'], meta['dimension'])
                # Reject duplicate/extra IDs before the legacy helper can ignore them.
                s['valid'] = s['valid'] and len(qids) == len(set(qids)) and set(qids) == expected
                if s['valid']:
                    scored.append(dict(s, constant=len({e[2] for e in edges}) == 1))
                else:
                    invalid.append(meta['episode_id'])
            g.update(valid=len(scored), invalid_complete=len(invalid), invalid_examples=invalid[:3],
                     constant=sum(s['constant'] for s in scored),
                     consistent=sum(s['consistent'] for s in scored),
                     effective=sum(bool(s['success']) for s in scored))
        d['by_protocol'][protocol] = g
    for p in (RUN/'workers').glob(name+'-pilot*.json'):
        j = json.loads(p.read_text())
        if 'updated_at' in j:
            j['age_seconds'] = now-j['updated_at']
        d['workers'][p.name] = j
    errors = []
    for p in (RUN/'attempts'/name).rglob('*.json'):
        j = json.loads(p.read_text())
        if j['status'] == 'infrastructure_error':
            errors.append({k:j.get(k) for k in ['timestamp', 'attempt', 'error']})
    d['infrastructure_errors'] = errors[-10:]
    d['infrastructure_error_count'] = len(errors)
    try:
        with opener.open(f"http://127.0.0.1:{slot['port']}/health", timeout=5) as r:
            d['live_health'] = r.status
    except Exception as e:
        d['live_health'] = str(e)
    d['recent_worker_log'] = (RUN/'logs'/('worker-'+name+'.log')).read_text().splitlines()[-6:]
    out['models'][name] = d
out['audit_finished_at'] = time.time()
print(json.dumps(out, ensure_ascii=False, indent=2))
