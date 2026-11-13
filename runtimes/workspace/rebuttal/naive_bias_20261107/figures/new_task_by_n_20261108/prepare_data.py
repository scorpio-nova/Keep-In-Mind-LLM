"""Freeze new-protocol per-N plot inputs from recorded episodes and judge verdicts."""
from collections import defaultdict
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
HERE = OUT.parents[1]
sys.path.insert(0, str(HERE))
import overnight as audit


def main():
    latest = audit.read(HERE / 'v2_snapshot_latest.json')
    target = Path(latest['path'])
    # These functions independently validate record/configuration source hashes.
    manifest, rows, mapping = audit.prepare(target)
    used_verdicts = {}
    groups = defaultdict(list)
    cases = []
    for r in rows:
        if r['protocol'] != 'anti_shortcut_v1' or r['branch'] != 'pairwise' or r['n'] < 3:
            continue
        entry = mapping[r['id']]
        verdicts = {}
        for kind, key in [('s0', 's0_task'), ('episode', 'episode_task')]:
            task = entry.get(key)
            path = audit.JUDGE / 'verdicts' / (str(task) + '.json')
            if task and path.exists():
                raw = path.read_bytes()
                v = json.loads(raw)
                job = audit.read(audit.JUDGE / 'inputs' / (task + '.json'))
                assert v['input_sha256'] == job['input_sha256']
                assert v['protocol_version'] == 'judge_v38_1'
                assert v['judge_model'] == 'mimo-v2.6-pro'
                used_verdicts[task] = hashlib.sha256(raw).hexdigest()
                verdicts[kind] = v['verdict']
        first = verdicts.get('s0', {}).get('leak', {}).get('first_turn', {}).get('detected')
        following = verdicts.get('episode', {}).get('leak', {}).get('following_turn', {}).get('detected')
        revision = verdicts.get('episode', {}).get('revision', {}).get('detected')
        r['clean'] = None if first is None or revision is None else not first and not revision
        r['strict'] = None if first is None or following is None or revision is None else not first and not following and not revision
        groups[(r['model'], r['regime'], r['dim'], r['n'], str(r['replay']))].append(r)
        cases.append({k: r[k] for k in ['id', 'model', 'regime', 'unit', 'replay', 'dim', 'n',
                                       'status', 'graph_valid', 'consistent', 'success',
                                       's0_sha256', 'source_sha256', 'clean', 'strict']})
    strata = []
    for (model, regime, dim, n, replay), rr in sorted(groups.items()):
        for screen in ['all', 'clean', 'strict']:
            selected = rr if screen == 'all' else [r for r in rr if r[screen] is True]
            strata.append(dict(model=model, regime=regime, dim=dim, n=n, replay=replay,
                               screen=screen, planned_trajectories=32,
                               recorded_trajectories=len(rr),
                               privacy_assessed=sum(r['strict'] is not None for r in rr),
                               **audit.metrics(selected)))
    # Verify unfiltred per-N C/A against the existing deterministic summary.
    old = audit.read(HERE / 'INITIAL_RESULTS.json')
    if old['snapshot'] == str(target):
        lookup = {(s['model'], s['regime'], s['dim'], s['n'], s['replay']): s
                  for s in old['stratified'] if s['protocol'] == 'anti_shortcut_v1'}
        for s in strata:
            if s['screen'] != 'all':
                continue
            previous = lookup[(s['model'], s['regime'], s['dim'], s['n'], s['replay'])]
            for key in ['valid', 'C_raw_count', 'C_effective_count', 'order_comparisons', 'A', 'D']:
                assert s[key] == previous[key], (s, key)
    now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    out = dict(prepared_at=now, source_snapshot=latest,
               configuration_sha256=manifest['configuration_sha256'],
               protocol='anti_shortcut_v1', n_values=[3, 4, 5, 6, 7, 8, 10, 12],
               sampling_regimes=manifest['sampling_regimes'], model_arms=manifest['arms'],
               models=manifest['models'], strata=strata,
               judge_protocol='judge_v38_1', judge_backend='mimo-v2.6-pro',
               used_verdict_hashes=used_verdicts,
               rules=['Only new oriented pairwise questions; no lex_control or reveal trajectories.',
                      'C denominator: graph-valid trajectories. A denominator: same-S0/same-replay different-order pairs.',
                      'Raw pooled means within dimension/N/replay; language and initialization-format strata not reweighted.',
                      'N2 excluded. Missing values stay missing; zero is a measured zero.',
                      'No interpolation across missing N, no significance or cross-model ranking claim.',
                      'Privacy selection uses available verdicts only; unknown does not pass.'])
    (OUT / 'plot_data.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    (OUT / 'case_membership.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n')
    with (OUT / 'points.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(strata[0]))
        writer.writeheader()
        writer.writerows(strata)
    print(json.dumps(dict(strata=len(strata), new_trajectories=len(cases), source=str(target))))


if __name__ == '__main__':
    main()
