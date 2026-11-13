"""Freeze historical and matched-orientation evidence without new API calls."""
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


def hist_number(value):
    return None if value in ['', 'None', 'NA'] else float(value)


def main():
    summary = audit.read(HERE / 'INITIAL_RESULTS.json')
    target = Path(summary['snapshot'])
    manifest, rows, mapping = audit.prepare(target)
    historical = []
    for s in csv.DictReader((HERE / 'summary.csv').open()):
        if s['screen'] != 'all' or not s['n'].isdigit() or int(s['n']) < 3:
            continue
        historical.append(dict(model=s['model'], replay={'on': 'True', 'off': 'False', 'na': 'None'}[s['replay']],
                               dim=int(s['dim']), n=int(s['n']), valid=int(s['selected']),
                               C_raw=hist_number(s['C_before']), C_effective=hist_number(s['C_after']),
                               A=hist_number(s['A']), D=hist_number(s['A_minus_bias']),
                               order_comparisons=int(s['comparable_branch_pairs'])))
    new_groups = defaultdict(list)
    control_groups = defaultdict(dict)
    members = []
    for r in rows:
        if r['n'] < 3 or r['branch'] != 'pairwise':
            continue
        key = (r['model'], r['regime'], r['dim'], r['n'], str(r['replay']))
        if r['protocol'] == 'anti_shortcut_v1':
            new_groups[key].append(r)
        if r['protocol'] not in ['anti_shortcut_v1', 'lex_control'] or not r['graph_valid']:
            continue
        index = (r['unit'], r['order'], r['protocol'])
        assert index not in control_groups[key]
        control_groups[key][index] = r
    new = []
    for key, rr in sorted(new_groups.items()):
        new.append(dict(model=key[0], regime=key[1], dim=key[2], n=key[3], replay=key[4], **audit.metrics(rr)))
    matched = []
    for key, data in sorted(control_groups.items()):
        pairs = []
        for (unit, order, protocol), anti in sorted(data.items()):
            if protocol != 'anti_shortcut_v1':
                continue
            old = data.get((unit, order, 'lex_control'))
            if old is None:
                continue
            assert old['s0_sha256'] == anti['s0_sha256']
            assert old['canonical'].keys() == anti['canonical'].keys()
            pairs.append((old, anti))
            members.append(dict(model=key[0], regime=key[1], dim=key[2], n=key[3], replay=key[4],
                                unit=unit, order=order, s0_sha256=old['s0_sha256'],
                                old_id=old['id'], new_id=anti['id'],
                                old_source_sha256=old['source_sha256'], new_source_sha256=anti['source_sha256']))
        if not pairs:
            continue
        old_m = audit.metrics([p[0] for p in pairs])
        new_m = audit.metrics([p[1] for p in pairs])
        assert old_m['valid'] == new_m['valid']
        assert old_m['order_comparisons'] == new_m['order_comparisons']
        # Identical retained orders within each S0 imply the same order-pair set,
        # not merely the same total number of comparisons.
        matched.append(dict(model=key[0], regime=key[1], dim=key[2], n=key[3], replay=key[4],
                            old=old_m, new=new_m,
                            delta={metric: None if old_m[metric] is None else new_m[metric] - old_m[metric]
                                   for metric in ['C_raw', 'C_effective', 'A', 'D']}))
    # Cross-check current new-question per-N deterministic statistics.
    existing = {(s['model'], s['regime'], s['dim'], s['n'], s['replay']): s
                for s in summary['stratified'] if s['protocol'] == 'anti_shortcut_v1'}
    for s in new:
        before = existing[(s['model'], s['regime'], s['dim'], s['n'], s['replay'])]
        for metric in ['valid', 'C_raw_count', 'C_effective_count', 'order_comparisons', 'A']:
            assert s[metric] == before[metric]
    data = dict(prepared_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                snapshot=str(target), archive_sha256=hashlib.sha256((target / 'snapshot.tar.gz').read_bytes()).hexdigest(),
                historical_csv_sha256=hashlib.sha256((HERE / 'summary.csv').read_bytes()).hexdigest(),
                configuration_sha256=manifest['configuration_sha256'],
                n_values=[3, 4, 5, 6, 7, 8, 10, 12], historical=historical, new=new,
                matched=matched, matched_members=members,
                notes=['All panels have no privacy selection; historical v3.7 memberships never mixed with new v3.8.1.',
                       'Historical-vs-new comparisons also change budgets/templates/checkpoints or decoding configuration; descriptive only.',
                       'Matched controls share actual S0, model/regime/dimension/N/replay, unordered pair IDs and order; change orientation.',
                       'Matched C uses identical graph-valid trajectory endpoints. Matched A uses identical eligible order-pair sets.',
                       'Failures/missing not imputed. Conditioning on validity can exclude failed endpoints; counts are exported.',
                       'Only four pilot models have within-batch old controls, at N4/N8. No invented old controls at other N.',
                       'Replay OFF drops historical thinking, never historical final answers.'])
    (OUT / 'plot_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    fields = ['model', 'regime', 'dim', 'n', 'replay', 'valid', 's0_clusters', 'order_comparisons',
              'C_raw_old', 'C_raw_new', 'C_raw_delta', 'C_effective_old', 'C_effective_new', 'C_effective_delta',
              'A_old', 'A_new', 'A_delta', 'D_old', 'D_new', 'D_delta']
    with (OUT / 'matched_points.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in matched:
            line = {k: s[k] for k in ['model', 'regime', 'dim', 'n', 'replay']}
            line.update({k: s['old'][k] for k in ['valid', 's0_clusters', 'order_comparisons']})
            for metric in ['C_raw', 'C_effective', 'A', 'D']:
                line.update({metric + '_old': s['old'][metric], metric + '_new': s['new'][metric], metric + '_delta': s['delta'][metric]})
            writer.writerow(line)
    print(json.dumps(dict(historical_points=len(historical), new_points=len(new), matched_strata=len(matched), snapshot=str(target))))


if __name__ == '__main__':
    main()
