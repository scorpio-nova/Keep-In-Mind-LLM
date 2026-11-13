"""Offline scoring only; same frozen typed-horizontal metric as previous studies."""
from pathlib import Path
import argparse
import importlib.util
import json
import statistics as st
from run_hybrid import save


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args()
    p=json.loads((args.root/'protocol.json').read_text());data=Path(p['data_root'])
    spec=importlib.util.spec_from_file_location('frozen_scorer',args.root/'frozen_score.py')
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    cases=json.loads((data/'manifest.json').read_text())['cases'];rows=[]
    for name in p['models']:
        for c in cases:
            audit=args.root/'results'/name/(c['case_id']+'_audit.json')
            assert audit.exists() and json.loads(audit.read_text())['status']=='audit_passed',str(audit)
            gt=json.loads((data/c['ground_truth']).read_text())
            expected=[(o['color'],o['shape']) for o in sorted(gt['objects'],key=lambda o:o['pixel_coords'][0])]
            for arm in ['V','H','R']:
                f=args.root/'results'/name/(c['case_id']+'_'+arm+'.json')
                if not f.exists():continue
                r=json.loads(f.read_text());rows.append(dict(model=name,case_id=c['case_id'],n_objects=c['n_objects'],arm=arm,
                    **scorer.score(r['answer'],expected)))
    assert len(rows)==p['expected_answers']==240, len(rows)
    assert len({(r['model'],r['case_id'],r['arm']) for r in rows})==240
    assert not list((args.root/'results').glob('*/*_error.json')), 'Inspect retained execution errors before final scoring'
    summary=[]
    for name in p['models']:
        for arm in ['V','H','R']:
            rs=[r for r in rows if r['model']==name and r['arm']==arm]
            if not rs:continue
            v=[100*r['horizontal_type_pair_f1'] for r in rs if r['horizontal_type_pair_f1'] is not None]
            summary.append(dict(model=name,arm=arm,n=len(rs),valid=sum(r['valid_output'] for r in rs),
                mean_relation_f1=st.mean(v),sd_relation_f1=st.stdev(v) if len(v)>1 else None))
    contrasts=[]
    for name in p['models']:
        idx={(r['case_id'],r['arm']):r for r in rows if r['model']==name}
        ids=[c['case_id'] for c in cases if (c['case_id'],'H') in idx and (c['case_id'],'R') in idx]
        if ids:
            v=[100*(idx[c,'H']['horizontal_type_pair_f1']-idx[c,'R']['horizontal_type_pair_f1']) for c in ids]
            contrasts.append(dict(model=name,n=len(v),mean_H_minus_R_pp=st.mean(v),sd_paired_difference_pp=st.stdev(v) if len(v)>1 else None))
    save(args.root/'scoring/scores.json',dict(generated=len(rows),planned=240,rows=rows,summaries=summary,paired=contrasts))
    print(json.dumps(dict(generated=len(rows),summaries=summary,paired=contrasts)))


if __name__=='__main__':main()
