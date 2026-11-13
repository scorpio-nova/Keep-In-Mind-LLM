"""Offline full-cohort integrity checks, separate from the reporting builder."""
from pathlib import Path
import hashlib
import importlib.util
import json
import statistics as st

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]

def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    plan=read(ROOT/'RETRY_PLAN.json')
    data=PROJECT/'rebuttal/hidden_describe_full_20261110/data'
    cases=read(data/'manifest.json')['cases']
    result=read(ROOT/'MERGED_PRIMARY_RESULTS.json')
    spec=importlib.util.spec_from_file_location('independent_frozen',PROJECT/'rebuttal/hidden_full_20261109/score_full.py')
    score=importlib.util.module_from_spec(spec);spec.loader.exec_module(score)
    reports=[];sources={}
    for summary in result['summaries']:
        if not summary['complete']:continue
        key=summary['model'];fresh=ROOT/'remote/results'/key
        if key in ['base8','base32']:old=PROJECT/'rebuttal/hidden_describe_full_20261110/results'/key
        elif key=='qwen27':old=PROJECT/'rebuttal/vlm_hybrid_extension_20261111/remote/results/qwen27'
        else:old=None
        rows=[r for r in result['rows'] if r['model']==key]
        assert len(rows)==120 and len({(r['case_id'],r['arm']) for r in rows})==120
        independent={};extended=[]
        for case in cases:
            cid=case['case_id'];new=cid in plan.get(key,{}).get('descriptions',[]) or old is None
            base=fresh if new else old
            prep_path=base/(cid+'_preparation.json');prep=read(prep_path)
            sources[str(prep_path.relative_to(PROJECT))]=sha(prep_path)
            if new:
                audit=read(base/(cid+('_primary_audit.json' if key in ['base8','base32'] else '_audit.json')))
                assert audit['status']=='audit_passed' and audit['visual_KV_noise_max_abs_logits']==0.
                assert audit.get('source_cache_unchanged',audit.get('source_all_state_unchanged')) is True
                if key in ['gemma31','ministral14']:assert audit['native_matched_schedule_max_abs_logits']==0.
                assert prep['stop_reason'] in ['ready','eos'],'Native context exhaustion cannot masquerade as finished preparation'
                assert audit['image_sha256']==case['image_sha256']
                if old:
                    original=read(old/(cid+'_preparation.json'))
                    tokens=original['preparation_token_ids']
                    assert prep['initial_token_ids']==original['initial_token_ids']
                    assert prep['preparation_token_ids'][:len(tokens)]==tokens
                    assert len(prep['preparation_token_ids'])>len(tokens)
                    extended.append(dict(case_id=cid,old_tokens=len(tokens),new_tokens=prep['preparation_tokens'],stop=prep['stop_reason']))
            truth=read(data/case['ground_truth'])
            gt=[(o['color'],o['shape']) for o in sorted(truth['objects'],key=lambda o:o['pixel_coords'][0])]
            for arm in ['V','H','R']:
                row=next(r for r in rows if r['case_id']==cid and r['arm']==arm)
                path=PROJECT/row['source'];assert path.parent==base
                raw=read(path);scored=score.score(raw['answer'],gt)
                for metric in ['valid_output','object_f1','horizontal_type_pair_f1','exact_ordered_scene']:
                    assert row[metric]==scored[metric]
                if new:assert raw['stop_reason']=='eos'
                sources[row['source']]=sha(path)
                independent[cid,arm]=scored
        for arm in ['V','H','R']:
            values=[100*independent[c['case_id'],arm]['horizontal_type_pair_f1'] for c in cases]
            assert abs(st.mean(values)-summary['arms'][arm]['mean'])<1e-12
            assert abs(st.stdev(values)-summary['arms'][arm]['sd'])<1e-12
        diffs=[100*(independent[c['case_id'],'H']['horizontal_type_pair_f1']-independent[c['case_id'],'R']['horizontal_type_pair_f1']) for c in cases]
        assert abs(st.mean(diffs)-summary['paired_H_minus_R']['mean'])<1e-12
        reports.append(dict(model=key,status='passed',scenes=40,answers=120,extended_descriptions=extended,
            paired_H_minus_R_mean=st.mean(diffs),paired_H_minus_R_sd=st.stdev(diffs),diagnostics_included=False))
    output=dict(status='passed_for_completed_primary_cohorts',snapshot_at_utc=result['snapshot_at_utc'],
            models=reports,sources=sources,independent_unit='scene',dispersion='sample SD, ddof=1')
    (ROOT/'COMPLETED_PRIMARY_AUDIT.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps([dict(model=r['model'],answers=r['answers'],status=r['status']) for r in reports]))

if __name__=='__main__':main()
