"""Protocol checks use synthetic in-memory answers, never real human labels."""
from pathlib import Path
import hashlib,json,unittest,zipfile
from analyze_reviews import analyze,metrics,validate_review
HERE=Path(__file__).resolve().parent

class OfflineTests(unittest.TestCase):
    def test_review_distribution_excludes_all_judge_verdicts(self):
        d=json.loads((HERE/'package/data/samples.json').read_text())
        self.assertEqual(len(d['samples']),30);self.assertEqual(len(d['calibration']),3)
        for item in d['samples']:
            self.assertNotIn('mimo_label',item);self.assertNotIn('answer',item);self.assertNotIn('verdict',item)
            self.assertTrue(item['context_summary']);self.assertTrue(item['objects']);self.assertEqual(item['omissions'],[])
        with zipfile.ZipFile(HERE/'MiMo_human_audit_offline.zip') as z:
            self.assertFalse(any('PRIVATE_REFERENCE' in n or 'access_private' in n or '.sqlite' in n for n in z.namelist()))
            hashes=json.loads(z.read('MiMo_human_audit/FILES_SHA256.json'))
            for name,h in hashes.items():self.assertEqual(hashlib.sha256(z.read('MiMo_human_audit/'+name)).hexdigest(),h)

    def test_source_text_and_original_rubric_are_unchanged(self):
        d=json.loads((HERE/'package/data/samples.json').read_text());ref=json.loads((HERE/'PRIVATE_REFERENCE.json').read_text())
        original=json.loads((HERE/'preflight_versions/0002_prompt_calibration_highlights/package/data/samples.json').read_text())
        self.assertTrue(set((s['id'],s['input_sha256'],s['field']) for s in original['samples']).issubset(set((s['id'],s['input_sha256'],s['field']) for s in d['samples'])))
        from collections import Counter
        self.assertEqual(Counter(s['field'] for s in d['samples']),dict(first_turn_leak=10,following_turn_leak=10,revision=10))
        for f in ['first_turn_leak','following_turn_leak','revision']:self.assertEqual([s['category_index'] for s in d['samples'] if s['field']==f],list(range(1,11)))
        for sample in d['samples']:
            job=json.loads(Path(ref['samples'][sample['id']]['source_job']).read_text())
            self.assertEqual(sample['turns'],job['turns'])
            self.assertEqual(sample['context_summary'],job['prompt'].split('## Transcript',1)[0].strip())
            self.assertEqual(d['original_rubric'].split('## Your Tasks',1)[1].strip(),job['prompt'].split('## Your Tasks',1)[1].split('## Output Format',1)[0].strip())
        formal_initial={json.dumps(s['turns'][:2],sort_keys=True) for s in d['samples']}
        for c in d['calibration']:
            source=ref['calibration_sources'][c['id']];jobfile=HERE.parent/'random_pairwise_v3_gpt_anthropic_20261108/inputs'/(source['task_id']+'.json')
            job=json.loads(jobfile.read_text());self.assertEqual(c['turns'],job['turns'])
            self.assertNotIn(json.dumps(c['turns'][:2],sort_keys=True),formal_initial)
        self.assertEqual(ref['thinking_omissions'],0)

    def test_v2_answers_do_not_require_read_checkbox(self):
        ref=dict(package_id='v2',previous_package_id='v1',samples={'H01':dict(field='revision',input_sha256='hash')})
        value=dict(schema_version='mimo-human-review-v2',package_id='v2',reviewer_id='R1',responses=[dict(question_id='H01',field='revision',input_sha256='hash',label='yes')])
        self.assertEqual(validate_review(value,ref)[1]['H01']['label'],'yes')
        value['responses'][0]['label']='uncertain';self.assertEqual(validate_review(value,ref)[1]['H01']['label'],'uncertain')

    def test_three_independent_reviewers_and_unknowns(self):
        fields=['first_turn_leak','following_turn_leak','revision'];reference=dict(package_id='synthetic',samples={},population_known_mimo_labels={f:100 for f in fields})
        for f in fields:
            for i in range(4):reference['samples'][f+str(i)]=dict(field=f,input_sha256='hash',mimo_label=i%2==0)
        def review(name):return dict(schema_version='mimo-human-review-v1',package_id='synthetic',reviewer_id=name,responses=[dict(question_id=k,field=v['field'],input_sha256='hash',label='yes' if v['mimo_label'] else 'no',full_read=True) for k,v in reference['samples'].items()])
        values=[review(x) for x in ['R1','R2','R3']];result=analyze(values,reference)
        self.assertEqual(result['unique_random_items'],12);self.assertEqual(result['independent_reviewer_assignments'],36)
        self.assertEqual(result['mimo_vs_human']['majority']['weighted_agreement'],1)
        self.assertEqual(result['mimo_vs_human']['majority']['weighted_cohens_kappa'],1)
        for value in values:value['responses'][0]['label']='uncertain';value['responses'][0]['full_read']=False
        result=analyze(values,reference)
        self.assertFalse(result['mimo_vs_human']['majority']['population_estimate_ready'])
        self.assertIsNone(result['mimo_vs_human']['majority']['conservative_95_interval'])
        values[0]['responses'][0]['label']='yes'
        with self.assertRaises(AssertionError):validate_review(values[0],reference)
        with self.assertRaises(AssertionError):analyze([values[1]]*3,reference)

    def test_v3_optional_evidence_never_required_for_main_label(self):
        reference=dict(package_id='synthetic30',samples={},population_known_mimo_labels={f:100 for f in ['first_turn_leak','following_turn_leak','revision']})
        for f in reference['population_known_mimo_labels']:
            for i in range(10):reference['samples'][f+str(i)]=dict(field=f,input_sha256='hash',mimo_label=i%2==0,model_turn_count=4)
        values=[dict(schema_version='mimo-human-review-v3',package_id='synthetic30',reviewer_id=name,responses=[dict(question_id=k,field=v['field'],input_sha256='hash',label='yes' if v['mimo_label'] else 'no',evidence=[]) for k,v in reference['samples'].items()]) for name in ['R1','R2','R3']]
        r=analyze(values,reference);self.assertEqual(r['unique_random_items'],30);self.assertEqual(r['independent_reviewer_assignments'],90);self.assertEqual(r['mimo_vs_human']['majority']['weighted_agreement'],1)
        a=values[0]['responses'][0];a['evidence']=[dict(model_turn=1,channel='thinking',quote='not a real quote',quote_verified=True)]
        r=analyze(values,reference);self.assertEqual(r['mimo_vs_human']['majority']['weighted_agreement'],1);self.assertFalse(r['items'][0]['human_optional_citations']['R1'][0]['quote_verified'])
        a['evidence'][0]['model_turn']=0
        with self.assertRaises(AssertionError):validate_review(values[0],reference)
        a['evidence']=[];a['verdict']={'leak':{'first_turn':{'detected':False,'span':None}}}
        with self.assertRaises(AssertionError):validate_review(values[0],reference)

    def test_kappa_not_raw_accuracy(self):
        s=metrics(dict(TP=3,TN=3,FP=1,FN=1));self.assertEqual(s['agreement'],.75);self.assertEqual(s['cohens_kappa'],.5)
        self.assertIsNone(metrics(dict(TN=4))['cohens_kappa'])

if __name__=='__main__':unittest.main()
