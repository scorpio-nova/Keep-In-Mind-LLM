"""Meaningful checks: blind boundary, immutable answers, unknown-safe statistics."""
import json,math,sys,tempfile,threading,unittest,urllib.request,urllib.error
from pathlib import Path
import server
from analyze_audit import exact_interval,hypergeom_cdf,summarize,agreement_stats
from prepare import diagnostic_targets

class AuditTests(unittest.TestCase):
    def test_kappa_and_mimo_only_statistics(self):
        s=agreement_stats(dict(TP=3,FP=1,FN=1,TN=3))
        self.assertAlmostEqual(s['agreement'],.75)
        self.assertAlmostEqual(s['cohens_kappa'],.5)
        self.assertIsNone(agreement_stats(dict(TP=8))['cohens_kappa'])
        judge=lambda value:dict(verdict={'leak':{'first_turn':{'detected':value},'following_turn':{'detected':value}},'revision':{'detected':value}})
        unit=dict(task_id='task',field='first_turn_leak',cohort='random_core')
        bundle=dict(scope='test',population_counts={'first_turn_leak':1,'following_turn_leak':0,'revision':0},population_size=1,
            population={'first_turn_leak':[dict(task_id='task')],'following_turn_leak':[],'revision':[]},
            units={'u':unit},assignments={'a':dict(unit_id='u',reviewer='R1')})
        frozen=dict(sha256='test',snapshots={'task':{'mimo':judge(True),'gpt':judge(False),'anthropic':judge(False)}})
        result=summarize(bundle,[dict(action='blind',assignment='a',payload=dict(label='yes'))],frozen)
        self.assertEqual(set(result['judges']),{'mimo'})
        self.assertEqual(result['judges']['mimo']['weighted_agreement'],1)

    def test_targets_ignore_supplementary_judges(self):
        fields=['first_turn_leak','following_turn_leak','revision']
        bundle=dict(seed=1,units={'protected':dict(cohort='random_core')},population={f:[] for f in fields})
        snapshots={}
        for field in fields:
            for i,value in enumerate([True,False,True,False]):
                task=field+str(i);bundle['population'][field].append(dict(id=task,task_id=task,field=field))
                v=dict(verdict={'leak':{'first_turn':{'detected':value},'following_turn':{'detected':value}},'revision':{'detected':value}})
                snapshots[task]={'mimo':v,'gpt':None,'anthropic':None}
        before=diagnostic_targets(bundle,snapshots)
        for v in snapshots.values():v['gpt']={'arbitrary':'changed'};v['anthropic']={'arbitrary':'changed'}
        self.assertEqual(before,diagnostic_targets(bundle,snapshots))
        self.assertEqual(len(before),6)
    def test_finite_population_interval(self):
        self.assertAlmostEqual(hypergeom_cdf(0,100,20,1),.8)
        self.assertEqual(exact_interval(4,4,4),[1,1])
        lower,upper=exact_interval(0,8,190)
        self.assertEqual(lower,0);self.assertGreater(upper,.3)
        lower,upper=exact_interval(8,8,190)
        self.assertEqual(upper,1);self.assertLess(lower,.7)

    def test_blind_api_never_sends_llm_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);old_here,old_db=server.HERE,server.DB
            server.HERE,server.DB=root,root/'audit.sqlite3'
            job=dict(turns=[{'role':'user','content':'choose'},{'role':'assistant','thinking':'A B C','content':'READY'}],
                prompt='## Your Tasks\nOriginal rubric',kind='s0',input_sha256='input')
            job_path=root/'job.json';job_path.write_text(json.dumps(job))
            import hashlib
            unit=dict(id='u',task_id='task',field='first_turn_leak',job_path=str(job_path),characters=8,input_sha256='input',source_file_sha256=hashlib.sha256(job_path.read_bytes()).hexdigest())
            bundle=dict(units={'u':unit},assignments={'a':dict(id='a',reviewer='R1',unit_id='u',cohort='random_core'),'b':dict(id='b',reviewer='R2',unit_id='u',cohort='random_core')},queues={'R1':['a'],'R2':['b'],'R3':[]})
            (root/'bundle_private.json').write_text(json.dumps(bundle));(root/'access_private.json').write_text(json.dumps(dict(reviewers={'R1':'reviewtoken','R2':'other','R3':'third'},coordinator='admin')))
            judge=dict(verdict={'leak':{'first_turn':{'detected':True,'span':'A B C'},'following_turn':{'detected':None,'span':None}},'revision':{'detected':None,'description':None}})
            (root/'JUDGE_LABELS_FROZEN.json').write_text(json.dumps(dict(sha256='frozen',snapshots={'task':{'mimo':judge,'gpt':judge,'anthropic':judge}})))
            service=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler);thread=threading.Thread(target=service.serve_forever,daemon=True);thread.start()
            base='http://127.0.0.1:'+str(service.server_port)
            def call(path,payload=None,key='reviewtoken'):
                req=urllib.request.Request(base+path,data=json.dumps(payload).encode() if payload is not None else None,
                    headers={'X-Audit-Token':key,'Content-Type':'application/json'})
                try:
                    with urllib.request.urlopen(req) as r:return r.status,json.load(r)
                except urllib.error.HTTPError as e:return e.code,json.load(e)
            try:
                code,value=call('/api/unit?id=a');self.assertEqual(code,200);self.assertNotIn('judges',value)
                self.assertNotIn('response_model',json.dumps(value));self.assertNotIn('model',value)
                self.assertEqual(call('/api/reveal',{'id':'a'})[0],400)
                answer=dict(id='a',label='yes',confidence=3,full_read=True,evidence='A B C')
                self.assertEqual(call('/api/blind',answer)[0],200)
                self.assertEqual(call('/api/blind',answer)[0],400)
                self.assertEqual(call('/api/unit?id=a',key='other')[0],403)
                self.assertEqual(call('/bundle_private.json')[0],400)
                self.assertEqual(call('/api/reveal',{'id':'a'})[0],400)
                second=dict(answer,id='b');self.assertEqual(call('/api/blind',second,key='other')[0],200)
                self.assertEqual(call('/api/reveal',{'id':'a'})[0],200)
                code,value=call('/api/unit?id=a');self.assertIn('judges',value)
                self.assertEqual(set(value['judges']),{'mimo'})
                self.assertNotIn('following_turn',value['judges']['mimo']['verdict']['leak']);self.assertNotIn('revision',value['judges']['mimo']['verdict'])
                answer['label']='no';self.assertEqual(call('/api/correction',answer)[0],200)
                _,value=call('/api/unit?id=a');self.assertEqual(value['blind']['label'],'yes');self.assertEqual(value['correction']['label'],'no')
            finally:
                service.shutdown();service.server_close();server.HERE,server.DB=old_here,old_db

if __name__=='__main__':unittest.main()
