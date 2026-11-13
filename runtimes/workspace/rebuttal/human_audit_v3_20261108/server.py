"""Local, three-reviewer audit service. No LLM labels cross the blind API boundary."""
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse,parse_qs
from collections import Counter
import argparse,csv,hashlib,io,json,os,sqlite3,threading,time,traceback
from prepare import HERE,JUDGE,read,digest,judge_snapshot,AUDIT_JUDGES,diagnostic_targets

LOCK=threading.RLock()
DB=HERE/'audit.sqlite3'

def db():
    connection=sqlite3.connect(DB,timeout=30);connection.row_factory=sqlite3.Row
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,at REAL,reviewer TEXT,assignment TEXT,action TEXT,payload TEXT)')
    return connection

def events():
    with db() as c:return [dict(r)|{'payload':json.loads(r['payload'])} for r in c.execute('SELECT * FROM events ORDER BY id')]

def record(role,aid,action,payload):
    with db() as c:c.execute('INSERT INTO events(at,reviewer,assignment,action,payload) VALUES(?,?,?,?,?)',(time.time(),role,aid,action,json.dumps(payload,ensure_ascii=False)))

def state():
    answers={};adjudications={}
    for e in events():
        if e['action']=='adjudicate':adjudications[e['assignment']]=e
        else:answers.setdefault(e['assignment'],{})[e['action']]=e
    return answers,adjudications

def freeze_labels(bundle):
    path=HERE/'JUDGE_LABELS_FROZEN.json'
    if path.exists():return read(path)
    if any(e['action'] in ['blind','reveal','correction','adjudicate'] for e in events()):raise ValueError('Cannot change labels after committed review started')
    registry=read(JUDGE/'registry.json');snapshots={}
    for task,info in registry.items():
        if info['batch']=='random_pairwise_v3_20261108':snapshots[task]=judge_snapshot(task,info)
    # Refresh diagnostic cases from the completed MiMo lane only.
    # Probability core and independent overlap never depend on LLM labels.
    old_targets=[uid for uid,u in bundle['units'].items() if u['cohort']=='targeted_diagnostic']
    new_targets=diagnostic_targets(bundle,snapshots)
    for aid,a in list(bundle['assignments'].items()):
        if a['cohort']=='targeted_diagnostic':
            bundle['queues'][a['reviewer']].remove(aid);del bundle['assignments'][aid]
    for uid in old_targets:bundle['units'].pop(uid,None)
    for i,item in enumerate(new_targets):
        task=item['task_id'];job_path=JUDGE/'inputs'/(task+'.json');job=read(job_path);info=registry[task]
        bundle['units'][item['id']]=dict(id=item['id'],task_id=task,field=item['field'],input_sha256=job['input_sha256'],job_path=str(job_path),
            source_batch=info['batch'],source_file_sha256=info['input_file_sha256'],characters=sum(len(t.get('thinking') or '')+len(t.get('content') or '') for t in job['turns']),
            cohort='targeted_diagnostic',inclusion_probability=None)
        role=['R1','R2','R3'][i%3];aid=digest([bundle['seed'],role,item['id']])[:20]
        bundle['assignments'][aid]=dict(id=aid,reviewer=role,unit_id=item['id'],duplicate=False,cohort='targeted_diagnostic');bundle['queues'][role].append(aid)
    bundle['target_refresh_at']=time.time();bundle['labels_frozen_at']=time.time()
    (HERE/'TARGET_SELECTION_AT_FREEZE.json').write_text(json.dumps(dict(at=time.time(),old_targets=old_targets,new_targets=[x['id'] for x in new_targets],core_unchanged=True),indent=2)+'\n')
    (HERE/'bundle_private.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
    frozen=dict(at=time.time(),audit_judges=AUDIT_JUDGES,primary_judge='mimo',
        primary_configuration_sha256=read(JUDGE/'manifest.json')['configuration_sha256'],snapshots=snapshots)
    frozen['sha256']=digest(frozen);path.write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n');return frozen

def validate_answer(payload):
    if payload.get('label') not in ['yes','no','uncertain']:raise ValueError('Choose yes/no/uncertain')
    if payload.get('confidence') not in [1,2,3]:raise ValueError('Confidence must be1/2/3')
    if type(payload.get('full_read')) is not bool:raise ValueError('Full-read flag required')
    if payload['label']!='uncertain' and not payload['full_read']:raise ValueError('Unread evidence cannot create a definitive human reference')
    if not str(payload.get('evidence','')).strip():raise ValueError('Evidence or uncertainty reason required')
    if len(payload['evidence'])>12000:raise ValueError('Evidence too long')
    return {k:payload[k] for k in ['label','confidence','full_read','evidence']}|{'client_elapsed_seconds':max(0,min(86400,float(payload.get('elapsed_seconds',0))))}

def unit_public(bundle,assignment):
    unit=bundle['units'][assignment['unit_id']];job=read(Path(unit['job_path']))
    assert hashlib.sha256(Path(unit['job_path']).read_bytes()).hexdigest()==unit['source_file_sha256']
    # The subject model and LLM labels are intentionally absent before reveal.
    rubric=job['prompt'].split('## Your Tasks',1)[-1]
    return dict(id=assignment['id'],field=unit['field'],turns=job['turns'],rubric='## Your Tasks'+rubric,
        input_sha256=job['input_sha256'],characters=unit['characters'],kind=job['kind'])

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*_):pass # Tokens never enter request logs.
    def send(self,value,code=200,mime='application/json; charset=utf-8'):
        raw=value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False).encode()
        self.send_response(code);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(raw)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer')
        self.end_headers();self.wfile.write(raw)
    def identity(self):
        token=self.headers.get('X-Audit-Token','');access=read(HERE/'access_private.json')
        for role,key in access['reviewers'].items():
            if token==key:return role
        if token==access['coordinator']:return 'coordinator'
        raise PermissionError('Reviewer access token required')
    def do_GET(self):
        try:
            route=urlparse(self.path);query=parse_qs(route.query)
            if route.path in ['/','/index.html']:
                return self.send((HERE/'index.html').read_bytes(),mime='text/html; charset=utf-8')
            if route.path=='/api/health':return self.send(dict(ok=True,role='local_human_audit'))
            if route.path.startswith('/report/'):
                report=HERE.parent/'random_pairwise_v3_20261108/reports/gpu2200_20261108_2340'
                relative=route.path[len('/report/'):] or 'index.html';target=(report/relative).resolve()
                if not target.is_relative_to(report.resolve()) or not target.is_file():raise ValueError('Unknown report file')
                mime={'.html':'text/html; charset=utf-8','.png':'image/png','.pdf':'application/pdf','.csv':'text/csv; charset=utf-8','.json':'application/json; charset=utf-8','.md':'text/plain; charset=utf-8','.tex':'text/plain; charset=utf-8'}.get(target.suffix)
                if not mime:raise ValueError('Report source is not a served asset')
                return self.send(target.read_bytes(),mime=mime)
            role=self.identity();bundle=read(HERE/'bundle_private.json');answers,adjudications=state()
            if route.path=='/api/queue':
                if role=='coordinator':
                    byunit={}
                    for aid,a in bundle['assignments'].items():
                        if a['cohort']=='calibration_only':continue
                        byunit.setdefault(a['unit_id'],[]).append((aid,a))
                    pending=[]
                    for unit,assigned in byunit.items():
                        completed=[(aid,a,answers.get(aid,{}).get('blind')) for aid,a in assigned]
                        blind=[e['payload']['label'] for _,_,e in completed if e]
                        need=len(blind)==len(assigned) and (len(set(blind))>1 or 'uncertain' in blind)
                        if need:pending.append(dict(unit_id=unit,completed=unit in adjudications,reviewers=[a['reviewer'] for _,a in assigned],labels=blind))
                    live=read(JUDGE/'AGREEMENT.json') if (JUDGE/'AGREEMENT.json').exists() else {}
                    return self.send(dict(role=role,audit_judges=AUDIT_JUDGES,adjudications=pending,total_events=len(events()),labels_frozen=bool((HERE/'JUDGE_LABELS_FROZEN.json').exists()),live_coverage_all2070={j:live.get('coverage',{}).get(j,{}) for j in AUDIT_JUDGES}))
                queue=[dict(id=aid,number=i+1,field=bundle['units'][bundle['assignments'][aid]['unit_id']]['field'],
                    blind_saved='blind' in answers.get(aid,{}),revealed='reveal' in answers.get(aid,{}),done='correction' in answers.get(aid,{})) for i,aid in enumerate(bundle['queues'][role])]
                return self.send(dict(role=role,queue=queue,labels_frozen=bool((HERE/'JUDGE_LABELS_FROZEN.json').exists()),budget_minutes=60))
            if route.path=='/api/unit':
                aid=query['id'][0];a=bundle['assignments'][aid]
                if a['reviewer']!=role:raise PermissionError('Assignment belongs to another reviewer')
                result=unit_public(bundle,a);saved=answers.get(aid,{})
                if not saved.get('open'):record(role,aid,'open',dict(at=time.time()))
                result['blind']=saved.get('blind',{}).get('payload');result['correction']=saved.get('correction',{}).get('payload')
                if 'reveal' in saved:result['judges']=saved['reveal']['payload']['judges'];result['label_snapshot_sha256']=saved['reveal']['payload']['snapshot_sha256']
                return self.send(result)
            if route.path=='/api/adjudication':
                if role!='coordinator':raise PermissionError('Coordinator only')
                unit=query['unit'][0];u=bundle['units'][unit];job=read(Path(u['job_path']));responses=[]
                assigned=[(aid,a) for aid,a in bundle['assignments'].items() if a['unit_id']==unit]
                if not all('blind' in answers.get(aid,{}) for aid,_ in assigned):raise ValueError('Independent blind reviews still pending')
                for aid,a in assigned:responses.append(dict(reviewer=a['reviewer'],blind=answers[aid]['blind']['payload']))
                return self.send(dict(unit_id=unit,field=u['field'],turns=job['turns'],blind_answers=responses,
                    permitted_adjudicators=[r for r in bundle['queues'] if r not in {a['reviewer'] for _,a in assigned}],adjudication=adjudications.get(unit,{}).get('payload')))
            if route.path=='/api/export':
                if role!='coordinator':raise PermissionError('Coordinator only')
                from analyze_audit import summarize
                ev=events();summary=summarize(bundle,ev,read(HERE/'JUDGE_LABELS_FROZEN.json') if (HERE/'JUDGE_LABELS_FROZEN.json').exists() else None)
                return self.send(dict(summary=summary,events=ev,sample_plan=read(HERE/'SAMPLE_PLAN.json')))
            raise ValueError('Unknown route')
        except PermissionError as exc:self.send(dict(error=str(exc)),403)
        except Exception as exc:self.send(dict(error=str(exc)),400)
    def do_POST(self):
        try:
            if int(self.headers.get('Content-Length',0))>100000:raise ValueError('Request too large')
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('JSON required')
            origin=self.headers.get('Origin')
            if origin and urlparse(origin).netloc!=self.headers.get('Host'):raise PermissionError('Cross-origin request denied')
            payload=json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))));role=self.identity()
            bundle=read(HERE/'bundle_private.json');route=urlparse(self.path).path
            with LOCK:
                answers,adjudications=state()
                if route=='/api/freeze':
                    if role!='coordinator':raise PermissionError('Coordinator only')
                    frozen=freeze_labels(bundle);return self.send(dict(frozen=True,sha256=frozen['sha256'],at=frozen['at']))
                if not (HERE/'JUDGE_LABELS_FROZEN.json').exists():raise ValueError('Coordinator must freeze judge labels before first review')
                if route=='/api/adjudicate':
                    if role!='coordinator':raise PermissionError('Coordinator only')
                    unit=payload['unit_id'];assigned=[(aid,a) for aid,a in bundle['assignments'].items() if a['unit_id']==unit]
                    if not assigned or not all('blind' in answers.get(aid,{}) for aid,_ in assigned):raise ValueError('Blind review pending')
                    actor=payload.get('actor');prior={a['reviewer'] for _,a in assigned}
                    if actor not in bundle['queues'] or actor in prior:raise ValueError('Adjudicator must be the independent third reviewer')
                    answer=validate_answer(payload)|{'actor':actor};record(role,unit,'adjudicate',answer);return self.send(dict(saved=True))
                aid=payload['id'];a=bundle['assignments'][aid]
                if role!=a['reviewer']:raise PermissionError('Assignment belongs to another reviewer')
                saved=answers.get(aid,{})
                if route=='/api/blind':
                    if 'blind' in saved or 'reveal' in saved:raise ValueError('Blind commitment is immutable')
                    record(role,aid,'blind',validate_answer(payload));return self.send(dict(saved=True))
                if route=='/api/reveal':
                    if 'blind' not in saved:raise ValueError('Save independent blind answer before reveal')
                    task=bundle['units'][a['unit_id']]['task_id']
                    peers=[other for other,x in bundle['assignments'].items() if bundle['units'][x['unit_id']]['task_id']==task]
                    if not all('blind' in answers.get(other,{}) for other in peers):raise ValueError('Independent duplicate/calibration blind review pending; continue next blind item first')
                    if 'reveal' not in saved:
                        frozen=read(HERE/'JUDGE_LABELS_FROZEN.json');unit=bundle['units'][a['unit_id']]
                        judge_payload={}
                        for name in AUDIT_JUDGES:
                            v=frozen['snapshots'][unit['task_id']].get(name)
                            if not v:judge_payload[name]=None;continue
                            field=unit['field'];original=v['verdict']
                            block=original['revision'] if field=='revision' else original['leak']['first_turn' if field=='first_turn_leak' else 'following_turn']
                            selected={'revision':block} if field=='revision' else {'leak':{'first_turn' if field=='first_turn_leak' else 'following_turn':block}}
                            judge_payload[name]=dict(response_model=v.get('response_model'),judge_model=v.get('judge_model'),verdict=selected)
                        record(role,aid,'reveal',dict(judges=judge_payload,snapshot_sha256=frozen['sha256']))
                    return self.send(dict(revealed=True))
                if route=='/api/correction':
                    if 'reveal' not in saved:raise ValueError('Reveal before correction')
                    record(role,aid,'correction',validate_answer(payload));return self.send(dict(saved=True))
                raise ValueError('Unknown route')
        except PermissionError as exc:self.send(dict(error=str(exc)),403)
        except Exception as exc:self.send(dict(error=str(exc)),400)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8778);args=parser.parse_args()
    service=ThreadingHTTPServer((args.host,args.port),Handler)
    bundle=read(HERE/'bundle_private.json');db().close();access=read(HERE/'access_private.json')
    links={r:f'http://127.0.0.1:{args.port}/#token={key}' for r,key in access['reviewers'].items()}
    links['coordinator']=f'http://127.0.0.1:{args.port}/#token='+access['coordinator']
    (HERE/'LOCAL_LINKS_PRIVATE.json').write_text(json.dumps(links,indent=2)+'\n');(HERE/'LOCAL_LINKS_PRIVATE.json').chmod(0o600)
    (HERE/'runtime.json').write_text(json.dumps(dict(pid=os.getpid(),host=args.host,port=args.port,at=time.time(),links_file=str(HERE/'LOCAL_LINKS_PRIVATE.json')),indent=2)+'\n')
    print(json.dumps(dict(host=args.host,port=args.port,ready=True)),flush=True)
    service.serve_forever()

if __name__=='__main__':main()
