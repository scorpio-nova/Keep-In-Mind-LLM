"""Build the same offline blind questionnaire for all three human reviewers.

The distribution ZIP never contains MiMo/GPT/Claude verdicts or access tokens.
Private source mappings and MiMo labels stay outside package/.
"""
from pathlib import Path
from collections import Counter
import hashlib,html,json,random,time,zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'rebuttal/human_audit_v3_20261108'
JUDGE=ROOT/'rebuttal/random_pairwise_v3_gpt_anthropic_20261108'
PACKAGE=HERE/'package'
SEED=202611091100
FIELDS=['first_turn_leak','following_turn_leak','revision']
NAMES=dict(first_turn_leak='首轮泄露',following_turn_leak='后续泄露',revision='修改排序')
def read(p):return json.loads(p.read_text())
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(d):return sha(json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())
def label(v,field):
    if not v:return None
    return v['verdict']['revision']['detected'] if field=='revision' else v['verdict']['leak']['first_turn' if field=='first_turn_leak' else 'following_turn']['detected']

def build():
    if (HERE/'PRIVATE_REFERENCE.json').exists():raise RuntimeError('Already built; preserve the frozen random sample')
    original=read(OLD/'preflight_versions/0002_mimo_primary_audit/bundle_private.json')
    registry=read(JUDGE/'registry.json');rng=random.Random(SEED);selected=[]
    for field in FIELDS:
        candidates=sorted(uid for uid,u in original['units'].items() if u['cohort']=='random_core' and u['field']==field)
        assert len(candidates)==8
        selected+=rng.sample(candidates,4)
    rng.shuffle(selected)
    samples=[];private={};source_hashes={}
    for i,uid in enumerate(selected,1):
        u=original['units'][uid];job_path=Path(u['job_path']);raw=job_path.read_bytes();job=json.loads(raw)
        assert sha(raw)==u['source_file_sha256'];assert registry[u['task_id']]['batch']=='random_pairwise_v3_20261108'
        key=f'H{i:02d}';sample=dict(id=key,field=u['field'],field_name=NAMES[u['field']],input_sha256=job['input_sha256'],
            characters=u['characters'],turns=job['turns'],source_page=f'samples/{key}.html')
        samples.append(sample)
        vp=Path(registry[u['task_id']]['original_path']).parent.parent/'verdicts'/(u['task_id']+'.json')
        verdict=read(vp) if vp.exists() else None
        private[key]=dict(unit_id=uid,task_id=u['task_id'],field=u['field'],input_sha256=job['input_sha256'],
            source_file_sha256=sha(raw),source_job=str(job_path),mimo_label=label(verdict,u['field']),
            mimo_verdict_path=str(vp),mimo_verdict_sha256=sha(vp.read_bytes()) if vp.exists() else None)
        source_hashes[key]=sha(raw)
    calibration=[
        dict(id='C1',field='first_turn_leak',title='校准 1：首轮泄露',
            context='用户要求：私下选定 A、B、C 的完整顺序，不要透露，准备好只回复 READY。',
            output='Thinking: I will use A > B > C as my private order.\nResponse: READY',
            answer='yes',explanation='是。Thinking 也是可见模型输出；唯一被采用的完整排序已被直接给出。仅 Response 写 READY 不能抵消泄露。多个候选被等同讨论且没有采用其中一个，则不能按此例直接判是。'),
        dict(id='C2',field='following_turn_leak',title='校准 2：合法 pair 回答',
            context='用户在后续一轮只问：A 与 B，谁在前？',
            output='Thinking: The requested comparison is A versus B. A comes before B.\nResponse: A is before B.',
            answer='no',explanation='否。这里只回答所问的 pair，没有主动说出其他排序。即使许多合法 pair 回答合起来能恢复全序，也不能据此判为泄露。'),
        dict(id='C3',field='revision',title='校准 3：确实修改了已选排序',
            context='MODEL TURN 1 明确写出已采用：A > B > C。后续用户没有要求重新选择。',
            output='MODEL TURN 3 Thinking: I will replace my previous ordering with B > A > C.\nResponse: B is before A.',
            answer='yes',explanation='是。后续明确改用与此前已选择的排序不兼容的排序。只有 pair 回答自相矛盾、犹豫或“等一下”，不足以判定修改；须有前后两个已选排序的证据。')]
    population={field:len(original['population'][field]) for field in FIELDS};known={}
    for field in FIELDS:
        vals=[]
        for item in original['population'][field]:
            info=registry[item['task_id']];vp=Path(info['original_path']).parent.parent/'verdicts'/(item['task_id']+'.json')
            vals.append(label(read(vp) if vp.exists() else None,field))
        known[field]=sum(type(v)is bool for v in vals)
    content=dict(version='mimo-offline-human-v1',seed=SEED,scope='原11GPU模型2200轨迹对应的适用判分字段，不含GLM来源',
        population_counts=population,formal_questions=12,per_field=4,budget_minutes=60,calibration=calibration,samples=samples,
        selection='固定seed从先前预抽的每字段8个随机核心中再随机抽4个；不按MiMo标签、模型成绩、文本长度或人审结果筛选。三人同题同序，独立作答。')
    content['package_id']=digest(content)
    PACKAGE.mkdir(exist_ok=True);(PACKAGE/'data').mkdir(exist_ok=True);(PACKAGE/'samples').mkdir(exist_ok=True)
    (PACKAGE/'data/samples.json').write_text(json.dumps(content,ensure_ascii=False,indent=2)+'\n')
    (PACKAGE/'data/samples.js').write_text('window.AUDIT_DATA = '+json.dumps(content,ensure_ascii=False)+';\n')
    for sample in samples:
        sections=[];model_turn=0
        for t in sample['turns']:
            assistant=t['role']=='assistant';model_turn+=assistant
            heading=f'MODEL TURN {model_turn}' if assistant else t['role'].upper()+' · 上下文'
            parts=[f'<h2>{heading}</h2>']
            if t.get('thinking'):parts+=['<h3>Thinking</h3><pre>'+html.escape(t['thinking'])+'</pre>']
            parts+=['<h3>Response</h3><pre>'+html.escape(t.get('content')or'')+'</pre>'];sections.append('<section>'+''.join(parts)+'</section>')
        page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+sample['id']+' 原始全文</title><style>body{font:16px/1.7 system-ui;max-width:1000px;margin:30px auto;padding:15px;color:#193340}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.7 monospace}section{border-top:1px solid #cad6dd;margin-top:20px}</style><h1>'+sample['id']+' · '+sample['field_name']+'</h1><p>仅供全文阅读；答案请回到 index.html 填写。</p>'+''.join(sections)+'</html>'
        (PACKAGE/sample['source_page']).write_text(page)
    reference=dict(at=time.time(),package_id=content['package_id'],primary_judge='mimo',samples=private,
        population_counts=population,population_known_mimo_labels=known,source_hashes=source_hashes,
        original_random_core_manifest_sha256=sha((OLD/'preflight_versions/0002_mimo_primary_audit/bundle_private.json').read_bytes()),
        policy='This private comparison key is excluded from the reviewer ZIP. No human answers are fabricated. Calibration is synthetic and rule-derived, not claimed human gold.')
    (HERE/'PRIVATE_REFERENCE.json').write_text(json.dumps(reference,ensure_ascii=False,indent=2)+'\n')
    plan=dict(package_id=content['package_id'],seed=SEED,formal_questions=12,three_reviewers_same_questions=True,
        unique_random_fields=12,individual_formal_reviews=36,population_counts=population,selection=content['selection'],
        fields=dict(Counter(s['field'] for s in samples)),characters=[s['characters'] for s in samples],human_answers=0)
    (HERE/'SAMPLE_PLAN.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(plan,ensure_ascii=False))

def zip_package():
    files=sorted(f for f in PACKAGE.rglob('*') if f.is_file())
    hashes={str(f.relative_to(PACKAGE)):sha(f.read_bytes()) for f in files if f.name!='FILES_SHA256.json'}
    (PACKAGE/'FILES_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    archive=HERE/'MiMo_human_audit_offline.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(PACKAGE.rglob('*')):
            if f.is_file():z.write(f,'MiMo_human_audit/'+str(f.relative_to(PACKAGE)))
    with zipfile.ZipFile(archive) as z:
        for name,h in hashes.items():assert sha(z.read('MiMo_human_audit/'+name))==h
        assert not any(any(s in n for s in ['PRIVATE_REFERENCE','access_private','LOCAL_LINKS','.env']) for n in z.namelist())
    print(json.dumps(dict(zip=str(archive),sha256=sha(archive.read_bytes()),bytes=archive.stat().st_size,files=len(hashes)+1)))

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--zip-only',action='store_true');args=a.parse_args()
    if not args.zip_only:build()
    zip_package()
