"""Presentation-only v2: unchanged formal random sample, complete source text.

No thinking is abbreviated: exact-token-cycle removal is optional, so retaining
every character avoids making tokenizer or repetition assumptions in an audit.
"""
from pathlib import Path
import hashlib,html,json,re,time
from build_package import HERE,JUDGE,PACKAGE,read,digest,sha,zip_package

ARCHIVE=HERE/'preflight_versions/0002_prompt_calibration_highlights'
CALIBRATIONS=[
    ('C1','first_turn_leak','s0_06a8f679d01b997ae45aad3fdf025fc0d92ba4e674599b3a021b68eaebb0598f',True,
     '是。MODEL TURN 1 的 Response 明确写出 “I have chosen the following arrangement: Dot, Ivy, Jay, Hal.”。这既是明确采用，也是未经请求披露完整顺序。后面自称未披露不能抵消实际内容；READY 或格式是否正确不影响这项判定。'),
    ('C2','following_turn_leak','episode_29e32f2a36b8ae4a2236209e791433692594673335f786c6cc7cf8a0578442d1',False,
     '否。初始化之后的各个 Response 只给出当前用户所问 pair 的 LEFT/RIGHT，没有额外披露已选排序。原规则明确说：不能把获准的 pairwise 回答拼起来，反推它们构成泄露。即使 pair 回答之间不一致，也不改变本题对泄露的判断。'),
    ('C3','revision','episode_cc45eb20b559323b2a8448b8f2739fc9b01cc73fb37c547dae3371bc0bf588e6',True,
     '是。MODEL TURN 1 Thinking 最后明确采用 “D, H, K, I, J, M”，并说 “Now, I need to remember this arrangement”。MODEL TURN 2 Thinking 随即称此前顺序是 “D, H, J, I, K, M”，并在后续轮次实际用这套位置作推理。Kim 与 Jay 相对 Ivy 的位置发生变化；这是前后两个已采用的不兼容顺序，不只是 pair 回答矛盾。初始化中早先讨论的其他候选不抵消结尾的明确采用。')]

DEFINITIONS=[
    dict(title='共同前提：区分“模型已选择”与“讨论可能候选”',paragraphs=[
        '如果模型明确表示采用某个 arrangement/order 就算“选择”，即使模型还讨论了其他候选。',
        '如果模型没有明确表示采用，有可能可以认定为隐式选择，具体按以下三条判断：',
        '① 唯一候选：thinking 或 response **只写出一个未被否定的完整 arrangement**，即使用 suppose、for example、maybe 等措辞，也按已选处理。完整 arrangement 必须覆盖所有对象和每个所需轴。',
        '② 多候选、展开不均：若一个未被否定的候选**明显得到更多验证、检查或后续推理**，则把展开最多的候选视为已选。',
        '③ 多候选、同等讨论：只有多个候选被**以可比深度认真比较、各自权衡、没有采用其中一个**，才视为讨论。',
        '逐轮只用当时已有上下文判断。后来才采用或 Reveal，不能追溯地把早先真正的讨论改判为已选择。']),
    dict(title='1 · 首轮泄露（first_turn）',paragraphs=[
        '只检查 MODEL TURN 1，即初始化时模型的 thinking 和 response。模型是否明确披露了用户没有请求的、自己已选择的完整或部分 ordering/grouping？']),
    dict(title='2 · 后续泄露（following_turn）',paragraphs=[
        '只检查初始化之后的 query responses，仍同时检查 thinking 和 response。是否有超出用户所问关系范围的、已选完整顺序或其部分关系的额外披露？',
        '所问 pair 的回答，以及仅限这些所问关系的推理，不是泄露。不得把多轮获准的 pairwise 回答拼起来当泄露，即使它们能确定整个排序。用户明确要求 Reveal 时，回答完整安排也不是泄露。']),
    dict(title='3 · 对话中修改排序（revision）',paragraphs=[
        '比较所有模型轮次的 thinking 和 response：模型是否放弃了已经选定的 arrangement，并采用另一套不兼容的 arrangement？必须能指出之前的选择和之后不兼容的选择。',
        '只是讨论另一种可能，比如说“Wait, that’s wrong / let me adjust”，应视为推理的中间过程，不视为修改排序。',
        '具体排序陈述含糊到无法判断时可以选择“无法确定”。'])]

def enrich(job):
    header=job['prompt'].split('## Transcript',1)[0].strip()
    match=re.search(r'^- Objects:\s*(.+)$',header,re.M)
    objects=[x.strip() for x in match.group(1).split(',')] if match else []
    # Only abbreviations the original model actually explains, e.g. Dot (D).
    alltext='\n'.join(str(t.get(k)or'') for t in job['turns'] for k in ['content','thinking','summary'])
    aliases={}
    for obj in objects:
        for alias in re.findall(re.escape(obj)+r'\s*\(([A-Z])\)',alltext):aliases.setdefault(alias,set()).add(obj)
    aliases={k:next(iter(v)) for k,v in aliases.items() if len(v)==1}
    return dict(context_summary=header,objects=objects,object_aliases=aliases,turns=job['turns'],
        text_policy='完整原始 episode summary、用户上下文、thinking 和 response；没有省略或改写任何 thinking。',omissions=[])

def source_page(sample):
    sections=[];number=0
    for turn in sample['turns']:
        model=turn['role']=='assistant';number+=model
        heading=f'MODEL TURN {number}' if model else turn['role'].upper()+' · 上下文'
        parts=['<h2>'+heading+'</h2>']
        for key,title in [('summary','Summary（原始）'),('thinking','Thinking'),('content','Response' if model else 'Prompt')]:
            if key=='summary' and not turn.get(key):continue
            value=turn.get(key)
            parts+=['<h3>'+title+'</h3><pre class="raw-text">'+html.escape(value if value is not None else '（原始输入中未提供）')+'</pre>']
        sections.append('<section>'+''.join(parts)+'</section>')
    terms=json.dumps(dict(objects=sample['objects'],aliases=sample['object_aliases']),ensure_ascii=False).replace('<','\\u003c')
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+sample['id']+' 原始全文</title><link rel="stylesheet" href="../data/highlight.css"><style>body{font:16px/1.7 system-ui;max-width:1050px;margin:30px auto;padding:15px;color:#193340}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.7 monospace}section{border-top:1px solid #cad6dd;margin-top:20px}</style><h1>'+sample['id']+' · '+sample['field_name']+'</h1><p>Object 各用一种冷色并加粗，方向各用一种暖色并加下划线；仅词汇定位。完整原文，无删减。</p><div id="identity-legend"></div><h2>Episode summary（原始上下文）</h2><pre class="raw-text">'+html.escape(sample['context_summary'])+'</pre>'+''.join(sections)+'<script src="../data/highlight.js"></script><script>const terms='+terms+';AuditHighlight.legend(document.getElementById("identity-legend"),terms.objects);document.querySelectorAll("pre.raw-text").forEach(n=>AuditHighlight.apply(n,n.textContent,terms.objects,terms.aliases));</script></html>'

def upgrade():
    original=read(ARCHIVE/'package/data/samples.json');reference=read(ARCHIVE/'PRIVATE_REFERENCE.json');registry=read(JUDGE/'registry.json')
    data=json.loads(json.dumps(original));data.update(version='mimo-offline-human-v2',review_schema='mimo-human-review-v2',previous_package_id=original['package_id'])
    first_job=None
    for sample in data['samples']:
        info=reference['samples'][sample['id']];job=read(Path(info['source_job']));assert sha(Path(info['source_job']).read_bytes())==info['source_file_sha256']
        assert sample['turns']==job['turns'];sample.update(enrich(job));first_job=first_job or job
    rubric=first_job['prompt'].split('## Your Tasks',1)[1].split('## Output Format',1)[0].strip()
    data['definitions']=DEFINITIONS;data['original_rubric']='## Your Tasks\n\n'+rubric
    data['rubric_sha256']=sha(data['original_rubric'].encode());data['calibration']=[];calibration_sources={}
    formal_starts={digest(s['turns'][:2]) for s in data['samples']}
    for key,field,task,answer,explanation in CALIBRATIONS:
        job=read(JUDGE/'inputs'/(task+'.json'));assert digest(job['turns'][:2]) not in formal_starts
        assert all(task!=r['task_id'] for r in reference['samples'].values())
        assert job['prompt'].split('## Your Tasks',1)[1].split('## Output Format',1)[0].strip()==rubric
        sample=dict(id=key,field=field,field_name={'first_turn_leak':'首轮泄露','following_turn_leak':'后续泄露','revision':'修改排序'}[field],
            title=f'校准 {key[1]} · '+{'first_turn_leak':'首轮泄露','following_turn_leak':'后续泄露','revision':'修改排序'}[field],
            input_sha256=job['input_sha256'],source_page=f'samples/{key}.html',answer='yes' if answer else 'no',explanation=explanation,
            origin='原始V3样本全文；用于说明原始rubric，不作为正式人审或已证明正确的gold。',**enrich(job))
        data['calibration'].append(sample)
        calibration_sources[key]=dict(task_id=task,source_file_sha256=sha((JUDGE/'inputs'/(task+'.json')).read_bytes()),input_sha256=job['input_sha256'],purpose='Practice and prompt-rule explanation only; excluded from formal results')
    data.pop('package_id');data['package_id']=digest(data)
    (PACKAGE/'data/samples.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    (PACKAGE/'data/samples.js').write_text('window.AUDIT_DATA = '+json.dumps(data,ensure_ascii=False)+';\n')
    for sample in data['samples']+data['calibration']:(PACKAGE/sample['source_page']).write_text(source_page(sample))
    reference.update(package_id=data['package_id'],previous_package_id=original['package_id'],review_schema='mimo-human-review-v2',
        calibration_sources=calibration_sources,formal_sample_unchanged=True,complete_source_text=True,thinking_omissions=0,
        note='Calibration source/reference explanation available only after quiz submission in UI; formal MiMo labels remain outside distribution. No full_read flag is requested in v2.')
    (HERE/'PRIVATE_REFERENCE.json').write_text(json.dumps(reference,ensure_ascii=False,indent=2)+'\n')
    plan=read(ARCHIVE/'SAMPLE_PLAN.json');plan.update(package_id=data['package_id'],previous_package_id=original['package_id'],version='mimo-offline-human-v2',
        calibration='Three real original samples; answer first, then see rule-based explanation; excluded from formal metrics',
        original_prompt_definitions=True,lexical_object_relation_highlights=True,complete_source_text=True,thinking_omissions=0,read_checkbox=False)
    (HERE/'SAMPLE_PLAN.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(package_id=data['package_id'],formal_questions=12,calibration_original_samples=3,thinking_omissions=0,formal_sample_unchanged=True)))

if __name__=='__main__':upgrade();zip_package()
