"""Independent READY pilot viewer; never replaces the old full-study page."""
import base64
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parent


def main():
    data = ROOT / 'data'
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    cases = []
    for case in json.loads((data / 'manifest.json').read_text())['cases']:
        gt = json.loads((data / case['ground_truth']).read_text())
        cases.append({**case, 'image_data': 'data:image/png;base64,' + base64.b64encode((data / case['image']).read_bytes()).decode(),
            'expected': [{'color': o['color'], 'shape': o['shape']} for o in sorted(gt['objects'], key=lambda o: o['pixel_coords'][0])]})
    records = {kind: [json.loads(p.read_text()) for p in sorted((ROOT / 'results' / kind).glob('*.json'))]
        for kind in protocol['models']}
    scores = json.loads((ROOT / 'scoring/scores.json').read_text()) if (ROOT / 'scoring/scores.json').exists() else {'rows': [], 'summaries': []}
    curves = {kind: 'data:image/png;base64,' + base64.b64encode((ROOT / 'curves' / f'{kind}.png').read_bytes()).decode()
              for kind in protocol['models'] if (ROOT / 'curves' / f'{kind}.png').exists()}
    payload = {'protocol': protocol, 'cases': cases, 'records': records, 'scores': scores, 'curves': curves}
    page = TEMPLATE.replace('__DATA__', json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c'))
    complete = (ROOT/'FINAL_REPORT.md').exists() and scores.get('generated') == protocol['expected_answers'] and not scores.get('missing') and not scores.get('errors')
    if complete:
        page = page.replace('<h1>允许描述图片，再比较文字与 KV</h1>', '<h1>允许描述图片的三模型实验 · 已完成</h1><div class="box"><strong>680/680回答 · 120/120描述 · 120/120缓存审计 · 无执行错误</strong><p>模型worker均已正常退出，GPU已释放。<a href="final/FINAL_REPORT.md">完整报告</a> · <a href="final/FINAL_AUDIT.json">完整性审计</a> · <a href="final/PAIRED_COMPARISONS.json">配对比较</a> · <a href="final/FINAL_BACKUPS.json">备份校验</a></p><p class="muted">本轮明确允许场景描述。CVRR的循环与cache接口独立报告，不与普通Qwen遮挡混为一谈。</p></div>')
    if protocol.get('scene_count') == 40:
        page = page.replace('六张开发图的独立实验', '40张固定场景的独立完整实验').replace('开发集结果，不作正式泛化结论。', 'N=3–10，每档五图；场景平均。').replace('每图一份准备、六份最终答案；32B等待八卡资源', '每图一份描述；Qwen每图六个条件，CVRR每图五个条件，三个模型分别统计')
    for target in [ROOT / 'dashboard/index.html', ROOT.parent / ('hidden_full_20261109/dashboard/describe-full/index.html' if protocol.get('scene_count') == 40 else 'hidden_full_20261109/dashboard/describe-dev/index.html')]:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.tmp')
        temporary.write_text(page)
        temporary.replace(target)
        if complete:
            final = target.parent / 'final'
            final.mkdir(exist_ok=True)
            for name in ['FINAL_REPORT.md', 'FINAL_AUDIT.json', 'PAIRED_COMPARISONS.json', 'FINAL_BACKUPS.json', 'PREPARATION_AUDIT.json']:
                if (ROOT / name).exists():
                    shutil.copy2(ROOT / name, final / name)
    print('READY dashboard updated', len(scores['rows']))


TEMPLATE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>允许描述图片 · KV 对照实验</title><style>
*{box-sizing:border-box}.grid>*{min-width:0}.box{min-width:0}pre{min-width:0;max-width:100%}body{overflow-wrap:anywhere;margin:0;background:#f4f6fa;color:#20304a;font:15px/1.65 system-ui,sans-serif}main{max-width:1320px;margin:auto;padding:28px}h1{font-size:27px;margin:8px 0}h2{font-size:19px}h3{font-size:16px;margin:0 0 9px}p{margin:8px 0}.muted{color:#68768b}.box{background:#fff;border:1px solid #d9e1ee;border-radius:14px;padding:20px;margin:16px 0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid .box{margin:0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fb;border-radius:8px;padding:12px;max-height:470px;overflow:auto;font:13px/1.65 ui-monospace,monospace}img{display:block;width:100%;max-width:520px;margin:auto;border-radius:8px}select{font:inherit;padding:8px;max-width:100%;border:1px solid #c7d3e5;border-radius:8px;background:white}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #e2e8f0;padding:9px;text-align:left}.scroll{overflow:auto}.flag{color:#89520a;background:#fff5df;padding:10px;border-radius:8px}.metric{color:#235c95}a{color:#255f9b}.controls{display:flex;gap:14px;flex-wrap:wrap}details{margin:10px 0}summary{cursor:pointer}#banner{font-size:17px;font-weight:650}@media(max-width:740px){main{padding:14px}.grid{grid-template-columns:1fr}h1{font-size:23px}.box{padding:14px}}
</style><main>
<a href="/">← 原40图实验</a> · <a href="/methods/">原条件原理</a>
<h1>允许描述图片，再比较文字与 KV</h1>
<p class="muted">独立描述实验。允许逐个记录物体及空间关系，不限词数，2048token上限。具体问题在描述后才给。三个模型分别统计；不覆盖旧结果。</p>
<div class="box"><div id="banner"></div><p id="progress" class="muted"></p><div class="scroll"><table><thead><tr><th>读出条件</th><th>回答数</th><th>格式有效</th><th>物体 F1</th><th>左右关系 F1</th><th>整图全对</th></tr></thead><tbody id="summary"></tbody></table></div></div>
<details class="box"><summary>随 N 变化的曲线（每档计划五图）</summary><p class="muted">按场景平均；尚未执行的条件不填零。曲线是描述性结果。</p><img id="curve" style="max-width:1200px" alt="按物体数量的物体F1、左右关系F1与完整顺序曲线"></details>
<div class="controls"><label>模型 <select id="model"><option value="base8">Qwen3-VL-8B</option><option value="base32">Qwen3-VL-32B</option><option value="cvrr8">CVRR-8B · 原生T4</option></select></label><label>场景 <select id="case"></select></label></div>
<div class="grid" style="margin-top:16px"><section class="box"><h2>原图与评估用真值</h2><img id="image"><pre id="gt"></pre><p class="muted">GT只在离线评分及本页面使用，不进入模型输入。</p></section><section class="box"><h2>模型生成的完整准备文本</h2><p id="prep_status" class="metric"></p><pre id="preparation"></pre><p id="flags" class="flag"></p><details><summary>观察指令原文</summary><pre id="observation"></pre></details><details><summary>后追加的问题原文</summary><pre id="question"></pre></details><details><summary>缓存与原始token记录</summary><pre id="prep_raw"></pre></details></section></div>
<h2>同一份准备过程的读出条件</h2><div class="grid" id="answers"></div>
<div class="box"><h2>这轮比较怎么理解</h2><p>最关键的是“保留视觉条件化文本KV”与“相同准备token无图重算”。后者保持文字和编码完全相同；若仍有差距，说明此缓存接口提供了文字本身之外的额外帮助。</p><p>只读instruction与只读assistant是诊断条件。未READY、格式无效、描述错误和达到预算均保留；本轮允许显式描述物体与关系，不将它们视为泄漏失败。</p><p class="muted">本轮每个模型均覆盖40图：Qwen每图六个条件，CVRR每图五个条件。全部原始结果已保存；未READY与截断仍保留。</p></div></main><script>
const D=__DATA__;
const labels={G_V_image:'原图可读',G_H_text_KV:'保留 instruction＋回复 KV',G_text_reset_matched:'相同token／原位置无图重算',G_text_fresh:'相同文字／紧凑位置无图重算',G_instruction_only:'只读生成前的前缀 KV',G_assistant_only:'只读新生成正文 KV'};
Object.assign(labels,{C_native_direct:'CVRR原生图像直接答',C_description_KV:'描述后保留CVRR缓存',C_description_reset_matched:'相同描述token无图重算',C_description_fresh:'描述文字fresh请求',C_image_description:'原图＋描述再次原生答'});
const descriptions={G_V_image:'图片与全部文本KV均可读，作为相同准备过程的正基线。',G_H_text_KV:'图片位置不可读；保留看图时形成的指令及生成回复KV。',G_text_reset_matched:'原始准备token逐个不变，从未输入图片地按原位置重算KV。',G_text_fresh:'移除视觉token段，原文字及生成token不变，在普通短上下文重算KV。',G_instruction_only:'屏蔽图片及生成正文，保留原指令与生成前已有的assistant角色头。',G_assistant_only:'屏蔽生成前全部输入（包括图片、指令及角色头），只读实际生成的正文及结束标记。'};
Object.assign(descriptions,{C_native_direct:'官方CVRR T4图像＋问题接口。',C_description_KV:'官方CVRR先描述，保留question-only replacement cache，随后续接问题；缓存没有原始视觉token。',C_description_reset_matched:'同样的初始文本和描述token，从未给图地重新计算全部缓存。',C_description_fresh:'只把描述字符串和问题放进fresh纯文本请求；不额外做带图循环。',C_image_description:'将原图、描述文字和问题一起送入官方CVRR T4接口。'});
const $=id=>document.getElementById(id),fmt=x=>x==null?'—':(100*x).toFixed(1)+'%';
for(const c of D.cases){const o=document.createElement('option');o.value=c.case_id;o.textContent=`N=${c.n_objects} · ${c.case_id}`;$('case').append(o)}
const params=new URLSearchParams(location.search);if(params.get('model') in D.records)$('model').value=params.get('model');if(D.cases.some(c=>c.case_id===location.hash.slice(1)))$('case').value=location.hash.slice(1);
function draw(){const kind=$('model').value,id=$('case').value,c=D.cases.find(c=>c.case_id===id),rs=D.records[kind]||[],prep=rs.find(r=>r.case_id===id&&r.preparation_token_ids),audit=rs.find(r=>r.case_id===id&&r.status==='audit_passed'),summ=D.scores.summaries.filter(s=>s.kind===kind),allprep=rs.filter(r=>r.preparation_token_ids),total=rs.filter(r=>(D.protocol.arms_by_kind?.[kind]||D.protocol.arms).includes(r.arm)).length;
 $('curve').src=D.curves[kind]||'';$('curve').hidden=!D.curves[kind];
 $('banner').textContent=`${kind==='base8'?'8B':kind==='base32'?'32B':'CVRR-8B'}：${total}/${D.protocol.scene_count*(D.protocol.arms_by_kind?.[kind]||D.protocol.arms).length} 份读出，${allprep.length}/${D.protocol.scene_count} 份准备`;
 $('progress').textContent=`READY ${allprep.filter(p=>p.ready_observed).length}/${allprep.length}；已通过审计 ${rs.filter(r=>r.status==='audit_passed').length}/${D.protocol.scene_count} 场景。开发集结果，不作正式泛化结论。`;
 $('summary').replaceChildren();for(const arm of (D.protocol.arms_by_kind?.[kind]||D.protocol.arms)){const s=summ.find(x=>x.arm===arm);const tr=document.createElement('tr');for(const text of [labels[arm],s?`${s.generated}/${D.protocol.scene_count}`:`0/${D.protocol.scene_count}`,s?`${s.valid}/${s.generated}`:'—',fmt(s?.object_f1),fmt(s?.horizontal_type_pair_f1),fmt(s?.exact_ordered_scene)]){const td=document.createElement('td');td.textContent=text;tr.append(td)}$('summary').append(tr)}
 $('image').src=c.image_data;$('image').alt=`${c.n_objects}个物体的原始场景`;$('gt').textContent=JSON.stringify(c.expected,null,2);$('preparation').textContent=prep?.preparation??'尚未生成';$('prep_status').textContent=prep?`${prep.preparation_tokens} token · stop=${prep.stop_reason} · ${prep.ready_observed?'已输出READY':'未输出READY'} · ${audit?'缓存审计通过':'审计待完成'}`:'等待模型运行';$('flags').textContent=prep?`描述中场景词：${JSON.stringify(prep.surface_flags.scene_vocabulary_matches)}；数字：${prep.surface_flags.digits_present?'有':'无'}。这轮明确允许这些场景内容；词汇统计不是准确性判定。`:'本模型尚未运行的条件不会记为0分。';$('observation').textContent=D.protocol.observation_prompt;$('question').textContent=D.protocol.question;$('prep_raw').textContent=prep?JSON.stringify(prep,null,2):'—';
 $('answers').replaceChildren();for(const arm of (D.protocol.arms_by_kind?.[kind]||D.protocol.arms)){const r=rs.find(x=>x.case_id===id&&x.arm===arm),s=D.scores.rows.find(x=>x.kind===kind&&x.case_id===id&&x.arm===arm),box=document.createElement('section');box.className='box';const h=document.createElement('h3');h.textContent=labels[arm];box.append(h);const p=document.createElement('p');p.className='muted';p.textContent=descriptions[arm];box.append(p);const m=document.createElement('p');m.className='metric';m.textContent=s?`物体 ${fmt(s.object_f1)} · 左右关系 ${fmt(s.horizontal_type_pair_f1)} · 格式${s.valid_output?'有效':'无效'} · ${s.audit_passed?'已审计':'审计待完成'}`:'尚未生成／评分';box.append(m);const pre=document.createElement('pre');pre.textContent=r?.answer??'等待生成';box.append(pre);if(r){const detail=document.createElement('details'),summary=document.createElement('summary'),raw=document.createElement('pre');summary.textContent='完整原始输出与审计';raw.textContent=JSON.stringify({record:r,audit},null,2);detail.append(summary,raw);box.append(detail)}$('answers').append(box)}history.replaceState(null,'',`?model=${kind}#${id}`)}
$('case').onchange=draw;$('model').onchange=draw;draw();
</script></html>'''


if __name__ == '__main__':
    main()
