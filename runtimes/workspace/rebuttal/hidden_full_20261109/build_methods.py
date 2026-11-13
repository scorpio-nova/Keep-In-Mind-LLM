"""Build a standalone explanation from executed source and checkpoint evidence."""
import base64
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
PREVIOUS=ROOT.parent/'hidden_visual_memory_20261109'


def snippet(path,start,end,title):
    lines=path.read_text().splitlines()
    return {'title':title,'file':str(path.relative_to(REPO)),'absolute':str(path),
        'start':start,'end':end,'code':'\n'.join(lines[start-1:end]),
        'numbered':'\n'.join(f'{i:>4}  {lines[i-1]}' for i in range(start,end+1)),
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def locate(path,begin,end,title):
    lines=path.read_text().splitlines()
    a=next(i for i,l in enumerate(lines) if begin in l)
    b=next(i for i,l in enumerate(lines[a+1:],a+1) if end in l)
    return snippet(path,a+1,b+1,title)


def main():
    full=ROOT/'run_full.py';helper=PREVIOUS/'test_qwen_state_retention.py'
    cvrr_helper=PREVIOUS/'test_cvrr_closed_recurrence.py'
    native=PREVIOUS/'sources/qwen3vl_transformers_4_57_6.py'
    cvrr=PREVIOUS/'sources/cvrr_hf_qwen3_release.py'
    codes={
        'prefill':locate(full,'def snapshot(case','return result','观察阶段：只做 prefill，存逐层 KV'),
        'readout':locate(helper,'def readout(model','def main():','分叉读出：复制缓存、遮挡、生成第一个及后续 token'),
        'swap':locate(helper,'def replace_text','class AttentionAudit:','把每层非视觉位置的 K 和 V 换成图 B 的缓存'),
        'fresh':locate(full,'def fresh(text','errors = []','fresh：不给 past_key_values，以新文本重新编码'),
        'note':locate(full,'elif arm == "T_fresh_note":','record.update(status="generated"','文字通道：看图写记录，然后只传记录和问题'),
        'reset':locate(full,'if reset:','return result','位置匹配重置：保留 token ID 和 M-RoPE，只屏蔽视觉键'),
        'dispatch':locate(full,'elif arm in ["V_image"','elif arm == "R_fresh_text":','六条件中的 V/H/swap/reset 如何选缓存'),
        'qkv':snippet(native,426,438,'模型内部：每层先投影 Q/K/V，再更新该层缓存'),
        'attention':snippet(native,152,163,'模型内部：mask 加到 attention logits，softmax 后再乘 V'),
        'deepstack':snippet(native,850,868,'模型内部：前三个文本层后可注入 DeepStack 视觉特征'),
        'audit':locate(helper,'class AttentionAudit:','def readout(model','每层 forward hook：检查视觉位置 attention 是否为零'),
        'cvrr_mask':locate(cvrr_helper,'def layer_range(tm','handle = tm.layers[cell_index]','闭眼循环：R1 之后屏蔽视觉键，并禁用 DeepStack 参数'),
        'cvrr_native':snippet(cvrr,1990,2058,'CVRR 源码：R1 原生融合，后续共享层循环，beta=0.5 更新'),
        'cvrr_final':snippet(cvrr,1336,1368,'CVRR 源码：本检查点 visual_cumulative_recurrence=True，读出最终 R_T'),
        'cvrr_prefill':snippet(cvrr,2747,2755,'CVRR 源码：多模态视觉分支与纯文本缓存分支分开运行'),
        'cvrr_depth':locate(full,'steps = int(arm[1])','del cache, upper, first, ids, audit','循环条件：设置 T，核对 R1 hash 与纯文本缓存长度'),
    }
    configs=json.loads((ROOT/'methods_sources/MODEL_CONFIG_EVIDENCE.json').read_text())
    models={}
    for key,folder in [('base8','Qwen__Qwen3-VL-8B-Instruct'),('base32','Qwen__Qwen3-VL-32B-Instruct')]:
        models[key]=configs[folder]['config']
    cvrr_config=configs['cvrr_source_config']['config']
    assert cvrr_config['visual_cumulative_recurrence'] is True
    chosen='339501611d44baa3'
    paths=list((ROOT/'results/base8').glob(chosen+'_H_text_KV.json'))
    if not paths:paths=list((ROOT/'results/base8').glob('*_H_text_KV.json'))[:1]
    assert paths,'Need a real saved case to anchor token layout'
    record=json.loads(paths[0].read_text());chosen=record['case_id']
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    case=next(c for c in manifest['cases'] if c['case_id']==chosen)
    gt=json.loads((ROOT/'data'/case['ground_truth']).read_text())
    real={'case_id':chosen,'n_objects':case['n_objects'],
        'image':'data:image/png;base64,'+base64.b64encode((ROOT/'data'/case['image']).read_bytes()).decode(),
        'prefix_tokens':record['prefix_token_ids'],'visual_positions':record['visual_token_positions'],
        'expected':[{'color':o['color'],'shape':o['shape']} for o in sorted(gt['objects'],key=lambda o:o['pixel_coords'][0])],
        'arms':{}}
    for arm in ['V_image','H_text_KV','R_fresh_text','T_fresh_note','H_swap','H_reset_matched']:
        p=ROOT/'results/base8'/f'{chosen}_{arm}.json'
        if p.exists():real['arms'][arm]=json.loads(p.read_text())
    p=ROOT/'results/base8'/f'{chosen}_note.json'
    if p.exists():real['note']=json.loads(p.read_text())
    protocol=json.loads((ROOT/'protocol.json').read_text())
    payload={'built_at':datetime.now().astimezone().isoformat(),'models':models,'cvrr_config':cvrr_config,
        'codes':codes,'case':real,'protocol':protocol,
        'observation':'Observe the objects and their spatial arrangement. Retain the scene internally for a later question. Do not write a scene description, scratchpad, or answer now.',
        'question':record['question']}
    output=ROOT/'dashboard/methods';output.mkdir(parents=True,exist_ok=True)
    html=(ROOT/'methods_template.html').read_text().replace('__METHODS_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    (output/'index.html').write_text(html)
    evidence=ROOT/'methods_sources/SOURCE_INDEX.json'
    evidence.write_text(json.dumps({k:{p:v[p] for p in ['file','start','end','sha256']} for k,v in codes.items()},indent=2))
    print(output/'index.html')


if __name__=='__main__':main()
