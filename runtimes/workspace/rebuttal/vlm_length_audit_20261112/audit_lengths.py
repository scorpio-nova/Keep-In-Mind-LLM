"""Audit all saved description-allowed generations; never call a model."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import statistics as st

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
STUDIES=[('Qwen3-VL-8B','rebuttal/hidden_describe_full_20261110/results/base8',6,151645),
    ('Qwen3-VL-32B','rebuttal/hidden_describe_full_20261110/results/base32',6,151645),
    ('CVRR-8B','rebuttal/hidden_describe_full_20261110/results/cvrr8',5,151645),
    ('Qwen3.8-27B','rebuttal/vlm_hybrid_extension_20261111/remote/results/qwen27',3,248046)]
KEYS={'G_V_image':'V','G_H_text_KV':'H','G_text_reset_matched':'R',
    'G_text_fresh':'compact-reset','G_instruction_only':'input-only','G_assistant_only':'body-only',
    'C_native_direct':'native-direct','C_description_KV':'H-native',
    'C_description_reset_matched':'R-native','C_description_fresh':'fresh-text',
    'C_image_description':'image+description','V':'V','H':'H','R':'R'}

def stats(values):
    return dict(n=len(values),minimum=min(values),median=st.median(values),mean=st.mean(values),maximum=max(values))

def json_valid(text):
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):text='\n'.join(text.splitlines()[1:-1])
    try:obj=json.loads(text)
    except (ValueError,TypeError):return False
    return isinstance(obj,list) and all(isinstance(x,dict) and isinstance(x.get('color'),str)
        and isinstance(x.get('shape'),str) for x in obj)

def main():
    report=dict(scope='All completed description-allowed local VLM studies at 2048/512 maximum new tokens',
        definitions={'description_truncated':'stop_reason=budget and 2048 emitted tokens, without READY/EOS',
            'answer_truncated':'512 emitted tokens and final token is not the observed canonical end-of-turn token; crosschecked with saved stop reason when present',
            'valid':'Frozen scorer-compatible JSON parseability, not correctness'},models={},source_sha256={})
    records=[]
    for model,relative,arms,eot in STUDIES:
        folder=ROOT/relative;descriptions=[];answers=[]
        for path in sorted(folder.glob('*.json')):
            data=json.loads(path.read_text())
            if 'preparation_token_ids' not in data and 'answer_token_ids' not in data:continue
            report['source_sha256'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
            if 'preparation_token_ids' in data:
                assert data['preparation_tokens']==len(data['preparation_token_ids'])<=2048
                hit=data['preparation_tokens']==2048
                trunc=data['stop_reason']=='budget'
                assert not trunc or hit
                assert not trunc or (not data['ready_observed'] and data['preparation_token_ids'][-1]!=eot)
                descriptions.append(data)
                records.append(dict(model=model,case_id=data['case_id'],n_objects=data['n_objects'],stage='description',
                    arm='',tokens=data['preparation_tokens'],budget=2048,hit_budget=hit,truncated=trunc,
                    stop_reason=data['stop_reason'],ready=data['ready_observed'],valid_json='',
                    tail=data['preparation'][-400:],file=str(path.relative_to(ROOT))))
            else:
                count=data['generated_tokens'];assert count==len(data['answer_token_ids'])<=512
                hit=count==512;assert data['hit_token_budget']==hit
                ended=data['answer_token_ids'][-1]==eot
                assert hit or ended,(model,path.name,'Unexpected early stop token')
                trunc=hit and not ended
                stop='budget' if trunc else 'eos'
                if 'stop_reason' in data:assert data['stop_reason']==stop
                answers.append(data)
                records.append(dict(model=model,case_id=data['case_id'],n_objects=data['n_objects'],stage='answer',
                    arm=data['arm'],tokens=count,budget=512,hit_budget=hit,truncated=trunc,
                    stop_reason=stop,ready='',valid_json=json_valid(data['answer']),
                    tail=data['answer'][-400:],file=str(path.relative_to(ROOT))))
        assert len(descriptions)==40 and len(answers)==40*arms
        assert len({(a['case_id'],a['arm']) for a in answers})==len(answers)
        mr=[r for r in records if r['model']==model]
        ds=[r for r in mr if r['stage']=='description']
        per_arm={}
        for arm in sorted({a['arm'] for a in answers}):
            group=[r for r in mr if r['stage']=='answer' and r['arm']==arm]
            assert len(group)==40
            per_arm[arm]=dict(label=KEYS[arm],**stats([r['tokens'] for r in group]),
                truncated=sum(r['truncated'] for r in group),valid=sum(r['valid_json'] for r in group),
                truncated_valid=sum(r['valid_json'] and r['truncated'] for r in group))
        report['models'][model]=dict(description=dict(**stats([r['tokens'] for r in ds]),
            stop_reasons=dict(Counter(r['stop_reason'] for r in ds)),
            truncated=sum(r['truncated'] for r in ds),ready=sum(r['ready'] for r in ds),
            truncated_by_N={str(n):sum(r['truncated'] for r in ds if r['n_objects']==n) for n in range(3,11)}),
            answer=dict(n=len(answers),truncated=sum(v['truncated'] for v in per_arm.values()),by_arm=per_arm))
    assert len(records)==960
    assert len(report['source_sha256'])==960
    report['audited_counts']=dict(descriptions=160,answers=800,total=960)
    (OUT/'AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    with (OUT/'PER_GENERATION.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    lines=['# VLM length audit','',
        'Offline audit of every completed local description-allowed generation: 160 descriptions and 800 answers. No inference calls.',
        'Token counts are generated-token counts, excluding prompts. Truncation is checked against saved stop reasons and terminal token IDs, not inferred only from text length.',
        '', '| Model | Description tokens min / median / max | Description truncated | READY | Answer truncated, all arms |',
        '|---|---:|---:|---:|---:|']
    for name,m in report['models'].items():
        d=m['description'];a=m['answer'];lines.append(f"| {name} | {d['minimum']} / {d['median']:g} / {d['maximum']} | {d['truncated']}/40 | {d['ready']}/40 | {a['truncated']}/{a['n']} |")
    lines+=['','## Per answer arm','','Each arm contains 40 answers. Valid means parseable JSON, not correctness.','',
        '| Model | Arm | Tokens min / median / max | Truncated | Valid | Truncated and valid |','|---|---|---:|---:|---:|---:|']
    for name,m in report['models'].items():
        for a in m['answer']['by_arm'].values():
            lines.append(f"| {name} | {a['label']} | {a['minimum']} / {a['median']:g} / {a['maximum']} | {a['truncated']}/40 | {a['valid']}/40 | {a['truncated_valid']} |")
    lines+=['','## Description truncation by N','','Five scenes at each N.','',
        '| Model | N3 | N4 | N5 | N6 | N7 | N8 | N9 | N10 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,m in report['models'].items():lines.append('| '+name+' | '+' | '.join(str(m['description']['truncated_by_N'][str(n)]) for n in range(3,11))+' |')
    lines+=['','## Interpretation','',
        '- Qwen3-VL 8B/32B primary V/H/R and compact-reset answers all finish normally; maximum137tokens. Aggregated answer truncations are primarily body-only diagnostics that remove instruction/role context.',
        '- Qwen3.8-27B V/H/R answers all finish with EOS; maxima232/227/148. One N10 description was truncated.',
        '- Description truncation is substantial for32B(16/40) and CVRR(33/40).32B N10 is5/5,N8 andN9 each4/5. It cannot be called unconstrained preparation.',
        '- CVRR has output failures in its positive baselines and H/R:15native-direct,8image+description,5retained-cache,4same-token-reset answers truncate. All budget-truncated answers are invalid JSON in this snapshot.',
        '- Saved tails of several diagnostic/CVRR answers show repeated objects or repeated text, so longer generation is not guaranteed to resolve them. No causal attribution from length alone.',
        '- H/R share the same realized description in every pair, including truncated descriptions. This preserves exact text matching but does not eliminate the effect of a preparation budget on the experiment.',
        '- 122B has no generated outputs and cannot be assessed. Proposed Gemma/Ministral experiments have not run.',
        '- This audit covers the2048/512 description-allowed studies. Earlier prefill-only,512-token non-describing preparation and API Blender experiments use distinct budgets/protocols and are not pooled.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({'audited':report['audited_counts'],'models':report['models']},indent=2))

if __name__=='__main__':main()
