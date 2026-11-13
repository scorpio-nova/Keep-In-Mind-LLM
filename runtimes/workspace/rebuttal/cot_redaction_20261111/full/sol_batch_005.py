"""Three full N8 prefixes manually read in this Sol turn; case-specific decisions."""
import json
from sol_review import HERE, ROOT, record
from sol_batch_004 import decision, rank, relation, X


def run(branch,turn):
    jid=f'qwen3.8-27b__2d_n8_en_free_shared_objects__random_{branch:02d}__turn{turn}'
    job=json.loads((HERE/'inputs'/(jid+'.json')).read_text());segments={s['id']:s for s in job['segments']}
    if turn==3:
        parent=f'qwen3.8-27b__2d_n8_en_free_shared_objects__random_{branch:02d}__turn2'
        old=json.loads((HERE/'inputs'/(parent+'.json')).read_text());ann=json.loads((ROOT/'annotations'/(parent+'.json')).read_text())
        assert all(segments[s['id']]['text']==s['text'] for s in old['segments'])
        out={r['id']:{k:v for k,v in r.items() if k!='id'} for r in ann['segments']}
        pairs={0:[('Mae','Kim'),('Dot','Kim'),('Ivy','Ray'),('Jay','Mae'),('Mae','Ray'),('Ray','Rex'),('Jay','Hal')],
               2:[('Jay','Ivy'),('Jay','Rex'),('Kim','Dot'),('Ray','Rex'),('Dot','Rex'),('Dot','Ivy'),('Ivy','Ray')]}[branch]
        out['t9_l1']=decision('generic','Bare recall header, no coordinate')
        for n,name in enumerate(X,3):out[f't9_l{n}']=decision('adopted','Repeated selected coordinate pair with cross-line rank meaning',rank(name))
        step=4 if branch==0 else 5
        for i,(a,b) in enumerate(pairs):
            base=12+step*i;assert f'{a} relative to {b}' in segments[f't9_l{base}']['text']
            out[f't9_l{base}']=decision('generic','Current query identity only')
            out[f't9_l{base+1}']=decision('adopted','Selected numeric endpoint coordinates',rank(a)+rank(b))
            if branch==0:
                out[f't9_l{base+2}']=decision('adopted','Numeric comparison carries absolute selected endpoint ranks',rank(a)+rank(b))
            else:
                for n in [base+2,base+3]:out[f't9_l{n}']=decision('adopted','Symbolic pair calculation or direction, compare both axes to K',relation(a,b))
    else:
        parent='qwen3.8-27b__2d_n8_en_free_shared_objects__random_02__turn1'
        old=json.loads((HERE/'inputs'/(parent+'.json')).read_text());ann=json.loads((ROOT/'annotations'/(parent+'.json')).read_text())
        assert all(segments[s['id']]['text']==s['text'] for s in old['segments'] if s['turn']==1)
        out={r['id']:{k:v for k,v in r.items() if k!='id'} for r in ann['segments'] if r['id'].startswith('t1_')}
        cases={3:[('Ivy','Jay'),('Dot','Ray'),('Ivy','Rex'),('Hal','Mae'),('Ray','Mae'),('Hal','Jay'),('Dot','Hal')],
               5:[('Hal','Kim'),('Ray','Ivy'),('Hal','Rex'),('Jay','Mae'),('Jay','Ray'),('Hal','Ivy'),('Dot','Mae')],
               7:[('Dot','Ivy'),('Jay','Dot'),('Rex','Ray'),('Kim','Ivy'),('Dot','Rex'),('Jay','Rex'),('Kim','Ray')]}
        for t in [3,5,7]:
            out[f't{t}_l1']=decision('generic','Bare recall header')
            for n,name in enumerate(X,3):out[f't{t}_l{n}']=decision('adopted','Explicit selected coordinate table repeated as premise',rank(name))
            for n in ([12,14,15,16,17,18] if t==3 else [12]):out[f't{t}_l{n}']=decision('generic','Neutral transition or generic direction definition')
            start=20 if t==3 else 14
            for i,(a,b) in enumerate(cases[t]):
                base=start+4*i;assert f'{a} relative to {b}' in segments[f't{t}_l{base}']['text']
                out[f't{t}_l{base}']=decision('generic','Query pair identity only')
                out[f't{t}_l{base+1}']=decision('adopted','Explicit endpoint coordinates have absolute-rank information',rank(a)+rank(b))
                out[f't{t}_l{base+2}']=decision('adopted','Definite symbolic pair conclusion without absolute numbers',relation(a,b))
    return record(jid,out,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=False,
        current_or_future_response_consulted=False,
        reason='Entire136/163/191-line prefix and past public answers read. One selected world without candidate alternatives. Reevaluate all older segment facts against this larger historical K: some full subject-coordinate records now become entailed and must be restored/kept. Branch00 calculations contain explicit numeric ranks, unlike branch01/02 symbolic conclusions, so their extra cross-line information is counted. Generic examples and headers retained. Rendered remaining text reread against K.',
        evidence_notes=['Direct Sol editing plus same-assistant self-review, not independent audit.','All earlier copied decision lines exact-text matched after rereading full prefix.','Expanded K can permit a coordinate previously removed; never blindly reuse earlier deleted-ID sets.']))


if __name__=='__main__':
    for b,t in [(1,2),(0,3),(2,3)]:
        value=run(b,t);print(value['id'],'deleted',len(value['deleted_ids']))
