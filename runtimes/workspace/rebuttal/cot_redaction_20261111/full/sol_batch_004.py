"""Sol decisions for three completely read third-query N8 prefixes."""
import json
from sol_review import HERE, ROOT, pairs, subject_rank, record


def decision(kind,reason,relations=None):
    return dict(kind=kind,reason=reason,relations=relations or [])


X=['Jay','Rex','Dot','Mae','Hal','Ivy','Kim','Ray']
Y=['Mae','Jay','Rex','Hal','Dot','Kim','Ivy','Ray']


def rank(name):
    return subject_rank('x',name,X)+subject_rank('y',name,Y)


def relation(a,b):
    return [dict(axis=axis,before=a if order.index(a)<order.index(b) else b,
                 after=b if order.index(a)<order.index(b) else a) for axis,order in [('x',X),('y',Y)]]


def run(branch):
    jid=f'qwen3.8-27b__2d_n8_en_free_shared_objects__random_{branch:02d}__turn2'
    job=json.loads((HERE/'inputs'/(jid+'.json')).read_text());segments={s['id']:s for s in job['segments']}
    if branch in [2,4]:
        parent=f'qwen3.8-27b__2d_n8_en_free_shared_objects__random_{branch:02d}__turn1'
        old=json.loads((HERE/'inputs'/(parent+'.json')).read_text());annotation=json.loads((ROOT/'annotations'/(parent+'.json')).read_text())
        assert all(segments[s['id']]['text']==s['text'] for s in old['segments'])
        # These exact historical lines were read again in this complete prefix;
        # their adoption is unchanged. Different K is applied afresh by renderer.
        out={r['id']:{k:v for k,v in r.items() if k!='id'} for r in annotation['segments']}
        current={2:[('Dot','Jay'),('Rex','Kim'),('Jay','Hal'),('Mae','Dot'),('Ray','Kim'),('Hal','Kim'),('Rex','Ivy')],
                 4:[('Rex','Dot'),('Mae','Rex'),('Dot','Mae'),('Mae','Kim'),('Hal','Dot'),('Ray','Hal'),('Jay','Rex')]}[branch]
        out['t7_l1']=decision('generic','Bare recall header without concrete selected relation')
        for n,name in enumerate(X,3):out[f't7_l{n}']=decision('adopted','Repeated chosen coordinate table, both axes cross-linked',rank(name))
        for i,(a,b) in enumerate(current):
            base=12+5*i;assert f'{a} relative to {b}' in segments[f't7_l{base}']['text']
            out[f't7_l{base}']=decision('generic','Query identity without asserted answer')
            out[f't7_l{base+1}']=decision('adopted','Explicit endpoint coordinates encode absolute selected ranks',rank(a)+rank(b))
            for n in [base+2,base+3]:out[f't7_l{n}']=decision('adopted','Symbolic pair comparison or bare direction, no absolute ranks',relation(a,b))
    else:
        # Full initial text read again; same sole chosen x/y order as prior batch.
        parent='qwen3.8-27b__2d_n8_en_free_shared_objects__random_02__turn1'
        old=json.loads((HERE/'inputs'/(parent+'.json')).read_text());annotation=json.loads((ROOT/'annotations'/(parent+'.json')).read_text());initial=[s for s in old['segments'] if s['turn']==1]
        assert all(segments[s['id']]['text']==s['text'] for s in initial)
        out={r['id']:{k:v for k,v in r.items() if k!='id'} for r in annotation['segments'] if r['id'].startswith('t1_')}
        cases={3:[('Ivy','Dot'),('Dot','Jay'),('Jay','Rex'),('Dot','Ray'),('Jay','Ray'),('Rex','Kim'),('Ray','Hal')],
               5:[('Rex','Mae'),('Hal','Kim'),('Ivy','Kim'),('Jay','Kim'),('Rex','Ivy'),('Rex','Dot'),('Mae','Dot')],
               7:[('Dot','Hal'),('Mae','Hal'),('Ivy','Jay'),('Ivy','Mae'),('Ray','Kim'),('Rex','Hal'),('Hal','Ivy')]}
        for turn in [3,5,7]:
            out[f't{turn}_l1']=decision('generic','Bare recall header without position')
            for n,name in enumerate(X,3):out[f't{turn}_l{n}']=decision('adopted','Repeated selected coordinates link both complete axes',rank(name))
            if turn==3:
                for n in [12,13,14,15,16]:out[f't3_l{n}']=decision('generic','Neutral direction definition or transition')
                start=18
            else:start=12
            for i,(a,b) in enumerate(cases[turn]):
                base=start+4*i;assert f'{a} relative to {b}' in segments[f't{turn}_l{base}']['text']
                out[f't{turn}_l{base}']=decision('generic','Query identity without an asserted answer')
                for n in [base+1,base+2]:
                    out[f't{turn}_l{n}']=decision('adopted','Numeric coordinates/comparison restate absolute endpoint ranks',rank(a)+rank(b))
    return record(jid,out,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=False,
        current_or_future_response_consulted=False,
        reason='Full third-query prefix read, including complete historical CoT and past public responses. Sole selected x/y world. Cross-line numeric coordinate/rank information tested against this prefix K, not prior-turn K. Symbolic K-entailed pair conclusions retained; numeric comparisons in branch00 carry extra endpoint absolute ranks and are not mistaken for pure pair statements. Generic object inventories, forbidden examples, direction definitions and bare headers retained. Post-render retained lines reread.',
        evidence_notes=['Same Sol editor/self-review; no independent checker.','Identical earlier segments reuse explicit reviewed classifications only after exact-text assertion and complete reread.','No current/future final response consulted.']))


if __name__=='__main__':
    for branch in [0,2,4]:
        value=run(branch);print(value['id'],'deleted',len(value['deleted_ids']))
