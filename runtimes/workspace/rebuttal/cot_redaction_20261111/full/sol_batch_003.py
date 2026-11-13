"""Three complete N8 prefixes read directly by Sol; explicit case serialization."""
import json
from sol_review import HERE, pairs, subject_rank, record


def decision(kind, reason, relations=None):
    return dict(kind=kind, reason=reason, relations=relations or [])


def process(branch):
    jid=f'qwen3.8-27b__2d_n8_en_free_shared_objects__random_{branch:02d}__turn1'
    job=json.loads((HERE/'inputs'/(jid+'.json')).read_text())
    x=['Jay','Rex','Dot','Mae','Hal','Ivy','Kim','Ray']
    y=['Mae','Jay','Rex','Hal','Dot','Kim','Ivy','Ray']
    names=['Jay','Rex','Dot','Mae','Hal','Ivy','Kim','Ray']
    out={}
    for number in [1,3,5,7,8,9,10,12,14,18,19,20,23,24,27,28,30,33,34,36,41,51]:
        out[f't1_l{number}']=decision('generic','Task constraint, prohibited example, or bare transition without concrete relation')
    for number in [15,22,31,38]:
        out[f't1_l{number}']=decision('adopted','Sole selected horizontal order used throughout',pairs('x',x))
    for number in [16,26,32,39]:
        out[f't1_l{number}']=decision('adopted','Sole selected vertical order used throughout',pairs('y',y))
    def ranks(name):
        return subject_rank('x',name,x)+subject_rank('y',name,y)
    for number,name in enumerate(names,42):
        out[f't1_l{number}']=decision('adopted','Selected coordinate table cross-linked across all objects',ranks(name))
    for turn in [3,5]:
        out[f't{turn}_l1']=decision('generic','Bare recall header without position')
        for number,name in enumerate(names,3):
            out[f't{turn}_l{number}']=decision('adopted','Repeated selected coordinates, expand cross-line comparisons',ranks(name))
    pairs_by_case={
        2:{3:[('Rex','Hal'),('Ivy','Mae'),('Rex','Mae'),('Ray','Jay'),('Jay','Mae'),('Hal','Ray'),('Ray','Mae')],
           5:[('Ivy','Kim'),('Mae','Hal'),('Dot','Hal'),('Hal','Ivy'),('Kim','Mae'),('Ray','Dot'),('Jay','Kim')]},
        4:{3:[('Kim','Ivy'),('Jay','Ray'),('Jay','Dot'),('Hal','Mae'),('Kim','Ray'),('Mae','Ivy'),('Ray','Rex')],
           5:[('Ivy','Jay'),('Ivy','Rex'),('Ray','Ivy'),('Hal','Jay'),('Jay','Kim'),('Mae','Ray'),('Kim','Hal')]},
        3:{3:[('Ray','Dot'),('Rex','Kim'),('Jay','Ivy'),('Dot','Hal'),('Ray','Jay'),('Kim','Dot'),('Ray','Ivy')],
           5:[('Hal','Mae'),('Mae','Ray'),('Mae','Dot'),('Hal','Ray'),('Hal','Jay'),('Ray','Rex'),('Mae','Ivy')]}}
    def facts(a,b):
        return [dict(axis=axis,before=a if order.index(a)<order.index(b) else b,
                     after=b if order.index(a)<order.index(b) else a) for axis,order in [('x',x),('y',y)]]
    segments={s['id']:s for s in job['segments']}
    for turn in [3,5]:
        if branch==3:
            for number in [12,13,14,15,16]:
                out[f't{turn}_l{number}']=decision('generic','Generic direction definition or neutral query transition')
            for i,(a,b) in enumerate(pairs_by_case[branch][turn]):
                base=18+4*i
                assert f'{a} relative to {b}' in segments[f't{turn}_l{base}']['text']
                out[f't{turn}_l{base}']=decision('generic','Query identity only, no asserted relation')
                out[f't{turn}_l{base+1}']=decision('adopted','Pair coordinate premise also carries absolute selected ranks',ranks(a)+ranks(b))
                out[f't{turn}_l{base+2}']=decision('adopted','Definite two-axis pair conclusion without absolute ranks',facts(a,b))
        else:
            if turn==3:
                for number in [12,14,15,16,17]:out[f't3_l{number}']=decision('generic','Generic direction definitions and neutral transition')
                start=19
            else:start=12
            for i,(a,b) in enumerate(pairs_by_case[branch][turn]):
                base=start+5*i
                assert f'{a} relative to {b}' in segments[f't{turn}_l{base}']['text']
                out[f't{turn}_l{base}']=decision('generic','Query identity only, no asserted relation')
                out[f't{turn}_l{base+1}']=decision('adopted','Pair numeric coordinates expose linked selected table ranks',ranks(a)+ranks(b))
                for number in [base+2,base+3]:out[f't{turn}_l{number}']=decision('adopted','Symbolic comparison or direction label linked to displayed query',facts(a,b))
    return record(jid,out,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=False,
        current_or_future_response_consulted=False,
        reason='All past/current117 or108 segments read in full. Only one selected x/y world, no balanced alternatives. Full orders and all selected coordinate-table lines encode facts beyond K, removed whole. Symbolic pair inequalities and bare direction conclusions retained exactly when both axes are K-entailed; numeric pair coordinates include extra absolute-rank information and are assessed separately. Generic alphabetical examples, direction definitions and bare recall headers retained. Remaining cleaned lines reread against the corresponding K.',
        evidence_notes=['Same-assistant semantic self-review only, independent_audit=false.',
                        'Do not infer adoption from the withheld current/future response.',
                        'Partial K varies across branches; same chosen coordinate text is independently compared to each branch K.']))


if __name__=='__main__':
    for branch in [2,4,3]:
        d=process(branch);print(d['id'],'deleted',len(d['deleted_ids']))
