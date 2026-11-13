"""Complete direct review: final Qwen27 N8 branch plus two long Qwen4B prefixes."""
import json
from sol_review import HERE, ROOT, record, pairs, subject_rank
from sol_batch_004 import decision, rank, relation, X


def qwen27():
    jid='qwen3.8-27b__2d_n8_en_free_shared_objects__random_03__turn3';parent=jid[:-1]+'2'
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());old=json.loads((HERE/'inputs'/(parent+'.json')).read_text());spans={s['id']:s for s in j['segments']}
    assert all(spans[s['id']]['text']==s['text'] for s in old['segments'])
    a=json.loads((ROOT/'annotations'/(parent+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
    for n in [1,12,13,14,15,16]:out[f't9_l{n}']=decision('generic','Bare recall, generic direction definition, or transition')
    for n,name in enumerate(X,3):out[f't9_l{n}']=decision('adopted','Repeated chosen subject coordinates, expand both ranks',rank(name))
    query_pairs=[('Ivy','Hal'),('Rex','Ivy'),('Jay','Mae'),('Kim','Ivy'),('Kim','Hal'),('Rex','Jay'),('Rex','Mae')]
    for i,(a,b) in enumerate(query_pairs):
        base=18+4*i;assert f'{a} relative to {b}' in spans[f't9_l{base}']['text']
        out[f't9_l{base}']=decision('generic','Current query identity without asserted answer')
        out[f't9_l{base+1}']=decision('adopted','Numeric endpoint coordinates reveal linked selected ranks',rank(a)+rank(b))
        out[f't9_l{base+2}']=decision('adopted','Definite symbolic two-axis conclusion',relation(a,b))
    return record(jid,out,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=False,current_or_future_response_consulted=False,
        reason='All178 segments read, including final query and three prior public answer batches. One selected world; no unselected candidates. Reassess previous coordinate/rank records against larger K; preserve only fully entailed subject comparisons and symbolic pair claims. Generic definitions and bare recall headers stay. Cleaned retained lines reread.',evidence_notes=['Same-assistant Sol self-review, not independent.','No current/future final response consulted.']))


ORDER=['Dot','Ivy','Hal','Jay','Kim','Ray','Mae','Rex']


def r(name):return subject_rank('x',name,ORDER)


def init_decisions():
    out={}
    generic=[0,2,4,6,*range(8,16),17,19,21,25,27,29,31,33,39,45,47,58,64,66,68,70,72,*range(74,90,2),90,*range(92,108,2),108,126,128,130,*range(132,320,2)]
    for n in generic:out[f't1_l{n}']=decision('generic','Explicit task constraints, forbidden alphabetic example, neutral header, or acknowledgment formatting')
    for n in [23,35,37]:out[f't1_l{n}']=decision('candidate','Tentative alternate swap/Mae-first plan never adopted; final order differs')
    for n in [41,60]:out[f't1_l{n}']=decision('adopted','Chosen full permutation, repeatedly used as factual premise',pairs('x',ORDER))
    out['t1_l43']=decision('adopted','Chosen first Dot then second Ivy, mixed with forbidden-example comparison',r('Dot')+r('Ivy'))
    out['t1_l62']=decision('adopted','Selected first three positions compared with alphabetical example',r('Dot')+r('Ivy')+r('Hal'))
    for n,name in zip(range(49,57),ORDER):out[f't1_l{n}']=decision('adopted','Explicit chosen ordinal position, linked to full permutation',r(name))
    for n,name in zip(range(110,126,2),ORDER):out[f't1_l{n}']=decision('adopted','Repeated selected position table',r(name))
    return out


def qwen4(branch):
    jid=f'qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_{branch:02d}__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());out=init_decisions();spans={s['id']:s for s in j['segments']}
    parent=json.loads((HERE/'inputs/qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_04__turn0.json').read_text());assert [s for s in j['segments'] if s['turn']==1]==[s for s in parent['segments'] if s['turn']==1]
    if branch==4:
        generic=[2,13,15,17,19,23,27,31,35,39,43,47,63,65,67,75,77,79,81,87]
        out['t3_l0']=decision('adopted','Recalls full actual chosen order explicitly',pairs('x',ORDER))
        for n,name in zip(range(4,12),ORDER):out[f't3_l{n}']=decision('adopted','Explicit selected ordinal table',r(name))
        queries=[('Mae','Ivy'),('Hal','Rex'),('Dot','Kim'),('Rex','Kim'),('Hal','Dot'),('Jay','Hal'),('Ivy','Jay')]
        calculation=[21,25,29,33,37,41,45];repeated=[49,51,53,55,57,59,61];answers=range(68,75)
        for n,(a,b) in [(83,('Ivy','Jay')),(85,('Jay','Hal'))]:out[f't3_l{n}']=decision('adopted','Repeated numerical rank justification',r(a)+r(b))
    else:
        generic=[0,2,4,6,10,21,25,27,38,40,44,48,52,56,60,64,68,84,86,88,90,98,100,102,104,106,112,114]
        out['t3_l8']=decision('adopted','Full previous arrangement used as actual premise',pairs('x',ORDER))
        out['t3_l23']=decision('adopted','Affirms selected first Dot/Ivy/Hal positions',r('Dot')+r('Ivy')+r('Hal'))
        for numbers in [range(12,20),range(29,37)]:
            for n,name in zip(numbers,ORDER):out[f't3_l{n}']=decision('adopted','Selected ordinal table, not hypothetical alphabetic list',r(name))
        queries=[('Ivy','Hal'),('Rex','Jay'),('Mae','Kim'),('Dot','Ray'),('Jay','Ivy'),('Dot','Ivy'),('Rex','Kim')]
        calculation=[42,46,50,54,58,62,66];repeated=[70,72,74,76,78,80,82];answers=range(91,98)
        for n,(a,b) in [(108,('Jay','Ivy')),(110,('Dot','Ivy'))]:out[f't3_l{n}']=decision('adopted','Repeated numerical rank justification',r(a)+r(b))
    for n in generic:out[f't3_l{n}']=decision('generic','Neutral query/header/format instruction or forbidden alphabetical example')
    for (a,b),n1,n2,n3 in zip(queries,calculation,repeated,answers):
        for n in [n1,n2]:out[f't3_l{n}']=decision('adopted','Current query calculation explicitly uses selected absolute positions',r(a)+r(b))
        lo,hi=(a,b) if ORDER.index(a)<ORDER.index(b) else (b,a)
        out[f't3_l{n3}']=decision('adopted','Definite answer record inside CoT, linked to requested pair',[dict(axis='x',before=lo,after=hi)])
    return record(jid,out,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=True,current_or_future_response_consulted=False,
        reason='Complete long init and complete query CoT read; truncated first tool output was re-read untruncated before recording. K empty. Sole chosen Dot/Ivy/Hal/Jay/Kim/Ray/Mae/Rex arrangement, all ordinal lists, actual prefix positions, calculations and explicit CoT answer records removed. Alphabetical and reverse lists are task-prohibited examples, never adopted worlds: retain including their ordinal tables. Earlier tentative swap and Mae-first examples remain unselected. Neutral bare headers and generic lengthy acknowledgment deliberation preserved.',
        evidence_notes=['Same Sol assistant semantic self-review, not independent.','No raw current/future final response consulted.','Bracket-only JSON scaffolding kept; each concrete answer line removed.','Tentative candidate cues remain an explicit limitation.']))


if __name__=='__main__':
    for fn in [qwen27,lambda:qwen4(4),lambda:qwen4(3)]:
        v=fn();print(v['id'],'deleted',len(v['deleted_ids']))
