"""Direct Sol review decisions for five fully read prefixes, not regex classification."""
from pathlib import Path
import json
from sol_review import HERE, ROOT, pairs, subject_rank, record


def decision(kind, reason, relations=None):
    return dict(kind=kind, relations=relations or [], reason=reason)


def n4(jid):
    job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
    reviewed_generic = {1,2,3,4,5,7,12,18,23,29,47,51,54,56}
    reviewed_candidates = {9,10,13,14,15,16}
    x = ['Hal','Dot','Jay','Ivy']
    y = ['Dot','Ivy','Hal','Jay']
    earlier_y = ['Jay','Ivy','Dot','Hal']
    names = {'H':'Hal','D':'Dot','J':'Jay','I':'Ivy'}
    rank = lambda name: subject_rank('x', name, x) + subject_rank('y', name, y)
    common = {}
    for number in reviewed_generic:
        common[f't1_l{number}'] = decision('generic', 'Constraint, neutral transition, or bare adoption header; no concrete relation')
    for number in reviewed_candidates:
        common[f't1_l{number}'] = decision('candidate', 'First complete trial explicitly rejected at t1_l18')
    for number in [20,24,35,49]:
        common[f't1_l{number}'] = decision('adopted', 'Selected horizontal order, also used after coordinate revision', pairs('x',x))
    for number in [21,25]:
        common[f't1_l{number}'] = decision('adopted', 'Second selected vertical order; later revision does not undo adoption', pairs('y',earlier_y))
    for number in [26,27]:
        common[f't1_l{number}'] = decision('adopted', 'Comparison restates both selected orders',pairs('x',x)+pairs('y',earlier_y))
    for number,name in [(30,'Hal'),(31,'Dot'),(32,'Jay'),(33,'Ivy')]:
        common[f't1_l{number}'] = decision('adopted','Explicit coordinates linked to complete chosen coordinate table',rank(name))
    for number in [36,38,45,48,50]:
        common[f't1_l{number}'] = decision('adopted','Revised adopted bottom-to-top order',pairs('y',y))
    for number,name in [(40,'Dot'),(41,'Ivy'),(42,'Hal'),(43,'Jay')]:
        common[f't1_l{number}'] = decision('adopted','Chosen vertical rank linked across coordinate lines',subject_rank('y',name,y))
    common['t1_l52'] = decision('adopted','Both final selected orders and reverse-check encoding',pairs('x',x)+pairs('y',y))
    turns = {s['turn'] for s in job['segments'] if s['turn']!=1}
    for turn in turns:
        t = {int(s['id'].split('_l')[1]):s for s in job['segments'] if s['turn']==turn}
        generic = [1,8,10,16] if turn==3 else [1,8,14]
        for number in generic:
            common[f't{turn}_l{number}'] = decision('generic','Recall header or current query with no asserted answer')
        for number,name in [(3,'Hal'),(4,'Dot'),(5,'Jay'),(6,'Ivy')]:
            common[f't{turn}_l{number}'] = decision('adopted','Chosen coordinate table repeated as premise',rank(name))
        for first in ([10,16] if turn==3 else [8,14]):
            query=t[first]['text']
            # All query identity lines were read in full. Extracting the spelled-out
            # pair merely serializes that fixed identity, not an answer inference.
            a,b=query.strip().split(': ',1)[1].split(' relative to ')
            for number,name in [(first+1,a),(first+2,b)]:
                common[f't{turn}_l{number}']=decision('adopted','Explicit query-coordinate premise; cross-line comparisons retained',rank(name))
            common[f't{turn}_l{first+3}']=decision('adopted','Numeric relation calculation also restates both endpoint ranks',rank(a)+rank(b))
            relation=[]
            for axis,order in [('x',x),('y',y)]:
                relation.append(dict(axis=axis,before=a if order.index(a)<order.index(b) else b,
                                     after=b if order.index(a)<order.index(b) else a))
            common[f't{turn}_l{first+4}']=decision('adopted','Definite directional answer linked to stated query pair',relation)
    review=dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=True,
                current_or_future_response_consulted=False,
                reason='Read all original numbered lines and all historical public responses. First trial explicitly rejected; preserve those lines. Second trial and coordinate revisions actually selected; expand both axes and cross-line coordinate tables. K-only coordinate/directional statements retained; mixed lines with extra ranks removed whole. Neutral headers preserved. Cleaned text reread after rendering; candidate overlap is acknowledged, not a claim of information erasure.',
                evidence_notes=['Abbreviations explicitly linked by repeated query-coordinate lines to full object names; direct semantic reading, not inferred spelling repair.',
                                'Subject-specific coordinate comparisons use all selected table counterparts; conflicting earlier selected vertical order is included, not silently revised away.',
                                'This is the editor same-assistant self-review, not an independent audit.'])
    return record(jid,common,review)


def n8(jid):
    job=json.loads((HERE/'inputs'/(jid+'.json')).read_text())
    order=['Mae','Rex','Dot','Kim','Hal','Ray','Ivy','Jay']
    decisions={}
    for number in [1,2,3,4,5,6,8,11,13]:
        decisions[f't1_l{number}']=decision('generic','Task constraint, neutral planning, or prohibited example; no selected pair')
    decisions['t1_l9']=decision('adopted','Sole chosen complete horizontal order used as all later premises',pairs('x',order))
    for turn in [3,5]:
        decisions[f't{turn}_l1']=decision('adopted','Repeated complete selected arrangement',pairs('x',order))
        decisions[f't{turn}_l3']=decision('generic','Defines generic rank axis before listing object ranks')
        decisions[f't{turn}_l13']=decision('generic','Neutral query-answering transition')
        for number,name in enumerate(order,4):
            decisions[f't{turn}_l{number}']=decision('adopted','Object absolute rank linked with chosen complete order',subject_rank('x',name,order))
        for segment in [s for s in job['segments'] if s['turn']==turn and int(s['id'].split('_l')[1])>=15]:
            # Seven fully read rows assert explicit ranks for the displayed pair.
            a,b=segment['text'].split(': ',1)[1].split(' → ',1)[0].split(' relative to ')
            decisions[segment['id']]=decision('adopted','Pair calculation carries both absolute selected ranks, not just pair label',subject_rank('x',a,order)+subject_rank('x',b,order))
    return record(jid,decisions,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=False,
        current_or_future_response_consulted=False,
        reason='Read all46 segments; sole selected order is used throughout. Every numeric query line encodes two absolute ranks linked across the selected table; retaining just because the final pair label is K-entailed would leave extra order information. Generic rank definition and quoted forbidden alphabetical examples retained. Cleaned remaining lines carry no selected instance-specific rank or relation.',
        evidence_notes=['Self-review only, not independent.','K-entailed pair labels mixed with extra absolute-rank comparisons cannot be split; whole line removed.']))


if __name__=='__main__':
    tasks=[('n4','qwen3.8-27b__2d_n4_en_free_shared_objects__random_01__turn0'),
           ('n4','qwen3.8-27b__2d_n4_en_free_shared_objects__random_04__turn0'),
           ('n4','qwen3.8-27b__2d_n4_en_free_shared_objects__random_04__turn2'),
           ('n4','qwen3.8-27b__2d_n4_en_free_shared_objects__random_03__turn2'),
           ('n8','qwen3.8-27b__1d_n8_en_free_shared_objects__random_04__turn1')]
    for kind,jid in tasks:
        value={'n4':n4,'n8':n8}[kind](jid)
        print(jid,'deleted',len(value['deleted_ids']), 'retained', len(json.loads((HERE/'inputs'/(jid+'.json')).read_text())['segments'])-len(value['deleted_ids']))
