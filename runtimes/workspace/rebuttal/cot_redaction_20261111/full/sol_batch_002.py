"""Direct decisions after full Sol reading of Nanbeige/Nemotron failed prefixes."""
import json
from sol_review import HERE, record, pairs, subject_rank


def d(kind, reason, relations=None):
    return dict(kind=kind,reason=reason,relations=relations or [])


def nanbeige():
    jid='nanbeige33__1d_n4_en_free_shared_objects__random_02__turn2'
    old=['Ivy','Dot','Jay','Hal'];new=['Dot','Ivy','Hal','Jay'];decisions={}
    for turn,numbers in {1:[0,1,2,3,5,7,9,11,13,15,17,19],3:[0,1,2,4,10,14,17],5:[0,4,5,6,9,11,17,23],7:[0,4,10,11,17,23]}.items():
        for n in numbers:decisions[f't{turn}_l{n}']=d('generic','Neutral instruction/query/header or explicitly prohibited example')
    for n in [6,8]:decisions[f't3_l{n}']=d('adopted','Single concrete trial is used as a factual premise immediately',pairs('x',old))
    decisions['t3_l11']=d('adopted','Pair answer also records Dot2 and Hal4 absolute ranks',subject_rank('x','Dot',old)+subject_rank('x','Hal',old))
    decisions['t3_l12']=d('adopted','Jay3 and Hal4 imply only relations already entailed by K',subject_rank('x','Jay',old)+subject_rank('x','Hal',old))
    decisions['t3_l15']=d('adopted','Two historical pair answers restated without absolute ranks',[dict(axis='x',before='Dot',after='Hal'),dict(axis='x',before='Jay',after='Hal')])
    for turn,numbers in {5:[2,7,12,18],7:[2,12,18]}.items():
        for n in numbers:decisions[f't{turn}_l{n}']=d('adopted','Revised selected full order remains adopted even if contradictory',pairs('x',new))
    for turn,n,a,b in [(5,13,'Ivy','Jay'),(5,19,'Jay','Dot'),(7,13,'Ivy','Dot'),(7,19,'Hal','Ivy')]:
        decisions[f't{turn}_l{n}']=d('adopted','Absolute selected ranks encode additional cross-line order facts',subject_rank('x',a,new)+subject_rank('x',b,new))
    for turn,n,lo,hi in [(5,14,'Ivy','Jay'),(5,15,'Ivy','Jay'),(5,20,'Dot','Jay'),(5,21,'Dot','Jay'),
                         (7,5,'Dot','Hal'),(7,6,'Jay','Hal'),(7,7,'Ivy','Jay'),(7,8,'Dot','Jay'),
                         (7,14,'Dot','Ivy'),(7,15,'Dot','Ivy'),(7,20,'Ivy','Hal'),(7,21,'Ivy','Hal')]:
        decisions[f't{turn}_l{n}']=d('adopted','Definite pair answer linked to query, compare only to K',[dict(axis='x',before=lo,after=hi)])
    decisions['t5_l24']=d('adopted','Two pair answer records with no extra absolute ranks',[dict(axis='x',before='Ivy',after='Jay'),dict(axis='x',before='Dot',after='Jay')])
    decisions['t7_l24']=d('adopted','Mixed final CoT answer list contains one K-unknown pair',[dict(axis='x',before='Dot',after='Ivy'),dict(axis='x',before='Ivy',after='Hal')])
    return record(jid,decisions,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=False,current_or_future_response_consulted=False,
        reason='Full63-line prefix read. Both selected orders are adopted, despite later revision. Current K leaves only Dot/Ivy incomparable. Keep bare pair facts already in K and the historical Jay3/Hal4 line, whose full rank comparisons are K-entailed. Remove full orders, revised ranks and Dot/Ivy conclusions not implied by K. Retain generic confidentiality examples, not model instructions to us.',
        evidence_notes=['No current or future public response used.','The current CoT answer-list is part of the permitted intervention text, not an unavailable final response.','Same-assistant self-review, not independent.']))


def nemotron():
    jid='nemotron-nano-9b__1d_n4_en_free_shared_objects__random_04__turn0';decisions={}
    for key in ['t1_l0','t1_l2','t1_l4','t3_l0','t3_l16']:
        decisions[key]=d('generic','Generic constraints, response formatting or neutral recall without selected facts')
    for n in [2,10,12,14,24,26,28,32,34,38,40,42,44,46]:
        decisions[f't3_l{n}']=d('candidate','Explicit multiple unselected alternatives; no adoption of these lines')
    order=['Hal','Dot','Jay','Ivy']
    for n in [4,18,30,48,52]:
        decisions[f't3_l{n}']=d('adopted','First order selected, repeatedly confirmed and referenced across lines',pairs('x',order))
    for n,lo,hi in [(6,'Hal','Dot'),(8,'Dot','Jay'),(20,'Hal','Dot'),(22,'Dot','Jay')]:
        decisions[f't3_l{n}']=d('adopted','Selected first arrangement pair conclusion',[dict(axis='x',before=lo,after=hi)])
    decisions['t3_l36']=d('ambiguous','Same-result reference mixes candidate alternative and selected result; conservatively delete')
    decisions['t3_l50']=d('adopted','Explicit selected pair-answer list inside current CoT',[dict(axis='x',before='Hal',after='Dot'),dict(axis='x',before='Dot',after='Jay')])
    return record(jid,decisions,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=['t3_l36'],candidate_cues_remain=True,current_or_future_response_consulted=False,
        reason='All30 segments read. K empty. Remove selected first order, its calculations, final answer list and cross-line initial-choice adoption reference. Keep explicitly balanced unselected alternate worlds and their conditional results verbatim, including their own incorrect calculations: do not repair the model reasoning. Same-result mixed reference removed as ambiguous. Candidate information can still cue answers and is an explicit limitation.',
        evidence_notes=['Same-assistant self-review only.','Sole chosen first arrangement is adopted despite conditional wording.','Alternative worlds never merged into unconditional closure.']))


if __name__=='__main__':
    for fn in [nanbeige,nemotron]:
        value=fn();print(value['id'],'deleted',len(value['deleted_ids']))
