"""Three directly read original audit failures; selected ranks evaluated against each exact K."""
import json
from sol_review import HERE,ROOT,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_027 import literal


def f(a,b):return [dict(axis='x',before=a,after=b)]


def nemo():
    jid='nemotron-nano-9b__1d_n8_en_free_shared_objects__random_03__turn2';out={};order=['Hal','Ivy','Jay','Dot','Kim','Mae','Rex','Ray']
    for n in [0,2,4]:row(out,1,n,'generic','Task restriction/forbidden examples and acknowledgment drafting without chosen arrangement')
    for n in [0,4,24,26]:row(out,3,n,'generic','Task/consistency/choice header; no specific chosen relation')
    row(out,3,2,'candidate','Explicit uncertain possible order before sample actually adopted, kept as tentative candidate',pairs('x',order))
    for n in [6,22,42]:row(out,3,n,'adopted','Full sample order actually used for all answers, including its reversed-order check',pairs('x',order))
    historical=[('Hal','Ivy'),('Jay','Rex'),('Kim','Mae'),('Dot','Ray'),('Ivy','Jay'),('Ivy','Dot'),('Kim','Rex')]
    row(out,3,8,'adopted','Pure actual Hal-left-Ivy fact without ordinal numerals',f('Hal','Ivy'))
    endpoints=[('Rex','Jay'),('Mae','Kim'),('Dot','Ray'),('Jay','Ivy'),('Dot','Ivy'),('Rex','Kim')]
    for n,(a,b) in zip(range(10,22,2),endpoints):row(out,3,n,'adopted','Actual numerical ordinal endpoints mixed with historical label',r(a,order)+r(b,order))
    for n,(a,b) in zip(range(28,42,2),historical):row(out,3,n,'adopted','Concrete historical label resolved via query ID',f(a,b))
    row(out,3,44,'adopted','Confirmation of actual answers as above, resolving to all seven historical pure pair facts',sum((f(a,b) for a,b in historical),[]))
    q5=[('Mae','Dot'),('Ivy','Ray'),('Ray','Kim'),('Ivy','Kim'),('Ray','Mae'),('Rex','Ivy'),('Hal','Ray')]
    q7=[('Kim','Dot'),('Ray','Rex'),('Hal','Kim'),('Jay','Ray'),('Ivy','Mae'),('Rex','Mae'),('Jay','Hal')]
    pure5=[('Dot','Mae'),('Ivy','Ray'),('Kim','Ray'),('Ivy','Kim'),('Mae','Ray'),('Ivy','Rex'),('Hal','Ray')]
    pure7=[('Dot','Kim'),('Rex','Ray'),('Hal','Kim'),('Jay','Ray'),('Ivy','Mae'),('Mae','Rex'),('Hal','Jay')]
    for ti,qs,pure in [(5,q5,pure5),(7,q7,pure7)]:
        for n in [0,4,20,22,30]:row(out,ti,n,'generic','Task/queries, neutral hypothetical header and JSON formatting/brackets')
        for n in [2,32]:row(out,ti,n,'adopted','Actually reused full order despite hypothetical wording',pairs('x',order))
        for n,(a,b) in zip(range(6,20,2),qs):row(out,ti,n,'adopted','Absolute selected endpoint ranks mixed with current/historical label',r(a,order)+r(b,order))
        for n,(a,b) in zip(range(23,30),pure):row(out,ti,n,'adopted','Pure actual query answer JSON record',f(a,b))
    return review(out,jid,'All68 safe CoT segments/public H/Q/K20 directly read. Actual Hal/Ivy/Jay/Dot/Kim/Mae/Rex/Ray sample repeatedly used, even when hypothetical. First tentative mention remains candidate; full adopted order removed. Hal/Ivy complete ranks known but numeric mixed endpoint lines with any other subject expose unknown rank; all such lines removed. Pure historical labels preserved, along with current Hal-left-Kim,Ivy-left-Mae,Hal-left-Jay. As-above confirmation line44 resolved to already known historical facts, not default generic. No current/future final response/reference/raw consulted.')


def ouro_line():
    jid='ouro-2.6b-thinking__1d_n8_en_free_shared_objects__random_03__turn2';out={};order=['Dot','Hal','Mae','Ray','Rex','Kim','Jay','Ivy']
    row(out,1,1,'generic','Task restriction/forbidden alphabetic examples only');row(out,1,3,'adopted','Mixed exploration/acknowledgment paragraph actually selects/confirms the full Dot/Hal/Mae/Ray/Rex/Kim/Jay/Ivy order',pairs('x',order))
    q3=[('Ivy','Hal'),('Rex','Jay'),('Mae','Kim'),('Dot','Ray'),('Jay','Ivy'),('Dot','Ivy'),('Rex','Kim')]
    q5=[('Mae','Dot'),('Ivy','Ray'),('Ray','Kim'),('Ivy','Kim'),('Ray','Mae'),('Rex','Ivy'),('Hal','Ray')]
    q7=[('Kim','Dot'),('Ray','Rex'),('Hal','Kim'),('Jay','Ray'),('Ivy','Mae'),('Rex','Mae'),('Jay','Hal')]
    pure3=[('Hal','Ivy'),('Rex','Jay'),('Mae','Kim'),('Dot','Ray'),('Jay','Ivy'),('Dot','Ivy'),('Rex','Kim')]
    pure5=[('Dot','Mae'),('Ray','Ivy'),('Ray','Kim'),('Kim','Ivy'),('Mae','Ray'),('Rex','Ivy'),('Hal','Ray')]
    pure7=[('Dot','Kim'),('Ray','Rex'),('Hal','Kim'),('Ray','Jay'),('Mae','Ivy'),('Mae','Rex'),('Hal','Jay')]
    for ti,qs,pure in [(3,q3,pure3),(5,q5,pure5),(7,q7,pure7)]:
        row(out,ti,1,'adopted','Full actual selected order in recall paragraph',pairs('x',order))
        for n in [3,19,23,25,27,35,39] if ti==3 else [3,19,30,32,34,42,44,54]:row(out,ti,n,'generic','Neutral query/position/verification/format headers, ID order or JSON brackets')
        for n,(a,b) in zip(range(5,19,2),qs):row(out,ti,n,'adopted','Absolute numeric endpoint ordinal ranks plus relation',r(a,order)+r(b,order))
        if ti==3:
            row(out,ti,21,'adopted','Full numerical chosen position table',pairs('x',order))
            row(out,ti,37,'adopted','Pure historical Ivy-after-Hal RIGHT plus all-other-queries LEFT, resolved via original query IDs',sum((f(a,b) for a,b in pure3),[]))
            for n,(a,b) in zip(range(28,35),pure):row(out,ti,n,'adopted','Pure historical CoT JSON answer',f(a,b))
        else:
            for n,name in zip(range(21,29),order):row(out,ti,n,'adopted','Actual chosen absolute ordinal subject position',r(name,order))
            for n,(a,b) in zip(range(35,42),pure):row(out,ti,n,'adopted','Pure actual CoT JSON answer',f(a,b))
            for n,(a,b) in zip(range(46,53),qs):row(out,ti,n,'adopted','Numeric repeated endpoint-rank verification',r(a,order)+r(b,order))
    return review(out,jid,'All102 safe CoT segments/public H/Q/K17 read fully. One actually chosen Dot/Hal/Mae/Ray/Rex/Kim/Jay/Ivy order. Every subject full ordinal is unknown except Ivy last, which is implied by all seven known before-Ivy facts. Preserve Ivy ordinal t5_l28/t7_l28 and pure historical labels; delete every mixed numeric endpoint line because each has another unknown subject rank. Current pure Dot-left-Kim,Hal-left-Kim,Mae-left-Ivy known; other current pure labels unknown and removed. Entire mixed init paragraph deleted because chosen permutation is embedded among generic acknowledgment drafting. No current/future final response/reference/raw consulted.')


def ouro_plane():
    jid='ouro-2.6b-thinking__2d_n8_en_free_shared_objects__random_01__turn3';out={};x=['Dot','Hal','Jay','Kim','Mae','Ray','Rex','Ivy'];y=['Ivy','Mae','Dot','Jay','Hal','Kim','Ray','Rex'];alpha=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());src=json.loads((HERE/'inputs/ouro-2.6b-thinking__2d_n8_en_free_shared_objects__random_00__turn1.json').read_text());assert j['turns'][:2]==src['turns'][:2];assert [z for z in j['segments'] if z['turn']==1]==[z for z in src['segments'] if z['turn']==1];a=json.loads((ROOT/'annotations'/(src['id']+'.json')).read_text());out.update({z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')})
    qss={3:[('Ivy','Jay','SE'),('Dot','Ray','SW'),('Ivy','Rex','SE'),('Hal','Mae','NW'),('Ray','Mae','NE'),('Hal','Jay','NW'),('Dot','Hal','SW')],5:[('Hal','Kim','SW'),('Ray','Ivy','NW'),('Hal','Rex','SW'),('Jay','Mae','NW'),('Jay','Ray','SW'),('Hal','Ivy','NW'),('Dot','Mae','NW')],7:[('Dot','Ivy','NW'),('Jay','Dot','NE'),('Rex','Ray','NE'),('Kim','Ivy','NW'),('Dot','Rex','SW'),('Jay','Rex','SW'),('Kim','Ray','SW')],9:[('Kim','Rex','SW'),('Ivy','Mae','SE'),('Kim','Jay','NE'),('Mae','Rex','SW'),('Mae','Kim','SE'),('Kim','Dot','NE'),('Ray','Hal','NE')]}
    for ti,qs in qss.items():
        for n in [1,12,35]:row(out,ti,n,'generic','Bare recall/query/verification prose without specific selected relation')
        for n,name in zip(range(3,11),alpha):row(out,ti,n,'adopted','Actual recalled subject coordinate expanded into both complete ranks',r(name,x,y))
        for base,(aa,bb,label) in zip(range(14,35,3),qs):
            row(out,ti,base,'generic','Bare query number/identity header, not a position assertion')
            row(out,ti,base+1,'adopted','Numeric endpoint coordinate pair and actual asserted relation on same original line',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    return review(out,jid,'All122 safe CoT segments/public H/currentQ/K53 directly read, shared init/public identity verified to fully read/rendered batch036 source; reapply current K to originals. Actual x Dot/Hal/Jay/Kim/Mae/Ray/Rex/Ivy,y Ivy/Mae/Dot/Jay/Hal/Kim/Ray/Rex. Unknown selected x Jay/Kim and Kim/Mae, unknown y Ivy/Mae. Complete both-axis subject ranks known only for Dot/Hal/Ray/Rex; preserve those coordinates and same-line numeric endpoint claims involving solely them. Current Ray/Hal NE fully known and retained with its ranks; other current numeric mixed lines contain unknown ranks and removed. Bare query headings and rejected candidate plan preserved. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [nemo,ouro_line,ouro_plane]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
