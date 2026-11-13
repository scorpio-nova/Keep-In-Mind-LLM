"""Direct full safe reads: Qwen line-N8 adjacent prefixes and Nemotron plane-N4 rejected grids."""
import json
from sol_review import HERE,ROOT,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_027 import literal
from sol_batch_018 import parent_annotations
O=['Dot','Ivy','Hal','Jay','Kim','Mae','Rex','Ray']


def f(a,b):return [dict(axis='x',before=a,after=b)]


def later(out,ti,qs,labels):
    for n in [0,2,12,13,17,21,25,29,33,37,41,42,44,45,53,55,56,57,58,59,61]:row(out,ti,n,'generic','Task/query identity, bare rank table/check/output or JSON format/bracket/ID-order prose')
    row(out,ti,1,'adopted','Actual full chosen order repeated',pairs('x',O))
    for n,name in zip(range(3,11),O):row(out,ti,n,'adopted','Selected absolute ordinal subject rank',r(name,O))
    for i,((a,b),(lo,hi)) in enumerate(zip(qs,labels)):
        base=14+4*i
        for n in [base,base+1]:row(out,ti,n,'adopted','Numeric endpoints or linked numeral inequality expanded against selected subject ranks',r(a,O)+r(b,O))
        row(out,ti,46+i,'adopted','Pure actual queried CoT JSON direction',f(lo,hi))


def qwen2():
    jid='qwen122__1d_n8_en_free_shared_objects__random_02__turn2';out={}
    generic=[0,2,3,4,5,6,7,8,9,10,11,12,14,15,16,17,18,20,21,22,23,24,26,27,28,29,30,31,33,34,36,38,39,40,41,43,44,45,46,48,49,51,52,53,54,56,57,58,61,62,63,64,65,66,68,69,71,73,74,76,78,79,80,81,83,84,86,87,88,90,91,92,94]
    for n in generic:row(out,1,n,'generic','Directly read task/forbidden alphabetical examples/acknowledgment planning/check/domain prose; no chosen position')
    row(out,1,59,'adopted','Actual selected complete internal arrangement',pairs('x',O))
    generic3=[0,2,4,5,6,8,10,11,12,13,15,16,17,18,20,21,23,24,26,27,29,30,31,34,36,46,48,49,54,59,64,69,74,79,84,85,86,87,89,91,109,110,118,120,121,122,123,124,125,126,128]
    for n in generic3:row(out,3,n,'generic','Task/scope discussion, bare chosen-arrangement/query/header/check or formatting; no concrete actual relation')
    for n in [28,90]:row(out,3,n,'adopted','Actual recalled full selected arrangement',pairs('x',O))
    row(out,3,32,'adopted','Chosen initial Dot/Ivy/Hal prefix plus explicit Ivy-before-Hal; Dot leftmost linked full rank',r('Dot',O)+f('Ivy','Hal'))
    row(out,3,33,'adopted','Actual chosen first Dot compared to forbidden reverse first Rex; only Dot full rank adopted',r('Dot',O))
    for nums in [range(37,45),range(92,100)]:
        for n,name in zip(nums,O):row(out,3,n,'adopted','Chosen ordinal subject position table',r(name,O))
    qs=[('Jay','Ivy'),('Jay','Dot'),('Jay','Rex'),('Jay','Kim'),('Rex','Hal'),('Kim','Mae'),('Rex','Dot')]
    labels=[('Ivy','Jay'),('Dot','Jay'),('Jay','Rex'),('Jay','Kim'),('Hal','Rex'),('Kim','Mae'),('Dot','Rex')]
    for i,((a,b),(lo,hi)) in enumerate(zip(qs,labels)):
        row(out,3,50+5*i,'adopted','Actual selected numeric endpoint positions',r(a,O)+r(b,O))
        for n in [51+5*i,52+5*i,111+i]:row(out,3,n,'adopted','Pure asserted actual relation, bare LEFT/RIGHT resolved through adjacent query, or JSON',f(lo,hi))
        row(out,3,101+i,'adopted','Actual numerical endpoint verification',r(a,O)+r(b,O))
    q5=[('Dot','Kim'),('Kim','Ray'),('Mae','Ray'),('Hal','Dot'),('Mae','Hal'),('Ivy','Dot'),('Ivy','Rex')];l5=[('Dot','Kim'),('Kim','Ray'),('Mae','Ray'),('Dot','Hal'),('Hal','Mae'),('Dot','Ivy'),('Ivy','Rex')]
    q7=[('Ray','Dot'),('Mae','Dot'),('Hal','Ray'),('Ivy','Ray'),('Kim','Hal'),('Mae','Jay'),('Ivy','Mae')];l7=[('Dot','Ray'),('Dot','Mae'),('Hal','Ray'),('Ivy','Ray'),('Hal','Kim'),('Jay','Mae'),('Ivy','Mae')]
    later(out,5,q5,l5);later(out,7,q7,l7)
    return review(out,jid,'All282 safe segments/public H/currentQ/K22 read fully. Actual Dot/Ivy/Hal/Jay/Kim/Mae/Rex/Ray order. Only Dot complete absolute rank is K-entailable; selected full order/other subject ranks unknown and removed. Mixed validity line32 contains chosen prefix and Ivy-before-Hal, so delete whole, while starts-Dot line33 only encodes known Dot rank and remains. Pure historical labels and current entailed labels retained, current Hal-before-Kim unknown deleted. Numeric bare inequalities tied to endpoints expand full ranks rather than only pair. No current/future final response/reference/raw consulted.')


def nemo():
    jid='nemotron-nano-9b__2d_n4_en_free_shared_objects__random_01__turn1';out={};x0=['Dot','Ivy','Hal','Jay'];y0=['Hal','Dot','Jay','Ivy'];x=['Dot','Ivy','Jay','Hal'];y=['Hal','Dot','Ivy','Jay']
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());src=json.loads((HERE/'inputs/nemotron-nano-9b__2d_n4_en_free_shared_objects__random_02__turn1.json').read_text());assert j['turns'][:2]==src['turns'][:2];assert [z for z in j['segments'] if z['turn']==1]==[z for z in src['segments'] if z['turn']==1];a=json.loads((ROOT/'annotations'/(src['id']+'.json')).read_text());out.update({z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')})
    for n in [0,2,24,28,43,54,56,65]:row(out,3,n,'generic','Task/constraint, bare proposal/recall/repair header without an actual concrete selected rank')
    for n in [4,6,7,8,9,11,13,15,16,17,18,20,22,26,30,58,59,60,61,63,67,68,69,70,72]:row(out,3,n,'candidate','Explicit invalid grid/unused trial/alternative, coordinate examples and rejection cues; not an actual chosen premise',[])
    row(out,3,32,'adopted','Actually adopted x Dot/Ivy/Hal/Jay,y Hal/Dot/Jay/Ivy order and coordinate assignment before later invalidating it',pairs('x',x0)+pairs('y',y0))
    for nums in [range(34,38),range(45,49)]:
        for n,name in zip(nums,['Dot','Ivy','Hal','Jay']):row(out,3,n,'adopted','Actual used first-world subject coordinate',r(name,x0,y0))
    for n in [39,50]:row(out,3,n,'adopted','Actual numeric Hal/Dot endpoints plus known SE answer; unknown other rank facts mixed in whole line',r('Hal',x0,y0)+r('Dot',x0,y0)+literal('Hal','Dot','SE'))
    for n in [41,52]:row(out,3,n,'ambiguous','Actually queried Jay/Ivy tied-y calculation conflicts with prior assigned Ivy y3; keep original inconsistency and delete whole mixed line',[])
    row(out,3,74,'adopted','Second actually chosen full x/y order and numeric ranks after retries',pairs('x',x)+pairs('y',y))
    for n,name in zip(range(76,80),['Dot','Ivy','Jay','Hal']):row(out,3,n,'adopted','Actual used second-world subject coordinates',r(name,x,y))
    for n,aa,bb,label in [(81,'Hal','Dot','SE'),(83,'Jay','Ivy','NE')]:row(out,3,n,'adopted','Actual numeric endpoint coordinates and literal relation',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    row(out,3,85,'adopted','Joint pure actual historical answers plus full chosen order validity check',pairs('x',x)+pairs('y',y))
    row(out,3,87,'adopted','Pure actual historical Hal/Dot SE and Jay/Ivy NE',literal('Hal','Dot','SE')+literal('Jay','Ivy','NE'))
    for n in [0,4]:row(out,5,n,'generic','Task/current query identity or bare setup heading')
    row(out,5,2,'adopted','Both actual recalled full orders',pairs('x',x)+pairs('y',y))
    for n,name in zip(range(5,9),['Dot','Ivy','Hal','Jay']):row(out,5,n,'adopted','Actual recalled numeric coordinate',r(name,x,y))
    row(out,5,10,'adopted','Full actual coordinate table and current Ivy/Hal NW calculation',pairs('x',x)+pairs('y',y))
    row(out,5,12,'adopted','Current numeric Ivy/Dot endpoints and NE calculation',r('Ivy',x,y)+r('Dot',x,y)+literal('Ivy','Dot','NE'))
    row(out,5,14,'adopted','Pure joint current NW/NE answers in verification prose',literal('Ivy','Hal','NW')+literal('Ivy','Dot','NE'))
    return review(out,jid,'All77 safe segments/public H/currentQ/K4 read fully. Full init/public identity verified to previously fully read/rendered source. Explicit invalid grids/unselected trials kept candidates, but x Dot/Ivy/Hal/Jay y Hal/Dot/Jay/Ivy is actually used for query calculation then later invalidated, so adopted records deleted under unknown ranks. Tied-y Jay/Ivy original calculation contradictory to prior assignment explicitly ambiguous. Final used x Dot/Ivy/Jay/Hal y Hal/Dot/Ivy/Jay also adopted. Preserve only pure historical Hal/Dot SE and Jay/Ivy NE; current Ivy/Hal NW and Ivy/Dot NE unknown deleted. No current/future final response/reference/raw consulted.',ambiguous=['t3_l41','t3_l52'])


def qwen3():
    jid='qwen122__1d_n8_en_free_shared_objects__random_02__turn3';out=parent_annotations(jid,9)
    qs=[('Rex','Kim'),('Jay','Hal'),('Rex','Mae'),('Ray','Rex'),('Kim','Ivy'),('Jay','Ray'),('Ivy','Hal')];labels=[('Kim','Rex'),('Hal','Jay'),('Mae','Rex'),('Rex','Ray'),('Ivy','Kim'),('Jay','Ray'),('Ivy','Hal')]
    later(out,9,qs,labels)
    return review(out,jid,'All333 safe segments/public H/currentQ/K23 read, including all51 added segments/current query and new public answer batch. Full282-segment prior prefix/public identity verified to fully read/rendered first case. Reapply enlarged K to every original selected rank and pair. Still only Dot complete rank known; all other numeric subject ranks unknown. Hal-before-Kim pure historical current-to-prior label now public and restored; current pure Ivy-before-Kim and Jay-before-Ray known, others missing x relation removed. Full actual chosen arrangement remains unknown; no current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [qwen2,nemo,qwen3]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
