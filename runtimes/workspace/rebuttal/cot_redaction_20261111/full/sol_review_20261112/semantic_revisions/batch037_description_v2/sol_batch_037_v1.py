"""Direct full reads: two Ouro plane-N4 histories and Nan plane-N8 branch04."""
import json
from sol_review import HERE,ROOT,pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_027 import literal
from sol_batch_036 import r
X=['Jay','Hal','Ivy','Dot'];Y=['Ivy','Jay','Dot','Hal']


def init(jid):
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs/ouro-2.6b-thinking__2d_n4_en_free_shared_objects__random_02__turn2.json').read_text());assert j['turns'][:2]==p['turns'][:2];assert [s for s in j['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1]
    a=json.loads((ROOT/'annotations'/(p['id']+'.json')).read_text());return {s['id']:{k:v for k,v in s.items() if k!='id'} for s in a['segments'] if s['id'].startswith('t1_')}


def ouro3():
    jid='ouro-2.6b-thinking__2d_n4_en_free_shared_objects__random_03__turn2';out=init(jid)
    for ti,nums in [(3,[1,3,12,20,26,28,31]),(5,[1,16,22,24,27]),(7,[1,16,22,24,27])]:
        for n in nums:row(out,ti,n,'generic','Task/current query identity, bare recall/direction-check header or JSON bracket/format prose')
    for ti,ns in [(3,range(5,9)),(5,range(3,7)),(7,range(3,7))]:
        for n,name in zip(ns,X):row(out,ti,n,'adopted','Actual recalled full coordinate',r(name,X,Y))
    for ti,entries in [(3,[(10,'Ivy','Dot','SW'),(14,'Ivy','Dot','SW'),(16,'Hal','Ivy','NW'),(18,'Hal','Ivy','NW')]),(5,[(8,'Hal','Dot','NW'),(10,'Hal','Dot','NW'),(12,'Ivy','Jay','SE'),(14,'Ivy','Jay','SE')]),(7,[(8,'Dot','Jay','NE'),(10,'Dot','Jay','NE'),(12,'Jay','Hal','SW'),(14,'Jay','Hal','SW')])]:
        for n,a,b,label in entries:row(out,ti,n,'adopted','Complete numeric endpoint rank/coordinate record, optionally with literal relation claim',r(a,X,Y)+r(b,X,Y)+literal(a,b,label))
    for ti,entries in [(3,[(22,'Ivy','Dot','SW'),(24,'Hal','Ivy','NW'),(29,'Ivy','Dot','SW'),(30,'Hal','Ivy','NW')]),(5,[(18,'Hal','Dot','NW'),(20,'Ivy','Jay','SE'),(25,'Hal','Dot','NW'),(26,'Ivy','Jay','SE')]),(7,[(18,'Dot','Jay','NE'),(20,'Jay','Hal','SW'),(25,'Dot','Jay','NE'),(26,'Jay','Hal','SW')])]:
        for n,a,b,label in entries:row(out,ti,n,'adopted','Pure actual direction confirmation or CoT JSON answer',literal(a,b,label))
    return review(out,jid,'All72 safe segments/public H/Q/K9 directly read. Exact21-segment init/public identity verified to fully read/rendered batch036 source, including rejected alternatives. Actual x Jay/Hal/Ivy/Dot,y Ivy/Jay/Dot/Hal. Ivy full rank known, preserve its coordinates; other full ranks unknown. Historical pure SW/NW and NW/SE confirmations/JSON are K-known, current Dot/Jay NE and Jay/Hal SW not fully known. Numeric endpoint lines require all linked ranks. No current/future final response/reference/raw consulted.')


def ouro4():
    jid='ouro-2.6b-thinking__2d_n4_en_free_shared_objects__random_04__turn2';out=init(jid)
    for ti,nums in [(3,[1,21]),(5,[1,17]),(7,[1,3])]:
        for n in nums:row(out,ti,n,'generic','Task/query identity, neutral recall/verification or pure formatting without a concrete conclusion')
    row(out,3,3,'adopted','Full chosen four-object coordinate table embedded in one line',pairs('x',X)+pairs('y',Y))
    row(out,3,19,'adopted','Joint actual endpoint coordinate confirmation and both SW historical claims',pairs('x',X)+pairs('y',Y))
    for ti,names,n in [(5,['Dot','Jay','Hal'],3),(5,['Dot','Jay','Hal'],19),(7,['Ivy','Jay','Hal'],21)]:row(out,ti,n,'adopted','Joint actual numeric endpoint ranks',sum((r(name,X,Y) for name in names),[]))
    for ti,qs in [(3,[(5,'Jay','Hal','SW'),(11,'Ivy','Dot','SW')]),(5,[(5,'Dot','Jay','NE'),(11,'Dot','Hal','SE')]),(7,[(9,'Ivy','Jay','SE'),(15,'Hal','Ivy','NW')])]:
        for base,a,b,label in qs:
            row(out,ti,base,'adopted','Named concrete endpoints with actual coordinate numerals',r(a,X,Y)+r(b,X,Y))
            for off,axis in [(2,'x'),(3,'y')]:row(out,ti,base+off,'adopted','Concrete numerical axis endpoint ranks, independently evaluated for this axis',r(a,X,Y,axis)+r(b,X,Y,axis))
            row(out,ti,base+4,'adopted','Pure concrete direction conclusion',literal(a,b,label))
    for ti,n,qs in [(3,17,[('Jay','Hal','SW'),('Ivy','Dot','SW')]),(5,21,[('Dot','Jay','NE'),('Dot','Hal','SE')]),(7,23,[('Ivy','Jay','SE'),('Hal','Ivy','NW')])]:row(out,ti,n,'adopted','Both actual answers in prose, notwithstanding following formatting instruction',sum((literal(a,b,label) for a,b,label in qs),[]))
    for n,name in zip(range(4,8),X):row(out,7,n,'adopted','Recalled actual subject coordinate',r(name,X,Y))
    return review(out,jid,'All61 safe segments/public H/Q/K9 directly read. Exact21-segment init/public identity verified to fully read/rendered batch036 source and K reevaluated on originals. Here Dot full x/y rank is known, Ivy full coordinate unknown; this differs from branch03 despite identical original arrangement. Historical pure labels retained; unknown current labels removed. Axis-only numerical Dot/Hal y line t5_l14 retained because both complete y ranks are entailed, while analogous x record includes unknown Hal/Ivy relation and is removed. Candidate cues/anonymous sorted numeric domain preserved. No current/future final response/reference/raw consulted.')


def nan():
    jid='nanbeige33__2d_n8_en_free_shared_objects__random_04__turn1';out={};x=['Ivy','Dot','Jay','Rex','Hal','Kim','Mae','Ray'];y=['Hal','Kim','Ivy','Mae','Jay','Rex','Dot','Ray']
    for n in [0,1,2,3,4,5,7,9,11,13,15,17,19]:row(out,1,n,'generic','Task restatement and acknowledgment drafting only; no actual chosen relation recorded in init')
    for n in [0,2,4,6,8,9,10,11,12,13,15,17,19,22,25,28,30,40,50,60,76,92,96]:row(out,3,n,'generic','Task/arrangement-planning/axis-definition/domain/forbidden example, neutral header/check or output instruction; no concrete selected relation')
    row(out,3,21,'adopted','Actual selected full x-order',pairs('x',x));row(out,3,24,'adopted','Actual selected full y-order',pairs('y',y));row(out,3,26,'adopted','Both actual selected orders and reverse-y comparison',pairs('x',x)+pairs('y',y))
    for nums,axis,order in [(range(31,39),'x',x),(range(41,49),'y',y)]:
        for n,name in zip(nums,order):row(out,3,n,'adopted','Actual selected single-axis ordinal expanded to all subject comparisons',subject_rank(axis,name,order))
    for ti,nums in [(3,range(51,59)),(5,range(2,10))]:
        for n,name in zip(nums,x):row(out,ti,n,'adopted','Actual selected/recalled numerical subject coordinate',r(name,x,y))
    q3=[('Kim','Ivy','SE'),('Jay','Ray','SW'),('Jay','Dot','SE'),('Hal','Mae','SW'),('Kim','Ray','SW'),('Mae','Ivy','NE'),('Ray','Rex','NE')]
    q5=[('Ivy','Jay','SW'),('Ivy','Rex','SW'),('Ray','Ivy','NE'),('Hal','Jay','SE'),('Jay','Kim','NW'),('Mae','Ray','SW'),('Kim','Hal','NE')]
    for ti,nums,qs in [(3,range(62,76,2),q3),(3,range(78,92,2),q3),(5,range(11,25,2),q5),(5,range(27,34),q5)]:
        for n,(a,b,label) in zip(nums,qs):row(out,ti,n,'adopted','Numerical endpoint ranks/differences and actual literal direction claim on same original line',r(a,x,y)+r(b,x,y)+literal(a,b,label))
    row(out,3,94,'adopted','Complete historical CoT JSON answer array, pure pair facts only',sum((literal(a,b,label) for a,b,label in q3),[]))
    for n in [0,25,35]:row(out,5,n,'generic','Neutral recall/verification header or output instruction')
    return review(out,jid,'All103 safe segments/public H/Q/K17 directly read. Init contains only acknowledgment planning; first query actually creates x Ivy/Dot/Jay/Rex/Hal/Kim/Mae/Ray,y Hal/Kim/Ivy/Mae/Jay/Rex/Dot/Ray. These are adopted premises rather than candidates, despite delayed choice. No full subject rank is K-known; remove all actual orders/coordinate/rank/numeric-difference lines. Preserve historical pure JSON94 because each fact is known, and all neutral planning/check/format text. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [ouro3,ouro4,nan]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
