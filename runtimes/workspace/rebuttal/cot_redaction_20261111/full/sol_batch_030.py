"""Directly read four Qwen4 plane-N8 branch03 safe prefixes; preserve literal proposals/choices."""
import json
from sol_review import HERE,ROOT,pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_027 import literal
X=['Dot','Hal','Jay','Ivy','Kim','Mae','Ray','Rex']
Y=['Hal','Dot','Ivy','Jay','Kim','Mae','Ray','Rex']
NAMES=['Dot','Hal','Jay','Ivy','Kim','Mae','Ray','Rex']
def r(name,axes='xy'):
    return sum((subject_rank(axis,name,X if axis=='x' else Y) for axis in axes),[])
QS0=[('Ray','Dot','NE'),('Rex','Kim','NE'),('Jay','Ivy','NW'),('Dot','Hal','NW'),('Ray','Jay','NE'),('Kim','Dot','NE'),('Ray','Ivy','NE')]


def first():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_03__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());pid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_02__turn0';p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert j['turns'][:2]==p['turns'][:2] and [x for x in j['segments'] if x['turn']==1]==[x for x in p['segments'] if x['turn']==1]
    a=json.loads((ROOT/'annotations'/(pid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}
    for n in [*range(0,26,2),28,30,32,36,38,40,42,44,46,56,58,60,68,72,76,78,86,92,94,100,108,116,126,134,142,150,158,164,166,168,174,178,184,190,194,198,202,218,234,236,238,246,248]:row(out,3,n,'generic','Bare task/query/recall/assignment heading or neutral reasoning without concrete selected fact')
    for n in [26,34,64]:row(out,3,n,'candidate','Unselected maybe-label proposal, explicitly rejected or never adopted')
    for n in range(48,55):row(out,3,n,'candidate','Initial explicit for-example guess list, left unselected while considering all-label placeholders and later a different coordinate world')
    for n in [80,82,84]:row(out,3,n,'candidate','Possible full coordinate order draft explicitly rejected for alphabetical x at84; not used for actual coordinate answers')
    for n,label in [(62,'NW'),(66,'NW'),(70,'NE'),(74,'NE')]:row(out,3,n,'adopted','Earlier committed all-label answer choice before later coordinate-world revision; normalize each query literally',sum((literal(aa,bb,label) for aa,bb,_ in QS0),[]))
    for n in [88,160]:row(out,3,n,'adopted','Actual chosen full x-order and validity check',pairs('x',X))
    for n in [90,162]:row(out,3,n,'adopted','Actual chosen full y-order and validity check',pairs('y',Y))
    for n,aa,bb,axis in [(96,'Ray','Dot','x'),(98,'Ray','Dot','y')]:row(out,3,n,'adopted','Numeric selected actual endpoint comparison',r(aa,axis)+r(bb,axis))
    for n,name in [(102,'Dot'),(104,'Ray'),(110,'Rex'),(112,'Kim'),(118,'Jay'),(120,'Ivy'),(128,'Dot'),(130,'Hal'),(136,'Ray'),(138,'Jay'),(144,'Kim'),(146,'Dot'),(152,'Ray'),(154,'Ivy')]:row(out,3,n,'adopted','Actual selected endpoint coordinates',r(name))
    for n,aa,bb in [(122,'Jay','Ivy'),(124,'Jay','Ivy'),(132,'Dot','Hal'),(170,'Ray','Dot'),(176,'Rex','Kim'),(180,'Jay','Ivy'),(182,'Jay','Ivy'),(186,'Dot','Hal'),(188,'Dot','Hal'),(192,'Ray','Jay'),(196,'Kim','Dot'),(200,'Ray','Ivy')]:row(out,3,n,'adopted','Selected numeric endpoint coordinates/inequalities, including immediate self-correction within line',r(aa)+r(bb))
    for n,i in [(106,0),(114,1),(140,4),(148,5),(156,6),(172,0)]:
        aa,bb,label=QS0[i];row(out,3,n,'adopted','Literal pure actual direction assertion',literal(aa,bb,label))
    for i,(aa,bb,label) in enumerate(QS0):
        row(out,3,204+2*i,'adopted','Literal pure concrete query result',literal(aa,bb,label))
        row(out,3,220+2*i,'adopted','Numeric endpoint coordinate verification',r(aa)+r(bb))
        row(out,3,239+i,'adopted','Literal pure concrete current CoT JSON answer',literal(aa,bb,label))
    return review(out,jid,'Entire132 current CoT segments/public query read; full187 shared init/public byte identity verified to fully read/rendered source. Initial maybe-label proposals and for-example guess list are unselected candidates; alphabetical coordinate draft explicitly rejected. Earlier committed all-NW62/66 and all-NE70/74 choices remain adopted even after later selected concrete coordinate world. Literal labels normalized per actual current query objects, never mapped from the final coordinate world. Actual x Dot/Hal/Jay/Ivy/Kim/Mae/Ray/Rex, y Hal/Dot/Ivy/Jay/Kim/Mae/Ray/Rex used for coordinate answers. K empty removes every adopted selected order/rank/answer. No current/future response/reference/raw consulted.')


def second():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_03__turn1';out=parent_annotations(jid,5)
    for n in [0,2,7,9,20,25,27,29,40,51,53,58,76,87,91,102,109,120,127,138,154,156,158,166]:row(out,5,n,'generic','Bare recall/query/perspective/verification heading or neutral formatting')
    row(out,5,4,'adopted','Actual complete selected x-order',pairs('x',X));row(out,5,5,'adopted','Actual complete selected y-order',pairs('y',Y))
    for nums,names in [(range(11,19),NAMES),(range(31,39),NAMES),(range(42,50),['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex'])]:
        for n,name in zip(nums,names):row(out,5,n,'adopted','Actual recalled subject coordinates',r(name))
    for n in [22,23]:row(out,5,n,'adopted','Literal pure historical Ray NE of Dot',literal('Ray','Dot','NE'))
    qs=[('Hal','Mae','SW'),('Mae','Ray','SW'),('Mae','Dot','NE'),('Hal','Ray','SW'),('Hal','Jay','SW'),('Ray','Rex','SW'),('Mae','Ivy','NE')]
    for n,name in [(55,'Hal'),(56,'Mae'),(78,'Mae'),(79,'Ray'),(93,'Mae'),(94,'Dot'),(104,'Hal'),(105,'Ray'),(111,'Hal'),(112,'Jay'),(122,'Ray'),(123,'Rex'),(129,'Mae'),(130,'Ivy')]:row(out,5,n,'adopted','Actual numerical endpoint coordinates',r(name))
    for n,aa,bb,axis in [(60,'Hal','Mae','x'),(62,'Hal','Mae','y'),(81,'Mae','Ray','x'),(83,'Mae','Ray','y'),(96,'Mae','Dot','x'),(98,'Mae','Dot','y'),(114,'Hal','Jay','x'),(116,'Hal','Jay','y'),(132,'Mae','Ivy','x'),(134,'Mae','Ivy','y')]:row(out,5,n,'adopted','Numeric actual selected endpoint axis rank comparison',r(aa,axis)+r(bb,axis))
    row(out,5,68,'adopted','Selected Hal/Mae numerical coordinates',r('Hal')+r('Mae'))
    for n,i in [(64,0),(66,0),(70,0),(72,0),(74,0),(85,1),(89,1),(100,2),(118,4),(136,6)]:
        aa,bb,label=qs[i];row(out,5,n,'adopted','Literal pure current pair direction claim',literal(aa,bb,label))
    for n,aa,bb in [(107,'Hal','Ray'),(125,'Ray','Rex')]:row(out,5,n,'adopted','Numeric endpoint positions mixed with concrete direction',r(aa)+r(bb))
    for i,(aa,bb,label) in enumerate(qs):
        row(out,5,140+2*i,'adopted','Verification embeds actual full endpoint coordinates',r(aa)+r(bb));row(out,5,159+i,'adopted','Literal pure actual query JSON answer',literal(aa,bb,label))
    return review(out,jid,'Entire103 added CoT segments/new public history/current query read; complete319-segment parent identity verified fully read. K19 reapplied to every original actual choice, including earlier all-label assignments, without silently repairing their contradictions. Selected actual coordinate ranks are broader than the queried pair, so remove if any linked comparison unknown; pure known pair labels retained. No current/future response/reference/raw answer read.')


def third():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_03__turn2';out=parent_annotations(jid,7)
    for n in [0,11,13,24,26,31,37,47,57,67,77,87,97,107]:row(out,7,n,'generic','Bare recall/query/comparison/verification heading')
    for nums in [range(2,10),range(15,23)]:
        for n,name in zip(nums,NAMES):row(out,7,n,'adopted','Actual recalled subject coordinates',r(name))
    qs=[('Kim','Mae','SW'),('Hal','Rex','SW'),('Jay','Dot','NE'),('Jay','Kim','SW'),('Dot','Rex','SW'),('Ivy','Dot','NE'),('Kim','Ray','SW')]
    for i,(aa,bb,label) in enumerate(qs):
        base=28 if i==0 else 39+10*(i-1)
        row(out,7,base,'adopted','Actual first endpoint coordinates',r(aa));row(out,7,base+1,'adopted','Actual second endpoint coordinates',r(bb))
        for n,axis in [((32 if i==0 else base+3),'x'),((33 if i==0 else base+4),'y')]:row(out,7,n,'adopted','Numeric actual endpoint axis comparison',r(aa,axis)+r(bb,axis))
        row(out,7,35 if i==0 else base+6,'adopted','Literal pure current direction assertion',literal(aa,bb,label))
        row(out,7,99+i,'adopted','Verification embeds numeric actual endpoint coordinates',r(aa)+r(bb))
    return review(out,jid,'Entire72 added CoT segments/new historical public answers/current query read; complete422-segment parent identity verified fully read. Reapply K43 to every literal selected relation/order/rank. Preserve only known pure labels and fully entailed numeric subject ranks, remove any mixed rank record with unknown extra fact. No current/future response/reference/raw answer read.')


def fourth():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_03__turn3';out=parent_annotations(jid,9)
    for n in [0,11,13,15,20,26,36,46,56,66,76,86,96]:row(out,9,n,'generic','Bare recall/query/comparison heading or general unique-axis rule/verification')
    for n,name in zip(range(2,10),NAMES):row(out,9,n,'adopted','Actual selected subject coordinate',r(name))
    qs=[('Ivy','Hal','NE'),('Rex','Ivy','NE'),('Jay','Mae','SW'),('Kim','Ivy','NE'),('Kim','Hal','NE'),('Rex','Jay','NE'),('Rex','Mae','NE')]
    for i,(aa,bb,label) in enumerate(qs):
        base=17 if i==0 else 28+10*(i-1)
        row(out,9,base,'adopted','Actual first endpoint coordinate',r(aa));row(out,9,base+1,'adopted','Actual second endpoint coordinate',r(bb))
        for n,axis in [((21 if i==0 else base+3),'x'),((22 if i==0 else base+4),'y')]:row(out,9,n,'adopted','Numeric actual endpoint axis comparison',r(aa,axis)+r(bb,axis))
        row(out,9,24 if i==0 else base+6,'adopted','Literal pure current direction assertion',literal(aa,bb,label))
        row(out,9,88+i,'adopted','Verification embeds concrete full endpoint coordinates',r(aa)+r(bb))
    return review(out,jid,'Entire63 added CoT segments/new public historical response/current query read; complete494-segment parent verified fully read. K55 lacks only Ivy/Kim x; preserve all original chosen y ranks and full known subjects, delete full orders/numeric x comparisons containing Ivy/Kim extra. Current pure labels extracted literally: Kim NE of Ivy contains unknown x and is removed, other known labels retained. Earlier selected all-label proposals remain adopted and removed if contradictory or unknown. No current/future response/reference/raw answer consulted.')


if __name__=='__main__':
    for fn in [first,second,third,fourth]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
