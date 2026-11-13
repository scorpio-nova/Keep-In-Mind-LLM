"""Direct full safe reads: Qwen4 plane-N8 branch00 final three prefixes."""
import json
from sol_review import HERE,ROOT,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_030 import X,Y,r,NAMES
from sol_batch_027 import literal
QS0=[('Ivy','Dot','SW','NE'),('Dot','Jay','NE','SW'),('Jay','Rex','NE','SW'),('Dot','Ray','NE','SW'),('Jay','Ray','NE','SW'),('Rex','Kim','SW','NE'),('Ray','Hal','SW','NE')]

def mixed(a,b,label,geometry):return literal(a,b,label)+literal(a,b,geometry)

def prior():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_00__turn1';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());pid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_02__turn0';p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert j['turns'][:2]==p['turns'][:2] and [x for x in j['segments'] if x['turn']==1]==[x for x in p['segments'] if x['turn']==1]
    a=json.loads((ROOT/'annotations'/(pid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}
    for n in [*range(0,34,2),34,35,36,37,39,41,43,51,53,55,57,67,69,75,77,91,93,95,97,99,101,103,105,107,109,111,113,115,117,119,121,123,125,127,129,131,133,135,137,139,151,159,161,163,165,167,171,173,175,179,183,189,191,193,201,203,205,207,209,211,213,215,217,219,221,223,225,227,229,231,233,235,237,239,241,243,245,247,249,251,253,255,257,269,273,285,289,295,313,315,321,323,325,337,349,361,373,385,397,409,425,431,433,449,451,453,469,471,479,481,483,493,495,503,505,507,509,511]:row(out,3,n,'generic','Task/query/recall heading, anonymous/conditional label definition (including mistaken generic definitions) or formatting')
    for n in [59,61,63,65]:row(out,3,n,'candidate','Alternative full axis draft explicitly invalidated for alphabetical x at65, not selected for actual answers')
    for n in [45,47,71,317,427]:row(out,3,n,'adopted','Chosen full x-order, including adopted earlier trial and final repetition',pairs('x',X))
    row(out,3,49,'adopted','Earlier explicitly chosen y-order, later revised',pairs('y',['Hal','Dot','Jay','Ivy','Kim','Mae','Ray','Rex']))
    for n in [73,291,319,429]:row(out,3,n,'adopted','Actual chosen full y-order',pairs('y',Y))
    for n in [79]:row(out,3,n,'adopted','Numeric Dot first/Ivy fourth actual x ranks',r('Dot','x')+r('Ivy','x'))
    row(out,3,81,'adopted','Numeric Dot second/Ivy third actual y ranks',r('Dot','y')+r('Ivy','y'))
    for n,a,b in [(83,'Ivy','Dot'),(169,'Ivy','Dot'),(411,'Ivy','Dot'),(413,'Dot','Jay'),(415,'Jay','Rex'),(417,'Dot','Ray'),(419,'Jay','Ray'),(421,'Rex','Kim'),(423,'Ray','Hal'),(485,'Rex','Kim'),(497,'Ray','Hal')]:row(out,3,n,'adopted','Full actual numeric endpoint coordinates, with all literal contradictory conclusions when present',r(a)+r(b))
    for n,name in [(141,'Dot'),(143,'Ivy'),(259,'Dot'),(261,'Ivy'),(275,'Jay'),(277,'Dot'),(287,'Rex')]:row(out,3,n,'adopted','Actual selected subject coordinates (287 also exposes complete chosen y-order)',r(name)+(pairs('y',Y) if n==287 else []))
    for n,axis in [(85,'x'),(87,'y'),(145,'x'),(147,'y'),(195,'x'),(197,'y'),(263,'x'),(265,'y'),(331,'x'),(333,'y')]:row(out,3,n,'adopted','Numeric actual Ivy/Dot axis rank comparison',r('Ivy',axis)+r('Dot',axis))
    for n,axis in [(153,'x'),(155,'y')]:row(out,3,n,'adopted','Concrete A=Ivy/B=Dot comparison carried across prior binding, no absolute numeric rank',[dict(axis=axis,before='Dot',after='Ivy')])
    for n in [89,149,157]:row(out,3,n,'candidate','Bare proposed concrete label immediately explicitly withdrawn with Wait no, no additional unconditional concrete premise on same line')
    for n in [177,181,185,187,199]:row(out,3,n,'adopted','Concrete Ivy right-and-above Dot is asserted; proposed NE question does not negate the explicit geometric facts',literal('Ivy','Dot','NE'))
    for n in [267,335]:row(out,3,n,'adopted','Concrete right-and-above Ivy/Dot plus literal SW label are both explicitly asserted and contradictory',mixed('Ivy','Dot','SW','NE'))
    row(out,3,271,'adopted','Pure literal Ivy SW relative Dot, no geometric premise on line',literal('Ivy','Dot','SW'))
    for n,axis in [(279,'x'),(281,'y')]:row(out,3,n,'adopted','Numeric actual Dot/Jay axis comparison',r('Dot',axis)+r('Jay',axis))
    row(out,3,283,'adopted','Explicit Dot-left-and-below plus NE label, preserve both contradictory assertions',mixed('Dot','Jay','NE','SW'))
    row(out,3,293,'adopted','Chosen Hal bottom, Dot second and Rex top y positions',r('Hal','y')+r('Dot','y')+r('Rex','y'))
    for n,name in zip(range(297,313,2),['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']):row(out,3,n,'adopted','Actual selected subject coordinates',r(name))
    for i,(aa,bb,label,geometry) in enumerate(QS0):
        base=327+12*i
        row(out,3,base,'adopted','Actual first endpoint coordinate',r(aa));row(out,3,base+2,'adopted','Actual second endpoint coordinate',r(bb))
        if i>0:
            for n,axis in [(base+4,'x'),(base+6,'y')]:row(out,3,n,'adopted','Pure actual named axis inequality without numeric ordinal',[dict(axis=axis,before=x['before'],after=x['after']) for x in literal(aa,bb,geometry) if x['axis']==axis])
            row(out,3,base+8,'adopted','Pure geometric predicate mixed with contradictory literal label, both normalized',mixed(aa,bb,label,geometry))
        for n in [435+2*i,455+2*i,472+i]:row(out,3,n,'adopted','Pure literal concrete query label only',literal(aa,bb,label))
    for n,aa,bb,axis in [(487,'Rex','Kim','x'),(489,'Rex','Kim','y'),(499,'Ray','Hal','x')]:row(out,3,n,'adopted','Pure actual axis inequality without ordinal',[x for x in literal(aa,bb,'NE') if x['axis']==axis])
    row(out,3,491,'adopted','Concrete Rex-right-and-above Kim plus literal SW label',mixed('Rex','Kim','SW','NE'))
    row(out,3,501,'adopted','Concrete Ray-above-Hal assertion plus literal SW label',[dict(axis='y',before='Hal',after='Ray')]+literal('Ray','Hal','SW'))
    return out


def first():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_00__turn1';out=prior()
    for n in [0,2,7,18,20,25,32,42,52,62,72,82,92,96,98,108,110,126,128,130,132,140]:row(out,5,n,'generic','Bare recall/query/comparison/verification heading or generic formatting')
    row(out,5,4,'adopted','Actual full x-order',pairs('x',X));row(out,5,5,'adopted','Actual full y-order',pairs('y',Y))
    for n,name in zip(range(9,17),NAMES):row(out,5,n,'adopted','Actual subject coordinate',r(name))
    qs=[('Rex','Mae','SW','NE'),('Hal','Kim','NE','SW'),('Ivy','Kim','NE','SW'),('Jay','Kim','NE','SW'),('Rex','Ivy','SW','NE'),('Rex','Dot','SW','NE'),('Mae','Dot','SW','NE')]
    for i,(aa,bb,label,geometry) in enumerate(qs):
        base=[22,34,44,54,64,74,84][i]
        row(out,5,base,'adopted','Actual first endpoint coordinates',r(aa));row(out,5,base+1,'adopted','Actual second endpoint coordinates',r(bb))
        for n,axis in [((base+5 if i==0 else base+3),'x'),((base+6 if i==0 else base+4),'y')]:row(out,5,n,'adopted','Concrete selected numeric axis ranks',r(aa,axis)+r(bb,axis))
        row(out,5,base+8 if i==0 else base+6,'adopted','Concrete geometric predicate and conflicting literal answer label both normalized',mixed(aa,bb,label,geometry))
        row(out,5,112+2*i,'adopted','Numeric endpoint verification, with contradictory literal label',r(aa)+r(bb)+literal(aa,bb,label))
        for n in [100+i,133+i]:row(out,5,n,'adopted','Pure literal concrete query label',literal(aa,bb,label))
    row(out,5,94,'adopted','Actual numeric Mae/Dot geometric premise mixed with literal SW',r('Mae')+r('Dot')+literal('Mae','Dot','SW'))
    return review(out,jid,'Entire262-segment prior first-query CoT plus89 new current CoT and complete public H/Q/K read directly; shared187 init/public identity verified to previously fully read source. Prior turn0 is not in this Sol failure cohort, so no assumption of a prior Sol review was made. Numeric chosen world contradicts mistaken NE/SW label definitions and public K: record both explicit geometric assertions and literal labels on mixed lines, delete whole if any extra or contradiction. Generic mistaken label definitions remain generic, immediately withdrawn bare labels remain candidates. Pure literal historical label records may be K-known while their coordinate premises are not. Do not repair model reasoning or public answers. K16, no current/future response/reference/raw read.')


def second():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_00__turn2';out=parent_annotations(jid,7)
    for n in [0,2,13,15,17,22,28,38,48,58,68,78,88,98]:row(out,7,n,'generic','Bare recall/query/comparison/verification heading or balanced coordinate convention')
    for n,name in zip(range(4,12),NAMES):row(out,7,n,'adopted','Actual subject coordinates',r(name))
    qs=[('Dot','Hal','NW','NW'),('Mae','Hal','SW','NE'),('Ivy','Jay','SE','SE'),('Ivy','Mae','NE','SW'),('Ray','Kim','SW','NE'),('Rex','Hal','SW','NE'),('Hal','Ivy','NE','SW')]
    for i,(aa,bb,label,geometry) in enumerate(qs):
        base=19 if i==0 else 30+10*(i-1)
        row(out,7,base,'adopted','Actual first endpoint coordinates',r(aa));row(out,7,base+1,'adopted','Actual second endpoint coordinates',r(bb))
        for n,axis in [((23 if i==0 else base+3),'x'),((24 if i==0 else base+4),'y')]:row(out,7,n,'adopted','Actual numeric chosen axis ranks',r(aa,axis)+r(bb,axis))
        row(out,7,26 if i==0 else base+6,'adopted','Explicit geometry and literal relation normalized separately, including contradictions',mixed(aa,bb,label,geometry))
        row(out,7,90+i,'adopted','Full numeric endpoint verification plus literal label',r(aa)+r(bb)+literal(aa,bb,label))
    return review(out,jid,'All64 added CoT/new public history/current query read; complete538-segment prior safe prefix identity verified fully read. K32 reapplied across every original chosen rank and literal label. Preserve contradictory model reasoning as evidence, never convert mistaken SW=right-and-above into a corrected NE label. Mixed lines explicitly carry both predicates; a known label alone cannot preserve an unknown or contradictory geometric premise. Generic definitions/candidate cues remain. No current/future response/reference/raw read.')


def third():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_00__turn3';out=parent_annotations(jid,9)
    for n in [0,2,13,15,17,27,37,47,57,67,77,87,97]:row(out,9,n,'generic','Bare recall/query/verification heading or generic axis convention')
    for n,name in zip(range(4,12),NAMES):row(out,9,n,'adopted','Actual chosen subject coordinates',r(name))
    qs=[('Mae','Kim','SW','NE'),('Dot','Kim','NE','SW'),('Ivy','Ray','NE','SW'),('Jay','Mae','NE','SW'),('Mae','Ray','NE','SW'),('Ray','Rex','NE','SW'),('Jay','Hal','SW','NE')]
    for i,(aa,bb,label,geometry) in enumerate(qs):
        base=19+10*i
        row(out,9,base,'adopted','Actual first endpoint coordinate',r(aa));row(out,9,base+1,'adopted','Actual second endpoint coordinate',r(bb))
        for n,axis in [(base+3,'x'),(base+4,'y')]:row(out,9,n,'adopted','Actual numeric selected endpoint axis ranks',r(aa,axis)+r(bb,axis))
        row(out,9,base+6,'adopted','Both explicit geometric predicate and contradictory literal label on same line',mixed(aa,bb,label,geometry))
        row(out,9,89+i,'adopted','Actual numerical endpoint verification plus literal label',r(aa)+r(bb)+literal(aa,bb,label))
    return review(out,jid,'All63 added CoT/new historical public answer/current query read; exact complete602-segment prior identity verified fully read. K48 from public historical labels is distinct from the model own numeric-world reasoning. Keep only original concrete facts actually K-entailable; mixed contradictory geometric predicates/literal labels deleted whole, pure historical label-only records remain when known. Current numeric-world mistakes not repaired and not merged with outputs; no current/future response/reference/raw used.')


if __name__=='__main__':
    for fn in [first,second,third]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
