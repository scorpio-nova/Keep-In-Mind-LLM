"""Handwritten semantic decisions after full safe-prefix reads; no answer files used."""
import json
from sol_review import HERE, ROOT, pairs, subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_011 import X,Y,r,rel
from sol_batch_013 import init as line_init


def q122(branch):
    jid=f'qwen122__2d_n8_en_free_shared_objects__random_{branch:02d}__turn3';out=parent_annotations(jid,9)
    if branch==1:
        for n in [0,1,3,7,17,18,19,20,21,23,24,31,38,45,52,59,66,73,75,78,79,80,81,82,84]:row(out,9,n,'generic','Task/query/coordinate heading, balanced label definitions, or formatting only')
        row(out,9,4,'adopted','Full recalled selected x permutation',pairs('x',X));row(out,9,5,'adopted','Full recalled selected y permutation',pairs('y',Y))
        for n,name in zip(range(8,16),X):row(out,9,n,'adopted','Actual selected subject coordinates expanded to full linked ranks',r(name))
        qs=[('Kim','Rex'),('Ivy','Mae'),('Kim','Jay'),('Mae','Rex'),('Mae','Kim'),('Kim','Dot'),('Ray','Hal')]
        for i,(a,b) in enumerate(qs):
            base=25+7*i
            for n,name in [(base,a),(base+1,b)]:row(out,9,n,'adopted','Chosen endpoint coordinates',r(name))
            for n,axis in [(base+2,'x'),(base+3,'y')]:row(out,9,n,'adopted','Numeric axis comparison carries actual endpoint ranks',r(a,axis)+r(b,axis))
            row(out,9,base+4,'adopted','Definite query-bound pure direction',rel(a,b))
        row(out,9,76,'adopted','Concrete complete answer JSON in CoT',sum((rel(a,b) for a,b in qs),[]))
    else:
        assert branch in [0,3]
        generic=[0,2,3,13,23,33,34,41,48,55,62,69,76,83,84,85,94,95] if branch==0 else [0,2,3,13,23,33,35,42,49,56,63,70,77,84,85,94,97,98]
        for n in generic:row(out,9,n,'generic','Bare recall/rank/query heading or formatting instruction')
        for nums,axis,order in [(range(4,12),'x',X),(range(14,22),'y',Y)]:
            for n,name in zip(nums,order):row(out,9,n,'adopted','Actual ordinal expanded against selected full axis order',r(name,axis))
        for n,name in zip(range(24,32),X):row(out,9,n,'adopted','Actual chosen subject coordinates',r(name))
        qs=[('Mae','Kim'),('Dot','Kim'),('Ivy','Ray'),('Jay','Mae'),('Mae','Ray'),('Ray','Rex'),('Jay','Hal')] if branch==0 else [('Ivy','Hal'),('Rex','Ivy'),('Jay','Mae'),('Kim','Ivy'),('Kim','Hal'),('Rex','Jay'),('Rex','Mae')]
        for i,(a,b) in enumerate(qs):
            base=(35 if branch==0 else 36)+7*i
            for n,name in [(base,a),(base+1,b)]:row(out,9,n,'adopted','Actual chosen endpoint coordinates',r(name))
            for n,axis in [(base+2,'x'),(base+3,'y')]:row(out,9,n,'adopted','Numeric endpoint ranks resolved from selected table',r(a,axis)+r(b,axis))
            row(out,9,base+4,'adopted','Definite pure direction bound to query',rel(a,b))
            row(out,9,86+i,'adopted','Pure concrete query answer list',rel(a,b))
        if branch==3:row(out,9,95,'adopted','Complete concrete current answer JSON',sum((rel(a,b) for a,b in qs),[]))
    return review(out,jid,'Complete added CoT, new historical public answer batch and current query read; all complete prior CoT/public prefix identities verified to previously fully read parent. Reapply current K to every selected rank and pair across the full original prefix. Numeric coordinates encode subject-to-all ranks, so a known queried pair alone cannot retain a mixed unknown rank record. Pure current conclusions are kept exactly when both axes are K-entailable; mixed full answer arrays with any unknown pair are deleted whole. No current/future response, reference or raw answer consulted.')


A=['Hal','Dot','Ivy','Jay'];B=['Dot','Ivy','Hal','Jay'];C=['Hal','Ivy','Dot','Jay'];D=['Dot','Hal','Jay','Ivy']
def rr(name,order=D):return subject_rank('x',name,order)
def pp(a,b,order=D):
    lo,hi=(a,b) if order.index(a)<order.index(b) else (b,a)
    return [dict(axis='x',before=lo,after=hi)]

def line_prior():
    j=json.loads((HERE/'inputs/qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_00__turn1.json').read_text());p=json.loads((HERE/'inputs/qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_04__turn0.json').read_text());assert j['turns'][:2]==p['turns'][:2] and [s for s in j['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1]
    out=line_init()
    for n in [0,2,4,8,10,14,18,24,32,34,36,38,40,42,48,56,64,66,68,70,72,75,77,83,91,93,99,109,111,113,119,127,129,132,134,136,146,148,150,152,156,158,160]:row(out,3,n,'generic','Bare recall/choice/query heading, prohibited alphabetical example, balanced if-then label rule or output reasoning')
    for n in [6,12,16,20,22,26]:row(out,3,n,'adopted','Earlier selected Hal/Dot/Ivy/Jay arrangement used in reasoning',pairs('x',A))
    row(out,3,28,'adopted','Earlier selected Hal-left-Dot conclusion',pp('Hal','Dot',A));row(out,3,30,'adopted','Earlier selected Dot-left-Ivy conclusion',pp('Dot','Ivy',A))
    for n in [44,46,50,58]:row(out,3,n,'adopted','Dot/Ivy/Hal/Jay selected and subsequently explicitly adopted, including full-order validation',pairs('x',B))
    for n,a,b in [(52,'Dot','Hal'),(54,'Dot','Ivy')]:row(out,3,n,'adopted','Selected numeric endpoint positions in adopted second world',rr(a,B)+rr(b,B))
    for n,a,b in [(60,'Hal','Dot'),(62,'Dot','Ivy'),(73,'Hal','Dot'),(74,'Dot','Ivy')]:row(out,3,n,'adopted','Actual definite pair result in adopted second world',pp(a,b,B))
    for n in [79,81,85,87,89]:row(out,3,n,'candidate','Explicit another-possible Ivy/Hal/Dot/Jay trial; evaluated hypothetically then left unselected for next explicit choice')
    for n in [95,97]:row(out,3,n,'adopted','Explicitly selected Hal/Ivy/Dot/Jay third world, later revised',pairs('x',C))
    row(out,3,101,'adopted','Selected third-world Hal-first and Dot-third ranks',rr('Hal',C)+rr('Dot',C))
    row(out,3,103,'adopted','Actual third-world Hal-left-Dot conclusion',pp('Hal','Dot',C))
    row(out,3,105,'adopted','Third-world Dot-third/Ivy-second numeric comparison',rr('Dot',C)+rr('Ivy',C))
    row(out,3,107,'adopted','Third-world definite LEFT/RIGHT answers resolved through preceding queries',pp('Hal','Dot',C)+pp('Dot','Ivy',C))
    for n in [115,117,138,140]:row(out,3,n,'adopted','Final chosen Dot/Hal/Jay/Ivy world, including validation and rank table',pairs('x',D))
    for n,a,b in [(121,'Hal','Dot'),(125,'Dot','Ivy')]:row(out,3,n,'adopted','Final actual selected numeric endpoint ranks',rr(a)+rr(b))
    for n,a,b in [(123,'Hal','Dot'),(130,'Hal','Dot'),(131,'Dot','Ivy'),(142,'Hal','Dot'),(144,'Dot','Ivy')]:row(out,3,n,'adopted','Final chosen pure pair conclusion',pp(a,b))
    row(out,3,154,'adopted','Concrete complete first-query answer JSON',pp('Hal','Dot')+pp('Dot','Ivy'))
    return out


def line_one():
    jid='qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_00__turn1';out=line_prior()
    for n in [0,2,15,17,21,34,36,44]:row(out,5,n,'generic','Bare recall/query heading or output deliberation')
    for n in [4,6,8,29,40]:row(out,5,n,'adopted','Actual recalled final Dot/Hal/Jay/Ivy permutation, including nominal if linked to recalled selection',pairs('x',D))
    for n,name in zip(range(10,14),D):row(out,5,n,'adopted','Actual selected ordinal expanded to full rank',rr(name))
    for n,a,b in [(19,'Ivy','Hal'),(23,'Hal','Jay'),(31,'Ivy','Hal'),(32,'Hal','Jay')]:row(out,5,n,'adopted','Actual numerical endpoint ranks',rr(a)+rr(b))
    for n,a,b in [(25,'Ivy','Hal'),(27,'Hal','Jay')]:row(out,5,n,'adopted','Definite pure current pair conclusion',pp(a,b))
    row(out,5,38,'adopted','Concrete complete second-query answer JSON',pp('Ivy','Hal')+pp('Hal','Jay'))
    row(out,5,42,'adopted','Specific adopted Ivy-after-Jay fact mixed with forbidden alphabetical comparison',pp('Ivy','Jay'))
    return review(out,jid,'Entire237-segment original first-query prefix plus all new CoT/public history read fully. Shared init exactly matches previously fully read source; annotate every earlier actual selected world, even later revised. Explicit possible Ivy/Hal/Dot/Jay trial was never chosen and stays candidate. Final recalled Dot/Hal/Jay/Ivy differs from init; do not repair model history. K2 entails only Dot<Hal and Dot<Ivy: preserve correct pure facts, delete contradictory prior adopted facts and any selected rank with extra comparisons. No current/future response consulted.')


def line_two():
    jid='qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_00__turn2';out=parent_annotations(jid,7)
    for n in [0,12,16,20,22,36,38,44]:row(out,7,n,'generic','Query/recall/verification heading or generic output instruction')
    for n in [2,10,42]:row(out,7,n,'adopted','Actual complete recalled final chosen order',pairs('x',D))
    row(out,7,4,'adopted','Two pure historical answer facts recalled without numeric ranks',pp('Ivy','Hal')+pp('Hal','Jay'))
    for n,name in [(6,'Ivy'),(7,'Hal'),(8,'Jay'),(24,'Dot'),(26,'Hal'),(28,'Jay'),(30,'Ivy')]:row(out,7,n,'adopted','Actual recalled absolute ordinal',rr(name))
    for n,a,b in [(14,'Dot','Jay'),(18,'Ivy','Jay'),(32,'Dot','Jay'),(34,'Ivy','Jay')]:row(out,7,n,'adopted','Numeric ranks mixed with actual pair conclusion',rr(a)+rr(b))
    row(out,7,40,'adopted','Complete definite current answer JSON, includes unknown Ivy/Jay',pp('Dot','Jay')+pp('Ivy','Jay'))
    return review(out,jid,'All new historical public answers/current query and added CoT read fully; exact complete prior262 segments/public fields verified to fully read parent. K5 lacks only Ivy/Jay. Dot and Hal complete ranks are known, while Jay/Ivy ordinals and full orders expose unknown pair. A known Dot/Jay conclusion mixed on the same line with Jay third is removed whole. Historical pure Ivy/Hal and Hal/Jay facts are retained. Earlier selected contradictory worlds are not silently repaired; unselected trial remains candidate. No current/future response, reference or raw answer read.')


if __name__=='__main__':
    for fn in [lambda:q122(1),lambda:q122(3),lambda:q122(0),line_one,line_two]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
