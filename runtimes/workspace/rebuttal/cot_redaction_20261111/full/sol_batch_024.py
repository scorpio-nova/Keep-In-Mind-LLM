"""Direct semantic decisions after five full-prefix reads."""
import json
from sol_review import HERE, ROOT, pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_017 import X as XP, r as rp, rel as relp
from sol_batch_011 import X,Y,r as r122,rel as rel122
from sol_batch_013 import O,r as rl,p as pl


def plane_first04():
    jid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_04__turn0';pid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_02__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert [s for s in j['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1] and j['turns'][:2]==p['turns'][:2]
    a=json.loads((ROOT/'annotations'/(pid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}
    for n in [0,2,9,11,16,23,28,35,36,38,40,41,42,44,46,47,49,51,56,62,67,73,75,76,80,82,83,84,86,87,88,89,90,91,93,98,105,109,113,115,117,120,122,124,137,139,143,145,147,151,157,159,161,163,167,169]:row(out,3,n,'generic','Bare recall/query, general balanced direction definition, anonymous extrema or formatting')
    for nums in [range(4,8),range(57,61)]:
        if nums.start==57:continue
        for n,name in zip(nums,XP):row(out,3,n,'adopted','Actual chosen subject coordinates',rp(name))
    for n,name in [(13,'Hal'),(14,'Jay'),(25,'Dot'),(26,'Ivy'),(53,'Hal'),(54,'Jay'),(64,'Dot'),(65,'Ivy')]:row(out,3,n,'adopted','Actual selected endpoint coordinates',rp(name))
    for n,a,b,axis in [(18,'Jay','Hal','x'),(19,'Jay','Hal','y'),(30,'Ivy','Dot','x'),(31,'Ivy','Dot','y'),(57,'Jay','Hal','x'),(58,'Jay','Hal','y'),(68,'Ivy','Dot','x'),(69,'Ivy','Dot','y'),(94,'Jay','Hal','x'),(95,'Jay','Hal','y'),(99,'Ivy','Dot','x'),(100,'Ivy','Dot','y')]:row(out,3,n,'adopted','Numeric single-axis selected rank premise',rp(a,axis)+rp(b,axis))
    for n,a,b in [(21,'Jay','Hal'),(60,'Jay','Hal'),(96,'Jay','Hal'),(103,'Jay','Hal'),(107,'Jay','Hal'),(118,'Jay','Hal'),(131,'Jay','Hal'),(153,'Jay','Hal'),(33,'Ivy','Dot'),(71,'Ivy','Dot'),(78,'Ivy','Dot'),(101,'Ivy','Dot'),(119,'Ivy','Dot'),(155,'Ivy','Dot')]:row(out,3,n,'adopted','Actual selected pair direction or answer record',relp(a,b))
    for n in [68,70]:assert out[f't3_l{n}'] if n==68 else True
    both=relp('Jay','Hal')+relp('Ivy','Dot')
    for n in [111,135,141,149,165]:row(out,3,n,'adopted','Both-SE claim encodes the two actual query answers',both)
    row(out,3,70,'generic','No supplied segment at this number; replaced below') if False else None
    row(out,3,126,'adopted','Chosen Hal highest y rank',rp('Hal'))
    row(out,3,127,'adopted','Chosen Jay position mixed with comparison to Hal',rp('Jay')+rp('Hal'))
    row(out,3,129,'adopted','Bare numerical x comparison linked across prior Hal/Jay coordinates',rp('Jay','x')+rp('Hal','x'))
    row(out,3,133,'adopted','Chosen Dot/Ivy coordinates plus selected pair',rp('Dot')+rp('Ivy'))
    return review(out,jid,'All103 current CoT segments and public query read; complete270-segment init exactly verified against fully read source/public init. K empty. Remove actual selected coordinates/ranks and query answers, including both-SE phrases embedded in purported format discussion and cross-line numeric comparison. General coordinate direction definitions and anonymous numeric extrema remain generic; prior explicitly rejected drafts remain candidates. No current/future final response consulted.')


def qwen122():
    jid='qwen122__2d_n8_en_free_shared_objects__random_00__turn2';out=parent_annotations(jid,7)
    for n in [0,2,3,13,23,33,34,41,48,55,62,69,76,83,84,85,94,95]:row(out,7,n,'generic','Bare recall/order/query heading or output instruction')
    for nums,axis,order in [(range(4,12),'x',X),(range(14,22),'y',Y)]:
        for n,name in zip(nums,order):row(out,7,n,'adopted','Chosen ordinal expanded to full selected rank',r122(name,axis))
    for n,name in zip(range(24,32),X):row(out,7,n,'adopted','Actual selected subject coordinates',r122(name))
    qs=[('Dot','Hal'),('Mae','Hal'),('Ivy','Jay'),('Ivy','Mae'),('Ray','Kim'),('Rex','Hal'),('Hal','Ivy')]
    for i,(a,b) in enumerate(qs):
        base=35+7*i
        row(out,7,base,'adopted','Chosen first-endpoint coordinates',r122(a))
        row(out,7,base+1,'adopted','Chosen second-endpoint coordinates',r122(b))
        row(out,7,base+2,'adopted','Numeric x comparison expands actual endpoint ranks',r122(a,'x')+r122(b,'x'))
        row(out,7,base+3,'adopted','Numeric y comparison expands actual endpoint ranks',r122(a,'y')+r122(b,'y'))
        row(out,7,base+4,'adopted','Definite pure pair conclusion bound to query ID',rel122(a,b))
        row(out,7,86+i,'adopted','Definite current pair answer list',rel122(a,b))
    return review(out,jid,'Entire new historical public answers/current query and all added CoT read, exact full parent verified against fully read source. Reapply K32 across every original selected record. Keep pure known historical facts and fully known numeric ranks only; all current pure pair conclusions, including Rex/Hal NE, contain an unknown axis relation and are removed. No current/future final response or reference/raw consulted.')


def plane_tail(branch):
    jid=f'qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_{branch:02d}__turn2';out=parent_annotations(jid,7)
    if branch==0:
        for n in [0,2,8,10,19,21,30,38]:row(out,7,n,'generic','Bare recall/query/perspective heading or verification/formatting')
        for n,name in zip(range(3,7),['Dot','Hal','Ivy','Jay']):row(out,7,n,'adopted','Actual recalled coordinates',rp(name))
        for n,a,b in [(12,'Hal','Dot'),(23,'Jay','Hal'),(32,'Dot','Hal'),(35,'Hal','Jay')]:row(out,7,n,'adopted','Selected endpoint coordinate pair',rp(a)+rp(b))
        for n,a,b,axis in [(14,'Dot','Hal','x'),(15,'Dot','Hal','y'),(25,'Hal','Jay','x'),(26,'Hal','Jay','y')]:row(out,7,n,'adopted','Numeric comparison encodes full actual endpoint ranks',rp(a,axis)+rp(b,axis))
        for n,a,b in [(17,'Dot','Hal'),(33,'Dot','Hal'),(28,'Hal','Jay'),(36,'Hal','Jay')]:row(out,7,n,'adopted','Definite direction linked to concrete endpoint pair',relp(a,b))
        row(out,7,39,'adopted','Complete actual CoT answer JSON',relp('Dot','Hal')+relp('Hal','Jay'))
    else:
        assert branch==1
        for n in [0,2,8,12,18,22,28,30,31,32,33,35,41,49]:row(out,7,n,'generic','Bare recall/query heading or Cartesian/formatting instruction')
        for n,name in zip(range(3,7),XP):row(out,7,n,'adopted','Actual chosen subject coordinates',rp(name))
        for n,a,b in [(10,'Dot','Jay'),(20,'Jay','Hal'),(36,'Dot','Jay'),(42,'Jay','Hal')]:row(out,7,n,'adopted','Actual endpoint coordinate pair',rp(a)+rp(b))
        for n,a,b,axis in [(13,'Dot','Jay','x'),(14,'Dot','Jay','y'),(23,'Jay','Hal','x'),(24,'Jay','Hal','y'),(37,'Dot','Jay','x'),(38,'Dot','Jay','y'),(43,'Jay','Hal','x'),(44,'Jay','Hal','y')]:row(out,7,n,'adopted','Numeric actual endpoint rank comparison',rp(a,axis)+rp(b,axis))
        for n,a,b in [(16,'Dot','Jay'),(39,'Dot','Jay'),(26,'Jay','Hal'),(45,'Jay','Hal')]:row(out,7,n,'adopted','Definite symbolic query conclusion',relp(a,b))
        row(out,7,47,'adopted','Purported format paraphrase embeds actual SW/SE answers',relp('Dot','Jay')+relp('Jay','Hal'))
    return review(out,jid,'Entire added CoT/new historical public responses/current query read. Complete parent CoT/public fields exactly verified fully read. Both K9, but known axis comparisons differ by branch. Reapply K to every original selected record and retain only actual encoded known facts. Pure current queried two-axis conclusions unknown; remove them and mixed numeric records while preserving generic direction/task rules. No current/future final response read.')


def line_tail():
    jid='qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_04__turn2';out=parent_annotations(jid,7)
    for n in [0,20,22,24,27]:row(out,7,n,'generic','Query/format transition or generic verification')
    row(out,7,2,'adopted','Full actual chosen permutation',pairs('x',O))
    for n,name in zip([4,6,8,10],O):row(out,7,n,'adopted','Actual selected ordinal linked to complete order',rl(name))
    for n,a,b in [(12,'Hal','Ivy'),(14,'Jay','Ivy')]:row(out,7,n,'adopted','Numeric selected endpoint ranks',rl(a)+rl(b))
    for n,a,b in [(16,'Hal','Ivy'),(18,'Jay','Ivy'),(25,'Hal','Ivy'),(26,'Jay','Ivy')]:row(out,7,n,'adopted','Definite pure pair answer resolved from current query',pl(a,b))
    return review(out,jid,'Entire new history/current query and added CoT read; complete prior parent exactly verified fully read. K5 lacks only Ivy/Jay. Hal/Dot complete ranks known, Ivy/Jay absolute ranks expose unknown pair and are removed; keep pure known Hal/Ivy LEFT and prior K-entailable records. Explicitly unselected alternatives remain candidates, not unconditional facts. No current/future final response read.')


if __name__=='__main__':
    for fn in [plane_first04,qwen122,lambda:plane_tail(0),lambda:plane_tail(1),line_tail]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
