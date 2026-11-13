"""Five case-specific direct semantic reviews, with exact already-read shared prefixes."""
import json
from sol_review import HERE, ROOT, pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_011 import init, X, Y, r as r122, rel as rel122
from sol_batch_017 import r as rp, rel as relp, X as XP
from sol_batch_013 import O, r as rline, p as pline


def qwen122_first00():
    jid='qwen122__2d_n8_en_free_shared_objects__random_00__turn1';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs/qwen122__2d_n8_en_free_shared_objects__random_04__turn0.json').read_text());assert [s for s in j['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1] and j['turns'][:2]==p['turns'][:2]
    out=init()
    generic=[0,*range(2,19),*range(20,28),29,30,31,32,34,44,45,48,49,51,61,64,67,68,70,71,72,73,74,75,76,77,79,80,90,100,102,109,116,123,130,137,144,151,183,186,187,190,191,192,194,198,199,*range(201,212),*range(213,222),223,224,225,226,228,231,232,233,234,235,237,262,264,265,266,267,268,269,271,272,273,274,276,277,279,280,281,283,284,285,286,287,288,289,290,291,292,293,295]
    for n in generic:row(out,3,n,'generic','Bare recall/task/query, prohibited alphabetical example or formatting')
    for numbers,axis,order in [(range(35,43),'x',X),(range(52,60),'y',Y),(range(81,89),'x',X),(range(91,99),'y',Y)]:
        for n,name in zip(numbers,order):row(out,3,n,'adopted','Actual selected ordinal expanded to full linked rank',r122(name,axis))
    for n in [46,62,152,189,238]:row(out,3,n,'adopted','Full actual x-order, explicit name/abbreviation mapping',pairs('x',X))
    for n in [63,66,153,193,197,239]:row(out,3,n,'adopted','Full actual y-order',pairs('y',Y))
    for n in [65,195,196]:row(out,3,n,'adopted','Reversed actual x-order reconstructs chosen order',pairs('x',X))
    row(out,3,47,'adopted','Chosen Ivy-before-Hal comparison',[dict(axis='x',before='Ivy',after='Hal')])
    qs=[('Ivy','Dot'),('Dot','Jay'),('Jay','Rex'),('Dot','Ray'),('Jay','Ray'),('Rex','Kim'),('Ray','Hal')]
    for i,(a,b) in enumerate(qs):
        base=103+7*i
        row(out,3,base,'adopted','Actual first-endpoint coordinates',r122(a))
        row(out,3,base+1,'adopted','Actual second-endpoint coordinates',r122(b))
        row(out,3,base+2,'adopted','Numeric x premise exposes full chosen endpoint ranks',r122(a,'x')+r122(b,'x'))
        row(out,3,base+3,'adopted','Numeric y premise exposes full chosen endpoint ranks',r122(a,'y')+r122(b,'y'))
        row(out,3,base+4,'adopted','Definite symbolic query conclusion',rel122(a,b))
        for n in [155+4*i,156+4*i,241+3*i]:row(out,3,n,'adopted','Actual coordinates/numeric comparison used as fact',r122(a)+r122(b))
        for n in [157+4*i,242+3*i]:row(out,3,n,'adopted','Pure direction conclusion with query-linked subjects',rel122(a,b))
    for n in [184,229]:row(out,3,n,'adopted','Complete definite historical CoT answer array',sum((rel122(a,b) for a,b in qs),[]))
    for n in [0,1,3,4,14,24,34,35,42,49,56,63,70,77,84,85,86,95,96,97,98,99,101,110]:row(out,5,n,'generic','Bare order/query header or output/verification instruction')
    for numbers,axis,order in [(range(5,13),'x',X),(range(15,23),'y',Y)]:
        for n,name in zip(numbers,order):row(out,5,n,'adopted','Actual recalled selected ordinal',r122(name,axis))
    for n,name in zip(range(25,33),X):row(out,5,n,'adopted','Actual recalled subject coordinates',r122(name))
    cur=[('Rex','Mae'),('Hal','Kim'),('Ivy','Kim'),('Jay','Kim'),('Rex','Ivy'),('Rex','Dot'),('Mae','Dot')]
    for i,(a,b) in enumerate(cur):
        base=36+7*i
        row(out,5,base,'adopted','Selected first-endpoint coordinates',r122(a))
        row(out,5,base+1,'adopted','Selected second-endpoint coordinates',r122(b))
        row(out,5,base+2,'adopted','Numeric x comparison expands linked selected ranks',r122(a,'x')+r122(b,'x'))
        row(out,5,base+3,'adopted','Numeric y comparison expands linked selected ranks',r122(a,'y')+r122(b,'y'))
        row(out,5,base+4,'adopted','Definite current pair conclusion',rel122(a,b))
        row(out,5,87+i,'adopted','Definite current pair answer list',rel122(a,b))
        row(out,5,102+i,'adopted','Repeated numerical endpoint coordinates',r122(a)+r122(b))
    return review(out,jid,'All344 non-init segments and complete public history/current query read in two bounded outputs; all173 shared init segments exact identical to already fully read source. K16, solely from previous public final response. Keep every pure K-entailable prior direction statement/JSON; remove selected numeric ranks/coordinates and current unknown conclusions. Line238 explicitly maps Rex7/Ray8, so resolved locally without guessing abbreviation convention. Full chosen-order reversals remain adopted. No current/future final response read.')


def qwen122_extension():
    jid='qwen122__2d_n8_en_free_shared_objects__random_03__turn2';out=parent_annotations(jid,7)
    for n in [0,2,3,13,23,33,35,42,49,56,63,70,77,84,85,94,97,98]:row(out,7,n,'generic','Bare recall/query/order header or formatting')
    for numbers,axis,order in [(range(4,12),'x',X),(range(14,22),'y',Y)]:
        for n,name in zip(numbers,order):row(out,7,n,'adopted','Actual selected ordinal',r122(name,axis))
    for n,name in zip(range(24,32),X):row(out,7,n,'adopted','Actual selected subject coordinates',r122(name))
    qs=[('Kim','Mae'),('Hal','Rex'),('Jay','Dot'),('Jay','Kim'),('Dot','Rex'),('Ivy','Dot'),('Kim','Ray')]
    for i,(a,b) in enumerate(qs):
        base=36+7*i
        row(out,7,base,'adopted','Selected first-endpoint coordinates',r122(a))
        row(out,7,base+1,'adopted','Selected second-endpoint coordinates',r122(b))
        row(out,7,base+2,'adopted','Numeric x premise expands linked actual ranks',r122(a,'x')+r122(b,'x'))
        row(out,7,base+3,'adopted','Numeric y premise expands linked actual ranks',r122(a,'y')+r122(b,'y'))
        row(out,7,base+4,'adopted','Definite symbolic query conclusion',rel122(a,b))
        row(out,7,86+i,'adopted','Definite query answer list',rel122(a,b))
    row(out,7,95,'adopted','Complete actual CoT JSON answer array',sum((rel122(a,b) for a,b in qs),[]))
    return review(out,jid,'Entire new historical public answer batch/current query and all added CoT read. Complete prior CoT and public fields exact verified to fully read parent. Reapply current K32 jointly across all history; keep known symbolic historical/current conclusions only if both axes entailed, and keep numeric records only if all expanded subject comparisons known. No current/future final response or reference/raw consulted.')


def plane(branch):
    jid=f'qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_{branch:02d}__turn{1 if branch==1 else 2}';turn=5 if branch==1 else 7;out=parent_annotations(jid,turn)
    if branch==1:
        for n in [0,2,9,11,13,18,25,30,36,38,39,40,41,43,49,55,57,59,62,64,66]:row(out,5,n,'generic','Bare recall/query heading, general direction definition or formatting')
        for n,name in zip(range(4,8),XP):row(out,5,n,'adopted','Actual recalled subject coordinates',rp(name))
        for n,name in [(15,'Ivy'),(16,'Hal'),(27,'Ivy'),(28,'Dot')]:row(out,5,n,'adopted','Actual endpoint coordinates',rp(name))
        for n,a,b in [(44,'Hal','Ivy'),(50,'Dot','Ivy')]:row(out,5,n,'adopted','Numeric selected endpoint coordinate pair',rp(a)+rp(b))
        for n,a,b,axis in [(20,'Ivy','Hal','x'),(21,'Ivy','Hal','y'),(31,'Ivy','Dot','x'),(32,'Ivy','Dot','y'),(45,'Ivy','Hal','x'),(46,'Ivy','Hal','y'),(51,'Ivy','Dot','x'),(52,'Ivy','Dot','y')]:row(out,5,n,'adopted','Numerical premise expands actual endpoint ranks',rp(a,axis)+rp(b,axis))
        for n,a,b in [(23,'Ivy','Hal'),(47,'Ivy','Hal'),(60,'Ivy','Hal'),(34,'Ivy','Dot'),(53,'Ivy','Dot'),(61,'Ivy','Dot')]:row(out,5,n,'adopted','Actual symbolic pair conclusion/answer',relp(a,b))
    else:
        assert branch==3
        for n in [0,2,8,10,15,21,23,24,25,28,33,39,43,48,50,56]:row(out,7,n,'generic','Bare query/recall/format transition or genuine conditional Cartesian rule')
        for n,name in zip(range(3,7),XP):row(out,7,n,'adopted','Actual remembered subject coordinates',rp(name))
        for n,name in [(12,'Dot'),(13,'Jay'),(30,'Jay'),(31,'Hal')]:row(out,7,n,'adopted','Actual endpoint coordinates',rp(name))
        row(out,7,41,'adopted','Concrete Hal/Jay coordinate pair',rp('Hal')+rp('Jay'))
        for n,a,b,axis in [(16,'Dot','Jay','x'),(17,'Dot','Jay','y'),(34,'Jay','Hal','x'),(35,'Jay','Hal','y'),(44,'Jay','Hal','x'),(45,'Jay','Hal','y')]:row(out,7,n,'adopted','Numeric comparison expands selected endpoint ranks',rp(a,axis)+rp(b,axis))
        for n,a,b in [(19,'Dot','Jay'),(26,'Dot','Jay'),(51,'Dot','Jay'),(37,'Jay','Hal'),(46,'Jay','Hal'),(52,'Jay','Hal')]:row(out,7,n,'adopted','Definite pure selected pair conclusion',relp(a,b))
        row(out,7,54,'adopted','Purported format paraphrase embeds actual SW/SE answers',relp('Dot','Jay')+relp('Jay','Hal'))
    return review(out,jid,'Complete new historical public answers/current query and every added CoT segment read. Complete parent CoT/public fields exact verified fully read, including explicit batch022-v2 correction inherited for branch03. Single-axis and full two-axis claims distinguished: preserve only the actual asserted axis facts in K, not hypothetical extra axis. Numeric ranks expand all linked comparisons and mixed unknown line deleted whole. Generic balanced direction definitions and explicitly rejected initial drafts kept. No current/future final response read.')


def n4line():
    jid='qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_04__turn1';out=parent_annotations(jid,5)
    for n in [0,22,24,30,32,34,37,39,41,43]:row(out,5,n,'generic','Query/formatting or genuine conditional direction definition')
    for n in [2,4]:row(out,5,n,'adopted','Full actual chosen order',pairs('x',O))
    for n,name in zip([6,8,10,12],O):row(out,5,n,'adopted','Actual selected ordinal expanded to full rank',rline(name))
    for n,a,b in [(14,'Ivy','Dot'),(18,'Ivy','Dot'),(26,'Ivy','Dot'),(16,'Jay','Hal'),(20,'Jay','Hal'),(28,'Jay','Hal')]:row(out,5,n,'adopted','Selected numeric endpoint ranks',rline(a)+rline(b))
    for n,a,b in [(35,'Ivy','Dot'),(36,'Jay','Hal')]:row(out,5,n,'adopted','Pure actual CoT JSON pair answer',pline(a,b))
    return review(out,jid,'Entire added CoT/new public answers/current query read; complete prior CoT/public fields exactly verified against fully read parent. K3 contains only known Hal/Dot/Jay comparisons, no complete ordinal: selected rank premises removed. Known Jay/Hal pure answer retained, unknown Ivy/Dot removed. Original unselected alternative permutations and conditional explanations retained. No current/future final response consulted.')


if __name__=='__main__':
    for fn in [qwen122_first00,lambda:plane(1),qwen122_extension,lambda:plane(3),n4line]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
