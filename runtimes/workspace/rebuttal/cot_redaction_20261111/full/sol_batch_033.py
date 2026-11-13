"""Four directly read Qwen122 plane-N4 prefixes with exact shared818-segment init."""
import json
from sol_review import HERE,ROOT,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_032 import X,Y,r
from sol_batch_027 import literal


def shared_init(jid):
    p='qwen122__2d_n4_en_free_shared_objects__random_04__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());old=json.loads((HERE/'inputs'/(p+'.json')).read_text());assert j['turns'][:2]==old['turns'][:2] and [s for s in j['segments'] if s['turn']==1]==[s for s in old['segments'] if s['turn']==1]
    a=json.loads((ROOT/'annotations'/(p+'.json')).read_text());return {x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}


def branch02():
    jid='qwen122__2d_n4_en_free_shared_objects__random_02__turn1';out=shared_init(jid)
    for n in [0,1,2,6,7,8,13,19,20,27,34,35,36,38,40,41,46,47,49,50,55,60,63,64,65,67,69,70,71,73,74,75,77,78,79,80,81,93,94,95,96,98,99,101,102,104,106]:row(out,3,n,'generic','Bare recall/query/verification heading, axis/label definitions, forbidden alphabetical list or generic formatting')
    for n in [3,10,39,43]:row(out,3,n,'adopted','Actual full chosen x order',pairs('x',X))
    for n in [4,11,42]:row(out,3,n,'adopted','Actual full chosen y order',pairs('y',Y))
    for n in [44,45]:row(out,3,n,'adopted','Both actual chosen axis lists and reversal in validity comparison',pairs('x',X)+pairs('y',Y))
    for n,name in zip(range(14,18),X):row(out,3,n,'adopted','Actual chosen coordinates',r(name))
    qs=[('Hal','Ivy','SE'),('Dot','Ivy','SW')]
    for aa,bb,base in [('Hal','Ivy',21),('Dot','Ivy',28)]:
        row(out,3,base,'adopted','Actual full endpoint coordinate pair',r(aa)+r(bb))
        for n,axis in [(base+1,'x'),(base+2,'y')]:row(out,3,n,'adopted','Numeric actual axis rank comparison',r(aa,axis)+r(bb,axis))
    for n,i in [(24,0),(25,0),(31,1),(32,1),(53,0),(58,1),(86,0),(91,1)]:
        aa,bb,label=qs[i];row(out,3,n,'adopted','Literal concrete pair conclusion resolved through query binding',literal(aa,bb,label))
    for n,aa,bb,axis in [(51,'Hal','Ivy','x'),(52,'Hal','Ivy','y'),(56,'Dot','Ivy','x'),(57,'Dot','Ivy','y'),(84,'Hal','Ivy','x'),(85,'Hal','Ivy','y'),(89,'Dot','Ivy','x'),(90,'Dot','Ivy','y')]:row(out,3,n,'adopted','Numeric actual selected endpoint axis ranks',r(aa,axis)+r(bb,axis))
    for n,aa,bb in [(83,'Hal','Ivy'),(88,'Dot','Ivy')]:row(out,3,n,'adopted','Actual numeric endpoint coordinates',r(aa)+r(bb))
    for n in [61,66]:row(out,3,n,'adopted','Filled concrete CoT JSON, including nominal My draft format line',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    for n in [103]:row(out,3,n,'adopted','My labels SE/SW tied to concrete current query IDs',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    extension02(out,5,[('Ivy','Jay','NW'),('Dot','Hal','NW')])
    return review(out,jid,'Entire87 original first-query CoT and47 current CoT/new public history/current query/K5 read directly; exact818 init/public identity verified to fully read/rendered source. First-query turn0 is not in frozen Sol cohort, no assumption of existing Sol review. Selected x Dot/Ivy/Hal/Jay and y Hal/Dot/Jay/Ivy retained only when all encoded facts K-entailable. Filled My-draft JSON66 and My-labels103 contain concrete pair facts, not generic formatting. Numeric coordinates/vectors expand linked ranks; pure known historical labels retained. No current/future response/reference/raw read.')


def extension02(out,ti,qs):
    for n in [0,6,12,19,26,30,31,33,34,35,36,38,41,57]:row(out,ti,n,'generic','Bare recall/query/verification heading or neutral formatting')
    for n in [1,2,42,43]:row(out,ti,n,'adopted','Actual full chosen x order/absolute rank assignment',pairs('x',X))
    for n in [3,4,44,45]:row(out,ti,n,'adopted','Actual full chosen y order/absolute rank assignment',pairs('y',Y))
    for n,name in zip(range(7,11),X):row(out,ti,n,'adopted','Actual subject coordinates',r(name))
    for (aa,bb,label),base,pn in zip(qs,[13,20],[27,28]):
        row(out,ti,base,'adopted','Actual first endpoint coordinate',r(aa));row(out,ti,base+1,'adopted','Actual second endpoint coordinate',r(bb))
        for n,axis in [(base+2,'x'),(base+3,'y')]:row(out,ti,n,'adopted','Numeric chosen endpoint axis ranks',r(aa,axis)+r(bb,axis))
        row(out,ti,base+4,'adopted','Literal pure concrete direction conclusion',literal(aa,bb,label));row(out,ti,pn,'adopted','Pure concrete query answer record',literal(aa,bb,label))
    for (aa,bb,label),base in zip(qs,[47,52]):
        row(out,ti,base,'adopted','Full actual numeric endpoint coordinate pair',r(aa)+r(bb))
        for n,axis in [(base+1,'x'),(base+2,'y')]:row(out,ti,n,'adopted','Numeric chosen endpoint axis rank comparison',r(aa,axis)+r(bb,axis))
        row(out,ti,base+3,'adopted','Literal pure pair conclusion',literal(aa,bb,label))
    row(out,ti,39,'adopted','Complete filled concrete CoT JSON answer',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))


def branch02last():
    jid='qwen122__2d_n4_en_free_shared_objects__random_02__turn2';out=parent_annotations(jid,7);extension02(out,7,[('Jay','Hal','NE'),('Jay','Dot','NE')])
    return review(out,jid,'All47 new CoT/new historical public response/current query read; entire952-segment parent identity verified to fully read source. K9 fully determines Ivy coordinates, but unknown Jay/Hal x and Dot/Jay or Hal/Jay y make current numeric rank records extra. Preserve pure known historical labels and original K-entailable ranks, delete full order/mixed unknown coordinate/current pure NE claims. No current/future response/reference/raw read.')


def branch01():
    jid='qwen122__2d_n4_en_free_shared_objects__random_01__turn0';out=shared_init(jid)
    generic=[0,1,2,6,7,8,13,19,20,25,31,40,41,42,43,44,46,48,49,53,55,61,67,73,74,76,79,80,81,82,83,*range(85,100),101,102,103,105,114,115,120,123,124,125,126,128,147,*range(149,156),157,158,159,160,161,162,164,165,166,167,169,172,173,174,175,177,178,183,188,189,190,191,192,193,194,195,196,197,198,199,200,202,203,204,206,207,208,209,211,212,213,214,215,217,219,220,221,222,224,225,226,227,228,230,232,234,252,253]
    for n in generic:row(out,3,n,'generic','Bare task/query/recall/output heading, placeholder JSON, anonymous convention or generic formatting deliberation')
    for n in [3,10,47,51,52,129,235]:row(out,3,n,'adopted','Actual full chosen x-order or reversed chosen x, including abbreviated D/I/H/J',pairs('x',X))
    for n in [4,11,50,130,236]:row(out,3,n,'adopted','Actual full chosen y-order, including abbreviated H/D/J/I',pairs('y',Y))
    for nums in [range(14,18),range(56,60),range(131,135),range(237,241)]:
        for n,name in zip(nums,X):row(out,3,n,'adopted','Actual selected subject coordinates',r(name))
    qs=[('Hal','Dot','SE'),('Jay','Ivy','SE')]
    for n,aa,bb in [(21,'Hal','Dot'),(26,'Hal','Dot'),(27,'Hal','Dot'),(32,'Jay','Ivy'),(36,'Jay','Ivy'),(62,'Hal','Dot'),(68,'Jay','Ivy'),(106,'Hal','Dot'),(110,'Jay','Ivy'),(116,'Hal','Dot'),(136,'Hal','Dot'),(141,'Jay','Ivy'),(242,'Hal','Dot'),(247,'Jay','Ivy')]:row(out,3,n,'adopted','Actual numeric endpoint coordinates or vector with linked endpoint ranks',r(aa)+r(bb))
    for n,aa,bb,axis in [(22,'Hal','Dot','x'),(23,'Hal','Dot','y'),(33,'Jay','Ivy','x'),(34,'Jay','Ivy','y'),(63,'Hal','Dot','x'),(64,'Hal','Dot','y'),(69,'Jay','Ivy','x'),(70,'Jay','Ivy','y'),(137,'Hal','Dot','x'),(138,'Hal','Dot','y'),(142,'Jay','Ivy','x'),(143,'Jay','Ivy','y'),(179,'Hal','Dot','x'),(180,'Hal','Dot','y'),(184,'Jay','Ivy','x'),(185,'Jay','Ivy','y'),(243,'Hal','Dot','x'),(244,'Hal','Dot','y'),(248,'Jay','Ivy','x'),(249,'Jay','Ivy','y')]:row(out,3,n,'adopted','Numeric axis rank comparison or coordinate subtraction',r(aa,axis)+r(bb,axis))
    for n,i in [(24,0),(28,0),(29,0),(35,1),(37,1),(38,1),(65,0),(71,1),(75,0),(77,1),(107,0),(108,0),(111,1),(112,1),(117,0),(118,0),(139,0),(144,1),(181,0),(186,1),(245,0),(250,1)]:
        aa,bb,label=qs[i];row(out,3,n,'adopted','Literal pure actual SE conclusion bound through query/A-B/vector context',literal(aa,bb,label))
    for n in [121,146,170,218,231]:row(out,3,n,'adopted','Both-SE concrete CoT answer array or joint conclusion',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    return review(out,jid,'All213 current CoT segments/public query/K0 read directly; full818 init/public identity verified to fully read/rendered source. Chosen x Dot/Ivy/Hal/Jay and y Hal/Dot/Jay/Ivy actual ranks/order/reversal/coordinate-vector assertions are adopted, including A/B116-118 bound to preceding Hal/Dot. Filled answer arrays/both-SE146 adopted, unfilled placeholder-format examples remain generic. Remove all actual selected facts because K empty, preserve extensive output-format reasoning. No current/future response/reference/raw consulted.')


def branch01last():
    jid='qwen122__2d_n4_en_free_shared_objects__random_01__turn2';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());pid=jid[:-1]+'0';p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert [x for x in j['segments'] if x['turn']<5]==p['segments'] and j['turns'][:3]==p['turns'][:3];a=json.loads((ROOT/'annotations'/(pid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
    for ti,qs in [(5,[('Ivy','Hal','NW'),('Ivy','Dot','NE')]),(7,[('Dot','Jay','SW'),('Jay','Hal','NE')])]:
        generic=[0,1,5,11,21,31,33,34,35,36,37,39,40,44,46] if ti==5 else [0,1,5,11,21,31,33,34,36,37,41,43]
        for n in generic:row(out,ti,n,'generic','Bare recall/query/verification/output heading without concrete relation')
        row(out,ti,2,'adopted','Actual full selected x-order',pairs('x',X));row(out,ti,3,'adopted','Actual full selected y-order',pairs('y',Y))
        for n,name in zip(range(6,10),X):row(out,ti,n,'adopted','Actual selected subject coordinates',r(name))
        for (aa,bb,label),base in zip(qs,[12,22]):
            row(out,ti,base,'adopted','Actual first endpoint coordinate',r(aa));row(out,ti,base+1,'adopted','Actual second endpoint coordinate',r(bb))
            for n,axis in [(base+2,'x'),(base+3,'y')]:row(out,ti,n,'adopted','Numeric selected endpoint axis rank comparison',r(aa,axis)+r(bb,axis))
            for n in [base+4,base+6,base+7]:row(out,ti,n,'adopted','Pure concrete query conclusion/vector-sign interpretation',literal(aa,bb,label))
            row(out,ti,base+5,'adopted','Actual coordinate subtraction vector includes numeric endpoint ranks',r(aa)+r(bb))
        for n,(aa,bb,label) in zip([41,42] if ti==5 else [38,39],qs):row(out,ti,n,'adopted','Pure concrete query answer record',literal(aa,bb,label))
        for n in [32,45] if ti==5 else [32,42]:row(out,ti,n,'adopted','Filled format/draft concrete CoT JSON answer',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    return review(out,jid,'All44 historical t5 and35 current t7 CoT segments/new public histories/current query read; complete1031 prior safe prefix verified to fully read source. Intermediate turn1 not in frozen Sol cohort; all its safe CoT read and explicitly annotated rather than assuming a prior review. K9 determines Ivy full coordinates and known history, not current Jay/Hal/Dot unknown axis comparisons. Distinguish unfilled format template generic from filled format JSON32/45/42 concrete answers. Preserve known pure historical labels; numeric mixed records removed if any linked comparison extra. No current/future response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [branch02,branch02last,branch01,branch01last]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
