"""Directly read final long Qwen122 plane-N4 branch03 prefixes; no generic keyword inference."""
import json
from sol_review import HERE,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_033 import shared_init
from sol_batch_032 import X,Y,r
from sol_batch_027 import literal


def first():
    jid='qwen122__2d_n4_en_free_shared_objects__random_03__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());out=shared_init(jid)
    regions=[(0,28),(31,32),(35,36),(39,40),(46,46),(51,54),(61,61),(68,72),(75,86),(92,92),(97,97),(102,103),(106,112),(114,132),(134,144),(147,157),(161,161),(177,200),(203,214),(217,242),(244,286),(289,312),(315,1397)]
    for seg in j['segments']:
        if seg['turn']!=3:continue
        n=int(seg['id'].split('_l')[1])
        if any(lo<=n<=hi for lo,hi in regions):row(out,3,n,'generic','Case-specific fully read task/query/constraint/format/acknowledgment deliberation, anonymous axis inventory or word-by-word self-repetition; no concrete selected relation')
    for n in [29,33,37,47,48,87,88,104,158,215,287]:row(out,3,n,'adopted','Actual complete chosen x-order/inequality chain/rank assignment, including abbreviation and reverse-alpha check',pairs('x',X))
    for n in [30,34,38,89,90,105,159,216,288]:row(out,3,n,'adopted','Actual complete chosen y-order/inequality chain/rank assignment',pairs('y',Y))
    for n in [49,50]:row(out,3,n,'adopted','Both chosen axis orders and reversed selected x J/H/I/D in validity comparison',pairs('x',X)+pairs('y',Y))
    for nums in [range(41,45),range(162,166)]:
        for n,name in zip(nums,X):row(out,3,n,'adopted','Actual selected subject coordinate expanded to linked full ranks',r(name))
    for n,name in [(55,'Ivy'),(56,'Dot'),(62,'Hal'),(63,'Ivy')]:row(out,3,n,'adopted','Actual chosen endpoint coordinate',r(name))
    for n,aa,bb,axis in [(57,'Ivy','Dot','x'),(58,'Ivy','Dot','y'),(64,'Hal','Ivy','x'),(65,'Hal','Ivy','y'),(168,'Ivy','Dot','x'),(169,'Ivy','Dot','y'),(173,'Hal','Ivy','x'),(174,'Hal','Ivy','y')]:row(out,3,n,'adopted','Numeric actual endpoint axis rank comparison or coordinate subtraction',r(aa,axis)+r(bb,axis))
    for n,aa,bb,axis,label in [(93,'Ivy','Dot','x','NE'),(94,'Ivy','Dot','y','NE'),(98,'Hal','Ivy','x','SE'),(99,'Hal','Ivy','y','SE')]:row(out,3,n,'adopted','Pure symbolic concrete pair axis inequality, no absolute numeral',[f for f in literal(aa,bb,label) if f['axis']==axis])
    qs=[('Ivy','Dot','NE'),('Hal','Ivy','SE')]
    for n,i in [(59,0),(66,1),(95,0),(100,1),(170,0),(175,1)]:
        aa,bb,label=qs[i];row(out,3,n,'adopted','Literal pure query conclusion',literal(aa,bb,label))
    for n,aa,bb in [(167,'Ivy','Dot'),(172,'Hal','Ivy'),(313,'Ivy','Dot'),(314,'Hal','Ivy')]:row(out,3,n,'adopted','Actual full numerical endpoint coordinate pair and result',r(aa)+r(bb))
    for n in [73,113,133,145,201,243]:row(out,3,n,'adopted','Filled JSON or I-will-use-NE-and-SE encodes both concrete current query labels',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    return review(out,jid,'Entire1065 current CoT segments/public query/K0 read in five bounded untruncated outputs, plus full818 shared init/public identity verified to previously fully read/rendered source. No unexamined segment assigned generic: case-specific generic regions follow directly read text, including long315..1397 word-by-word self-check passage with no actual selected positions. Selected abbreviated/full x Dot/Ivy/Hal/Jay and y Hal/Dot/Jay/Ivy orders, rank coordinates, chosen-order reverse and pair conclusions are adopted. Numeric coordinate/subtraction lines encode full endpoint ranks; pure symbolic I>D/H>I axes encode only stated pair. I-will-use-NE-and-SE243 is concrete joint answer, not generic formatting. Remove all chosen facts because K empty; preserve formatting and repetition. No current/future response/reference/raw answer consulted.')


def extension(turn):
    assert turn in [1,2]
    jid=f'qwen122__2d_n4_en_free_shared_objects__random_03__turn{turn}';ti=3+2*turn;out=parent_annotations(jid,ti)
    for n in [0,1,2,6,10,16,23,30,31,34,35,36,37,38,39,40,42]:row(out,ti,n,'generic','Bare recall/query/coordinate/format heading or output-domain/order check')
    for n in [3,7]:row(out,ti,n,'adopted','Actual full selected x-order or numeric coordinate table',pairs('x',X))
    for n in [4,8]:row(out,ti,n,'adopted','Actual full selected y-order or numeric coordinate table',pairs('y',Y))
    for n,name in zip(range(11,15),X):row(out,ti,n,'adopted','Actual selected subject coordinates',r(name))
    qs=[('Hal','Dot','SE'),('Ivy','Jay','NW')] if turn==1 else [('Dot','Jay','SW'),('Jay','Hal','NE')]
    for (aa,bb,label),base in zip(qs,[17,24]):
        row(out,ti,base,'adopted','Actual first endpoint coordinates',r(aa));row(out,ti,base+1,'adopted','Actual second endpoint coordinates',r(bb))
        for n,axis in [(base+2,'x'),(base+3,'y')]:row(out,ti,n,'adopted','Numeric actual endpoint axis comparison',r(aa,axis)+r(bb,axis))
        row(out,ti,base+4,'adopted','Literal pure actual current query relation',literal(aa,bb,label))
    row(out,ti,32,'adopted','Filled concrete CoT JSON answer after Output header',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    return review(out,jid,'All36 added CoT segments/new public historical answer/current query read; entire1883/1919 prior prefix identities verified to fully read source. K5/9 reapplied across every original selected rank/order/label. Pure known symbolic pair inequalities and historical labels retained; full numeric subject ranks require all comparisons K-entailable, Ivy full coordinates known at final prefix while current Jay/Hal/Dot unknown ranks removed whole. Preserve long generic word-by-word self-check text unchanged. No current/future response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [first,lambda:extension(1),lambda:extension(2)]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
