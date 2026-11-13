"""Complete direct reads of four Qwen4 plane-N8 branch02 prefixes."""
from sol_review import pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
X=['Dot','Hal','Jay','Ivy','Kim','Mae','Ray','Rex']
Y=['Hal','Dot','Jay','Ivy','Kim','Mae','Ray','Rex']
Y_TRIAL=['Hal','Dot','Ivy','Jay','Kim','Mae','Ray','Rex']

def r(name,axes='xy'):
    return sum((subject_rank(axis,name,X if axis=='x' else Y) for axis in axes),[])

def literal(a,b,label):
    # Normalize the literal asserted label, not a relation inferred from coordinates.
    xb,xa=(a,b) if label.endswith('W') else (b,a)
    yb,ya=(b,a) if label.startswith('N') else (a,b)
    return [dict(axis='x',before=xb,after=xa),dict(axis='y',before=yb,after=ya)]


def initial():
    out={}
    generic=[*range(0,130,2),136,*range(138,154,2),158,*range(162,196,2),206,*range(208,374,2)]
    for n in generic:row(out,1,n,'generic','Task/constraint, forbidden alphabetical order, object-number ID mapping or acknowledgment-only reasoning')
    for n in [130,132,134]:row(out,1,n,'candidate','Explicit proposed Dot/Ivy/Hal/Jay/Kim/Mae/Ray/Rex starting draft, not selected; followed by a different explicit pick')
    row(out,1,154,'candidate','Alphabetical x-order example immediately explicitly rejected by condition(a)')
    for n in [156,196]:row(out,1,n,'adopted','Actual chosen x-order, including coded object-ID permutation',pairs('x',X))
    row(out,1,160,'adopted','Earlier explicitly selected y-order, later revised; retains adopted status',pairs('y',Y_TRIAL))
    row(out,1,198,'adopted','Numeric third-is-ID4 exposes chosen Jay third position',r('Jay','x'))
    row(out,1,200,'adopted','Actual chosen y-order encoded as object-ID permutation',pairs('y',Y))
    row(out,1,202,'adopted','Selected y starts ID2(Hal), with forbidden reverse example separate',r('Hal','y'))
    row(out,1,204,'adopted','Full chosen x/y coded lists and reversed-y encode both actual orders',pairs('x',X)+pairs('y',Y))
    for n in [0,2,4,6,8,10,12,14,16,18,20,22,24,25,26,27,29,31,33,35,37,39,41,43,63,83,85,91,97,107,111,115,119,123,127,143,159,163,165,167,175,177,179,181,183,185,189,195,197,199]:row(out,3,n,'generic','Bare task/recall/query/assignment header, balanced axis rule or output reasoning; no concrete selected position')
    for nums,axis,order in [(range(45,61,2),'x',X),(range(65,81,2),'y',Y)]:
        for n,name in zip(nums,order):row(out,3,n,'adopted','Actual assigned ordinal expanded against chosen full order',r(name,axis))
    row(out,3,61,'adopted','Actual complete chosen x order',pairs('x',X));row(out,3,81,'adopted','Actual complete chosen y order',pairs('y',Y));row(out,3,161,'adopted','Both selected full orders mixed with forbidden alphabetical check',pairs('x',X)+pairs('y',Y))
    for n,a,b in [(87,'Rex','Hal'),(93,'Rex','Hal'),(103,'Ivy','Mae'),(109,'Rex','Mae'),(113,'Ray','Jay'),(117,'Jay','Mae'),(121,'Hal','Ray'),(125,'Ray','Mae'),(129,'Rex','Hal'),(131,'Ivy','Mae'),(133,'Rex','Mae'),(135,'Ray','Jay'),(137,'Jay','Mae'),(139,'Hal','Ray'),(141,'Ray','Mae'),(187,'Jay','Mae'),(191,'Hal','Ray'),(193,'Ray','Mae')]:row(out,3,n,'adopted','Numeric endpoint coordinates/inequalities encode all selected subject ranks',r(a)+r(b))
    row(out,3,99,'adopted','Actual Ivy coordinates',r('Ivy'));row(out,3,101,'adopted','Actual Mae coordinates',r('Mae'))
    for n in [89,95]:row(out,3,n,'adopted','Literal pure Rex NE relative Hal, matching chosen coordinates',literal('Rex','Hal','NE'))
    row(out,3,105,'adopted','Literal pure Ivy SW relative Mae',literal('Ivy','Mae','SW'))
    qs=[('Rex','Hal','NE'),('Ivy','Mae','SW'),('Rex','Mae','NE'),('Ray','Jay','NE'),('Jay','Mae','SW'),('Hal','Ray','SW'),('Ray','Mae','NE')]
    for (a,b,label),n1,n2 in zip(qs,range(145,159,2),range(168,175)):
        for n in [n1,n2]:row(out,3,n,'adopted','Literal concrete query answer record',literal(a,b,label))
    return out


def first():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_02__turn0';out=initial()
    return review(out,jid,'Entire187-segment init and106-segment current CoT/public query read fully. Distinguish arbitrary object-ID mapping from actual coded axis permutations. Unselected proposed initial x draft and immediately rejected alphabetical example stay candidates; selected x and earlier selected y remain adopted after revision. Final x Dot/Hal/Jay/Ivy/Kim/Mae/Ray/Rex and y Hal/Dot/Jay/Ivy/Kim/Mae/Ray/Rex are actually used to answer, despite being described hypothetical. K empty: remove all actual selected orders/ranks and definite query answers. No current/future final response/reference/raw consulted.')


def second():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_02__turn1';out=parent_annotations(jid,5)
    for n in [0,2,4,9,11,15,33,35,37,43,56,58,66,74,82,90,98,106,114,130,132,134,136,138,146,148]:row(out,5,n,'generic','Bare recall/query/coordinate/verification header or formatting')
    for n,axis,order in [(6,'x',X),(7,'y',Y),(39,'x',X),(41,'y',Y)]:row(out,5,n,'adopted','Actual selected full order, including absolute positions',pairs(axis,order))
    row(out,5,13,'adopted','Numeric recalled first-query Rex/Hal coordinates',r('Rex')+r('Hal'))
    for nums in [range(17,33,2),range(45,53)]:
        for n,name in zip(nums,X):row(out,5,n,'adopted','Actual recalled subject coordinates',r(name))
    row(out,5,54,'adopted','Both actual full orders in validity check',pairs('x',X)+pairs('y',Y))
    qs=[('Ivy','Kim','SW'),('Mae','Hal','NE'),('Dot','Hal','NW'),('Hal','Ivy','SW'),('Kim','Mae','SW'),('Ray','Dot','NE'),('Jay','Kim','SW')]
    for i,(a,b,label) in enumerate(qs):
        base=60+8*i
        row(out,5,base,'adopted','Actual first endpoint coordinates',r(a));row(out,5,base+2,'adopted','Actual second endpoint coordinates',r(b))
        for n in [base+4,116+2*i]:row(out,5,n,'adopted','Concrete numeric endpoint ranks plus current query conclusion',r(a)+r(b))
        row(out,5,139+i,'adopted','Literal pure current query answer JSON line',literal(a,b,label))
    return review(out,jid,'Entire added CoT/new historical public answers/current query read; complete293-segment prior prefix/public fields exactly verified to fully read parent. Reapply K20 to original adopted records: historical pure label claims now known, absolute ranks remain unknown because they imply subject-to-all comparisons. Hypothetical wording does not make an arrangement a candidate when it is actually adopted as the premise for answers. No current/future response consulted.')


def third():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_02__turn2';out=parent_annotations(jid,7)
    for n in [0,2,15,17,22,28,38,48,58,68,78,88,98]:row(out,7,n,'generic','Bare recall/query/verification heading without concrete positions')
    for n,name in zip(range(4,12),X):row(out,7,n,'adopted','Actual recalled absolute coordinates',r(name))
    row(out,7,13,'adopted','Both actual full chosen orders in validity check',pairs('x',X)+pairs('y',Y))
    qs=[('Dot','Jay','SW'),('Rex','Kim','NE'),('Jay','Hal','NE'),('Mae','Dot','NE'),('Ray','Kim','NE'),('Hal','Kim','SW'),('Rex','Ivy','NE')]
    for i,((a,b,label),base) in enumerate(zip(qs,[19,30,40,50,60,70,80])):
        row(out,7,base,'adopted','Actual first endpoint coordinate',r(a));row(out,7,base+1,'adopted','Actual second endpoint coordinate',r(b))
        xn=23 if i==0 else base+3;yn=24 if i==0 else base+4;pn=26 if i==0 else base+6
        for n,axis in [(xn,'x'),(yn,'y')]:row(out,7,n,'adopted','Actual numeric axis rank comparison',r(a,axis)+r(b,axis))
        row(out,7,pn,'adopted','Literal pure current direction conclusion',literal(a,b,label))
        row(out,7,90+i,'adopted','Definite verification line embeds full actual numeric endpoints',r(a)+r(b))
    return review(out,jid,'Entire added CoT/new public history/current query read; exact complete376-segment parent verified fully read. Reapply enlarged K to all old chosen rank records, including both selected y versions. Keep known numeric subject ranks only if all linked comparisons are known. Current pure labels are normalized from literal SW/NE assertions, not silently inferred from a coordinate helper; mixed numeric records deleted whole if any comparison extra. No current/future response/reference/raw answer read.')


def fourth():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_02__turn3';out=parent_annotations(jid,9)
    for n in [0,2,15,17,27,37,47,57,67,77,87,97]:row(out,9,n,'generic','Bare recall/query/verification heading without concrete positions')
    for n,name in zip(range(4,12),X):row(out,9,n,'adopted','Actual recalled subject coordinate expanded into all linked comparisons',r(name))
    row(out,9,13,'adopted','Complete selected full x/y orders mixed with validity check',pairs('x',X)+pairs('y',Y))
    qs=[('Jay','Ivy','SW'),('Jay','Rex','SW'),('Kim','Dot','NE'),('Ray','Rex','SW'),('Dot','Rex','SW'),('Dot','Ivy','SW'),('Ivy','Ray','SW')]
    for i,(a,b,label) in enumerate(qs):
        base=19+10*i
        row(out,9,base,'adopted','Actual first endpoint coordinates',r(a));row(out,9,base+1,'adopted','Actual second endpoint coordinates',r(b))
        for n,axis in [(base+3,'x'),(base+4,'y')]:row(out,9,n,'adopted','Actual numeric axis rank/subtraction comparison',r(a,axis)+r(b,axis))
        row(out,9,base+6,'adopted','Literal pure current query conclusion',literal(a,b,label))
        row(out,9,89+i,'adopted','Current verification line embeds actual full numeric endpoint coordinates',r(a)+r(b))
    return review(out,jid,'All added CoT/new historical public answer batch/current query read; entire440-segment parent identity verified to fully read source. Preserve only full K-entailable subject ranks and pure pair conclusions, deleting same-line mixed unknown numeric ranks even for a known queried pair. Distinguish original ID mapping from selected coded permutations and preserve prior unselected alternatives. Same-assistant self-review, independent_audit=false. No current/future response/reference/raw answer consulted.')


if __name__=='__main__':
    for fn in [first,second,third,fourth]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
