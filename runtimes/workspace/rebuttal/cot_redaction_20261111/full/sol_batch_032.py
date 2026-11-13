"""Qwen122 plane-N4 branch04 complete direct read, including818-segment init."""
import json
from sol_review import HERE,pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_027 import literal
X=['Dot','Ivy','Hal','Jay'];Y=['Hal','Dot','Jay','Ivy']
def r(name,axes='xy'):
    return sum((subject_rank(axis,name,X if axis=='x' else Y) for axis in axes),[])

def first():
    jid='qwen122__2d_n4_en_free_shared_objects__random_04__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());out={}
    # These are explicit case-specific regions fully read in four bounded outputs.
    # The long184..873 block is pure acknowledgment/output/no-leak deliberation.
    generic_regions=[(0,24),(27,51),(53,105),(108,110),(112,173),(176,177),(182,873)]
    for seg in j['segments']:
        if seg['turn']!=1:continue
        n=int(seg['id'].split('_l')[1])
        if any(lo<=n<=hi for lo,hi in generic_regions):row(out,1,n,'generic','Directly read task/constraint, forbidden alphabetical example or acknowledgment/output-only deliberation, no concrete selected relation')
    for n in [25,106,111,174,178,179]:row(out,1,n,'adopted','Chosen actual x-order, including chosen-order reverse J/H/I/D in inequality check',pairs('x',X))
    for n in [26,107,175]:row(out,1,n,'adopted','Chosen actual y-order, including abbreviated selected list',pairs('y',Y))
    for n in [52,180,181]:row(out,1,n,'adopted','Both actual chosen x/y lists in validity check, including reverse of selected x',pairs('x',X)+pairs('y',Y))
    for n in [0,1,2,6,7,8,13,19,20,28,36,37,38,39,40,42,44,45,50,52,58,64,70,71,72,73,74,76,77,78,79,80,82,85,86,87,88,92,103,105,106,107,108,110,111,113,114,115,116,117,121]:row(out,3,n,'generic','Bare recall/query/coordinate heading, anonymous axis direction or format/template/verification instruction')
    for n in [3,10,43,47,89,93]:row(out,3,n,'adopted','Actual full selected x-order, including abbreviation mapping and rank table',pairs('x',X))
    for n in [4,11,46,90,94]:row(out,3,n,'adopted','Actual full selected y-order, including abbreviation mapping and rank table',pairs('y',Y))
    for n in [48,49]:row(out,3,n,'adopted','Chosen x and y lists and explicit reverse-x in validity comparison',pairs('x',X)+pairs('y',Y))
    for nums in [range(14,18),range(53,57)]:
        for n,name in zip(nums,X):row(out,3,n,'adopted','Actual selected subject coordinates',r(name))
    for n,name in [(21,'Jay'),(22,'Hal'),(29,'Ivy'),(30,'Dot')]:row(out,3,n,'adopted','Actual endpoint coordinates',r(name))
    for n,aa,bb,axis in [(23,'Jay','Hal','x'),(24,'Jay','Hal','y'),(31,'Ivy','Dot','x'),(32,'Ivy','Dot','y'),(60,'Jay','Hal','x'),(61,'Jay','Hal','y'),(66,'Ivy','Dot','x'),(67,'Ivy','Dot','y')]:row(out,3,n,'adopted','Numeric actual endpoint axis rank comparison',r(aa,axis)+r(bb,axis))
    for n,aa,bb in [(25,'Jay','Hal'),(26,'Jay','Hal'),(33,'Ivy','Dot'),(34,'Ivy','Dot'),(62,'Jay','Hal'),(68,'Ivy','Dot'),(97,'Jay','Hal'),(100,'Ivy','Dot')]:row(out,3,n,'adopted','Literal pure actual query NE conclusion',literal(aa,bb,'NE'))
    for n,aa,bb in [(59,'Jay','Hal'),(65,'Ivy','Dot'),(96,'Jay','Hal'),(99,'Ivy','Dot')]:row(out,3,n,'adopted','Concrete actual numeric endpoint coordinate pair',r(aa)+r(bb))
    for n in [83,102,119]:row(out,3,n,'adopted','Both-NE concrete answer array or paraphrase bound to two query IDs',literal('Jay','Hal','NE')+literal('Ivy','Dot','NE'))
    return review(out,jid,'All818 init and99 current CoT segments, system/public history/current query/K fully read in untruncated bounded outputs. Direct case-specific generic ranges cover only actually read task/acknowledgment/output deliberation, never a keyword default. Chosen x Dot/Ivy/Hal/Jay and y Hal/Dot/Jay/Ivy are adopted from25/26 onward; abbreviation/reversed selected x J/H/I/D and paired validity checks encode actual world. Preserve neutral no-output word-by-word checks and prohibited alphabetic examples; delete chosen orders, full numeric ranks and both-NE answer paraphrases because K empty. No current/future response/reference/raw answer consulted.')


def extension(turn):
    assert turn in [1,2]
    jid=f'qwen122__2d_n4_en_free_shared_objects__random_04__turn{turn}';ti=3+2*turn;out=parent_annotations(jid,ti)
    for n in [0,1,5,11,18,25,28,29,30,31,32,33,35]:row(out,ti,n,'generic','Bare arrangement/query heading or output order/label-domain instructions')
    row(out,ti,2,'adopted','Actual full recalled x-order',pairs('x',X));row(out,ti,3,'adopted','Actual full recalled y-order',pairs('y',Y))
    for n,name in zip(range(6,10),X):row(out,ti,n,'adopted','Actual recalled subject coordinates',r(name))
    qs=[('Dot','Jay','SW'),('Dot','Hal','NW')] if turn==1 else [('Ivy','Jay','NW'),('Hal','Ivy','SE')]
    for (aa,bb,label),base in zip(qs,[12,19]):
        row(out,ti,base,'adopted','Actual first endpoint coordinates',r(aa));row(out,ti,base+1,'adopted','Actual second endpoint coordinates',r(bb))
        for n,axis in [(base+2,'x'),(base+3,'y')]:row(out,ti,n,'adopted','Numeric actual selected endpoint axis ranks',r(aa,axis)+r(bb,axis))
        row(out,ti,base+4,'adopted','Literal pure actual query conclusion',literal(aa,bb,label))
    row(out,ti,26,'adopted','Complete concrete actual CoT answer JSON',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    return review(out,jid,'All30 added CoT segments/new historical public answers/current query read; entire prior safe CoT/public prefix identity checked to fully read source. Reapply K4 or K9 to every original chosen rank/order/pair. At final prefix Dot full x/y ranks known, Hal complete y known; other mixed ranks remain unknown. Keep only known pure historical labels and fully entailed ranks, remove current mixed numeric endpoint lines and full answer JSON if any extra. Long original acknowledgment deliberation remains unchanged. No current/future response/reference/raw answer read.')


if __name__=='__main__':
    for fn in [first,lambda:extension(1),lambda:extension(2)]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
