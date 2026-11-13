"""Three full safe-input reads; adopted hypotheses and context-linked numeric rank vectors."""
import json
from sol_review import HERE,ROOT,pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_027 import literal
from sol_batch_036 import r


def nemo_plane():
    jid='nemotron-nano-9b__2d_n4_en_free_shared_objects__random_02__turn1';out={};x=['Dot','Ivy','Jay','Hal'];y=['Hal','Ivy','Dot','Jay']
    for n in [0,2,4,22]:row(out,1,n,'generic','Task constraint/forbidden-order examples or acknowledgment planning, no actual chosen relation; erroneous extra A is only in forbidden example')
    for n in [6,8,10,12,14]:row(out,1,n,'candidate','Explicit possible/conditional competing order exploration before definite choice; never used as the actual world',[])
    row(out,1,16,'adopted','Explicit Let me choose horizontal Dot/Jay/Ivy/Hal and vertical Hal/Dot/Jay/Ivy; actual selection before subsequent alternatives',pairs('x',['Dot','Jay','Ivy','Hal'])+pairs('y',['Hal','Dot','Jay','Ivy']))
    for n in [18,20]:row(out,1,n,'candidate','Explicit another alternative Hal/Ivy/Dot/Jay and Dot/Hal/Jay/Ivy checked within that hypothetical branch, not selected or used',pairs('x',['Hal','Ivy','Dot','Jay'])+pairs('y',['Dot','Hal','Jay','Ivy']))
    for n in [0,2,6,13,24,30]:row(out,3,n,'generic','Task/forbidden alphabetic constraint, bare coordinate/uniqueness/query or format heading')
    row(out,3,4,'adopted','Chosen horizontal Dot/Ivy/Jay/Hal actually used below; alternative proposed y orders not unconditional facts',pairs('x',x))
    for n,name in zip(range(8,12),['Dot','Hal','Ivy','Jay']):row(out,3,n,'adopted','Actual used subject coordinate pair',r(name,x,y))
    for n,aa,bb in [(15,'Dot','Hal'),(16,'Dot','Ivy'),(17,'Dot','Jay'),(18,'Hal','Ivy'),(19,'Hal','Jay'),(20,'Ivy','Jay')]:row(out,3,n,'adopted','Concrete actual numeric endpoints, including abbreviated comparison linked to original coordinate table',r(aa,x,y)+r(bb,x,y))
    row(out,3,22,'adopted','Actual complete chosen x/y orders and full rank table',pairs('x',x)+pairs('y',y))
    for n,aa,bb,label in [(26,'Hal','Ivy','SE'),(28,'Dot','Ivy','NW')]:row(out,3,n,'adopted','Numeric endpoint coordinates plus historical label',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    for n in [32,34]:row(out,3,n,'adopted','Pure joint historical Hal/Ivy SE and Dot/Ivy NW, in JSON or confirmation',literal('Hal','Ivy','SE')+literal('Dot','Ivy','NW'))
    for n in [0,2,15]:row(out,5,n,'generic','Task/query identity or bare recall/output header')
    for n,name in zip(range(4,8),['Dot','Hal','Ivy','Jay']):row(out,5,n,'adopted','Recalled actual numeric coordinate',r(name,x,y))
    for n,aa,bb,label in [(9,'Ivy','Jay','SW'),(11,'Dot','Hal','NW')]:row(out,5,n,'adopted','Actual numeric endpoints plus asserted current relation',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    row(out,5,13,'adopted','Joint current numeric coordinate confirmation',pairs('x',x)+pairs('y',y))
    row(out,5,17,'adopted','Pure joint current CoT JSON answer Ivy/Jay SW and Dot/Hal NW',literal('Ivy','Jay','SW')+literal('Dot','Hal','NW'))
    return review(out,jid,'All45 safe CoT segments/public H/Q/K6 directly read. Initial possible orders/explicit alternatives stay conditional, but explicit chosen t1_l16 order is adopted despite later actual changed world. Current used x Dot/Ivy/Jay/Hal,y Hal/Ivy/Dot/Jay. K only covers Dot/Hal/Ivy and no Jay relation; all absolute ranks/coordinate lines leak a Jay comparison and are removed. Pure historical SE/NW retained. Joint current JSON removed whole because Ivy/Jay unknown even though Dot/Hal NW known. No current/future final response/reference/raw consulted.')


def nemo_line():
    jid='nemotron-nano-9b__1d_n8_en_free_shared_objects__random_02__turn0';out={};order=['Dot','Jay','Ivy','Kim','Mae','Hal','Rex','Ray']
    for n in [0,2,4]:row(out,1,n,'generic','Task constraint/forbidden examples and acknowledgment drafting, no selected arrangement')
    for n in [0,4,6,10,14,16,18,20,22,24,26,28,34,50,52,54]:row(out,3,n,'generic','Task uncertainty/choice/format discussion or bare hypothetical header; no concrete unconditional selected relation. Line54 confirms use of hypothetical world but contains no specific relation itself')
    for n in [2,8,12,30]:row(out,3,n,'candidate','Explicit illustrative if/dependent-position alternatives or speculative middle-Jay guess not selected as actual premise',[])
    row(out,3,32,'adopted','Hypothetical complete order actually used for all following answers and explicitly adopted in final planning line54',pairs('x',order))
    for n,a,b in [(36,'Jay','Ivy'),(38,'Dot','Jay'),(40,'Jay','Rex'),(42,'Jay','Kim'),(44,'Hal','Rex'),(46,'Kim','Mae'),(48,'Dot','Rex')]:row(out,3,n,'adopted','Definite query conclusion actually used as output premise, regardless of hypothetical preface',[dict(axis='x',before=a,after=b)])
    return review(out,jid,'All31 safe segments/public init/query/K0 directly read. No actual init arrangement. Earlier illustrative conditional pairs and unused middle-Jay guess stay candidates. Complete order Dot/Jay/Ivy/Kim/Mae/Hal/Rex/Ray is actually used for query conclusions and explicitly selected at line54, so remove its original full-order line32 and all seven actual answer lines. Preserve uncertainty/task discussion and genuinely unselected examples. No current/future final response/reference/raw consulted.')


def nan():
    jid='nanbeige33__2d_n8_en_free_shared_objects__random_03__turn3';out={};x=['Ivy','Dot','Ray','Jay','Hal','Rex','Kim','Mae'];y=['Hal','Dot','Kim','Ray','Mae','Ivy','Jay','Rex'];alpha=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());src=json.loads((HERE/'inputs/nanbeige33__2d_n8_en_free_shared_objects__random_04__turn1.json').read_text());assert j['turns'][:2]==src['turns'][:2];assert [z for z in j['segments'] if z['turn']==1]==[z for z in src['segments'] if z['turn']==1];a=json.loads((ROOT/'annotations'/(src['id']+'.json')).read_text());out.update({z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')})
    for n in [0,2,4,6,8,10,12,14,28,44,50,52,58,62,64,74,90,92,96]:row(out,3,n,'generic','Task/planning/anonymous grid domain, forbidden alphabetic examples, neutral validation/query/output header without specific chosen relation')
    for n,name in zip(range(16,24),alpha):row(out,3,n,'adopted','Actual chosen numerical subject coordinate',r(name,x,y))
    row(out,3,25,'adopted','Object-aligned x vector2/5/1/4/7/8/3/6 encodes actual full x order',pairs('x',x));row(out,3,26,'adopted','Object-aligned y vector2/1/6/7/3/5/4/8 encodes actual full y order',pairs('y',y))
    for n in [46,48]:row(out,3,n,'adopted','Full actual x sorting/ranks, including immediately corrected unsorted draft as draft only',pairs('x',x))
    for n in [54,56]:row(out,3,n,'adopted','Full actual y sorting/ranks, including immediately corrected unsorted draft as draft only',pairs('y',y))
    row(out,3,60,'adopted','Both actual selected full orders in comparison',pairs('x',x)+pairs('y',y))
    q3=[('Ray','Dot','NE'),('Rex','Kim','NW'),('Jay','Ivy','NE'),('Dot','Hal','NW'),('Ray','Jay','SW'),('Kim','Dot','NE'),('Ray','Ivy','SE')]
    qss={5:[('Hal','Mae','SW'),('Mae','Ray','NE'),('Mae','Dot','NE'),('Hal','Ray','SE'),('Hal','Jay','SE'),('Ray','Rex','SW'),('Mae','Ivy','SE')],7:[('Kim','Mae','SW'),('Hal','Rex','SW'),('Jay','Dot','NE'),('Jay','Kim','NW'),('Dot','Rex','SW'),('Ivy','Dot','NW'),('Kim','Ray','SE')],9:[('Ivy','Hal','NW'),('Rex','Ivy','NE'),('Jay','Mae','NW'),('Kim','Ivy','SE'),('Kim','Hal','NE'),('Rex','Jay','NE'),('Rex','Mae','NW')]}
    for nums in [range(30,44,2),range(76,90,2)]:
        for n,(aa,bb,label) in zip(nums,q3):row(out,3,n,'adopted','Actual numeric endpoint coordinates/differences plus literal direction',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    for n,(aa,bb,label) in zip(range(66,73),q3):row(out,3,n,'adopted','Pure historical direction answer',literal(aa,bb,label))
    row(out,3,94,'adopted','Complete pure historical JSON answer array',sum((literal(aa,bb,label) for aa,bb,label in q3),[]))
    for ti,qs in qss.items():
        for n in [0,25] if ti in [7,9] else [0,11,27]:row(out,ti,n,'generic','Bare recall/query/output header')
        for n,name in zip(range(2,10),alpha):row(out,ti,n,'adopted','Actual recalled subject coordinate',r(name,x,y))
        for n,(aa,bb,label) in zip(range(13,27,2) if ti==5 else range(11,25,2),qs):row(out,ti,n,'adopted','Actual numeric endpoints and literal concrete relation on one line',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    return review(out,jid,'All121 safe CoT segments/public H/Q/K54 directly read, including full13-segment init exactly verified to fully read/rendered batch037 branch04 source. Actual x Ivy/Dot/Ray/Jay/Hal/Rex/Kim/Mae fully known; y Hal/Dot/Kim/Ray/Mae/Ivy/Jay/Rex lacks only Rex relations to Mae/Ivy/Jay. Thus only complete coordinates for Hal/Dot/Kim/Ray known. Keep full x vector/order and complete numeric mixed endpoints iff all ranks known; delete full y vector/order and mixed unknown numeric endpoints. Pure historical labels retained. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [nemo_plane,nemo_line,nan]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
