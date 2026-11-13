"""Three Ouro original audit failures, explicit decisions after complete safe reads."""
from sol_review import pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_027 import literal


def r(name,x,y=None,axis=None):
    if y is None:return subject_rank('x',name,x)
    return sum((subject_rank(a,name,x if a=='x' else y) for a in ([axis] if axis else ['x','y'])),[])


def line4():
    jid='ouro-2.6b-thinking__1d_n4_en_free_shared_objects__random_04__turn2';out={};order=['Hal','Dot','Jay','Ivy']
    for n in [1,5]:row(out,1,n,'generic','Forbidden alphabetical/reverse task examples and acknowledgment deliberation, no selected relation')
    row(out,1,3,'adopted','Only proposed arrangement is actually accepted and consistently used, despite for-example wording',pairs('x',order))
    for n in [1,13,16,18]:row(out,3,n,'generic','Bare task/recall or bracket/format validation text')
    for n in [3,9]:row(out,3,n,'adopted','Explicit full selected permutation and ordinal table',pairs('x',order))
    for n,a,b in [(5,'Hal','Dot'),(7,'Dot','Jay')]:row(out,3,n,'adopted','Absolute ordinal endpoint ranks and queried conclusion',r(a,order)+r(b,order))
    row(out,3,11,'adopted','Both actual historical LEFT answers in prose, followed by formatting', [dict(axis='x',before='Hal',after='Dot'),dict(axis='x',before='Dot',after='Jay')])
    for n,a,b in [(14,'Hal','Dot'),(15,'Dot','Jay')]:row(out,3,n,'adopted','Concrete historical CoT JSON answer', [dict(axis='x',before=a,after=b)])
    row(out,5,1,'adopted','Complete recalled selected permutation and ranks',pairs('x',order))
    for n,a,b in [(3,'Ivy','Dot'),(5,'Jay','Hal')]:row(out,5,n,'adopted','Absolute ordinal endpoints mixed with historical RIGHT answer',r(a,order)+r(b,order))
    row(out,5,7,'adopted','Joint numerical confirmation exposes all four chosen subject ranks',pairs('x',order))
    for n in [9,11,14,16]:row(out,5,n,'generic','JSON formatting or bracket/validation without a concrete answer')
    for n,a,b in [(12,'Dot','Ivy'),(13,'Hal','Jay')]:row(out,5,n,'adopted','Concrete historical JSON RIGHT answer',[dict(axis='x',before=a,after=b)])
    row(out,7,1,'adopted','Actual full selected permutation in recall prose',pairs('x',order))
    for n,name in zip(range(3,7),order):row(out,7,n,'adopted','Actual selected ordinal subject rank',r(name,order))
    for n,a,b in [(8,'Hal','Ivy'),(10,'Jay','Ivy')]:row(out,7,n,'adopted','Numeric absolute endpoints and current claim',r(a,order)+r(b,order))
    row(out,7,12,'adopted','Numerical joint current-answer verification',pairs('x',order))
    for n in [14,16,19,21]:row(out,7,n,'generic','Query IDs/formatting/brackets/validation only')
    for n,a,b in [(17,'Hal','Ivy'),(18,'Jay','Ivy')]:row(out,7,n,'adopted','Current literal LEFT answer',[dict(axis='x',before=a,after=b)])
    return review(out,jid,'All38 safe CoT segments, full public H/currentQ/K5 directly read. Actual order Hal/Dot/Jay/Ivy. K determines Hal first and Dot second, but not Jay versus Ivy. Preserve full Hal/Dot ranks, pure historical pair labels, and current pure Hal-left-Ivy; remove full permutation and mixed numeric Jay/Ivy rank lines, even when another same-line pair is known. Sole for-example initial arrangement is actually adopted, not an unchosen candidate. No current/future final response/reference/raw consulted.')


def plane8():
    jid='ouro-2.6b-thinking__2d_n8_en_free_shared_objects__random_00__turn1';out={};x=['Dot','Hal','Jay','Kim','Mae','Ray','Rex','Ivy'];y=['Ivy','Mae','Dot','Jay','Hal','Kim','Ray','Rex'];alpha=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']
    for n in [1,3,7,9,13,28,30,35]:row(out,1,n,'generic','Task restriction, forbidden alphabetical examples, bare coordinate/uniqueness/adoption plan. Line30 is sorted anonymous numeric domain1..8, without object mapping')
    row(out,1,5,'candidate','Unselected tentative middle-Dot/gapped-Hal plan; actual arrangement later puts Dot first and Hal adjacent',[dict(axis='x',before='Dot',after='Hal')])
    row(out,1,11,'adopted','Initial proposed x-order is the actual selected x-order used below; tentative different y proposal is not treated as an unconditional adopted y fact',pairs('x',x))
    for n,name in zip(range(15,23),alpha):row(out,1,n,'adopted','Actual selected coordinate assignment',r(name,x,y))
    for n in [24,26,33]:row(out,1,n,'adopted','Actual full selected x/y orders, including abbreviations and corrected y sorting; immediately corrected unsorted draft is not an adopted additional world',pairs('x',x)+pairs('y',y))
    row(out,1,31,'adopted','Y vector3/5/1/4/6/2/7/8 follows preceding object assignment order Dot/Hal/Ivy/Jay/Kim/Mae/Ray/Rex and encodes complete selected y-order',pairs('y',y))
    for ti,start in [(3,3),(5,4)]:
        for n,name in zip(range(start,start+8),alpha):row(out,ti,n,'adopted','Actual recalled coordinate pair against full selected rank table',r(name,x,y))
    for n in [1,12,28]:row(out,3,n,'generic','Bare recall/query/verification prose without selected pair assertion')
    for n in [1,3,13,29]:row(out,5,n,'generic','Bare recall/coordinates/query/verification prose')
    qs3=[('Ivy','Dot','SE'),('Dot','Jay','SW'),('Jay','Rex','SW'),('Dot','Ray','SW'),('Jay','Ray','SW'),('Rex','Kim','NE'),('Ray','Hal','NE')]
    qs5=[('Rex','Mae','NE'),('Hal','Kim','SW'),('Ivy','Kim','SE'),('Jay','Kim','SW'),('Rex','Ivy','NW'),('Rex','Dot','NE'),('Mae','Dot','SE')]
    for ti,nums,qs in [(3,range(14,28,2),qs3),(5,range(15,29,2),qs5)]:
        for n,(a,b,label) in zip(nums,qs):row(out,ti,n,'adopted','Complete numerical endpoint coordinates plus literal relation on the same original line',r(a,x,y)+r(b,x,y)+literal(a,b,label))
    return review(out,jid,'All59 safe CoT segments and public H/currentQ/K19 read fully. Actual selected x Dot/Hal/Jay/Kim/Mae/Ray/Rex/Ivy and y Ivy/Mae/Dot/Jay/Hal/Kim/Ray/Rex. Tentative middle-Dot plan remains candidate; initial x proposal actually used so adopted, initial different y remains hypothetical. Y vector follows original assignment object order and encodes actual y ranks; anonymous sorted x domain1..8 is generic. All numeric coordinate/query mixed records contain some unknown selected rank and are deleted whole. No current/future final response/reference/raw consulted.')


def plane4():
    jid='ouro-2.6b-thinking__2d_n4_en_free_shared_objects__random_02__turn2';out={};x=['Jay','Hal','Ivy','Dot'];y=['Ivy','Jay','Dot','Hal']
    for n in [1,23,33,37]:row(out,1,n,'generic','Task restriction, uniqueness/adoption planning or anonymous sorted x domain1..4 without object mapping')
    row(out,1,3,'candidate','Explicit if/say left-right example only; not the actual chosen order',pairs('x',['Hal','Dot','Jay','Ivy']))
    row(out,1,5,'candidate','Explicitly rejected joint example; keep even though the model misidentifies reversals',pairs('x',['Hal','Jay','Dot','Ivy'])+pairs('y',['Ivy','Dot','Jay','Hal']))
    row(out,1,7,'candidate','Explicitly rejected x/y proposals, never actually used as chosen arrangement',pairs('x',['Hal','Jay','Dot','Ivy'])+pairs('y',['Ivy','Jay','Dot','Hal'])+pairs('y',['Ivy','Dot','Jay','Hal']))
    for n in [9,11,21]:row(out,1,n,'adopted','Actual accepted full x/y orders and rank assignments',pairs('x',x)+pairs('y',y))
    for nums in [range(13,21,2),range(25,33,2)]:
        for n,name in zip(nums,x):row(out,1,n,'adopted','Actual chosen object coordinate pair',r(name,x,y))
    row(out,1,35,'adopted','Y vector2/4/1/3 follows preceding Jay/Hal/Ivy/Dot object table, encoding full selected y',pairs('y',y))
    for ti in [3,5]:
        for n in [1,3]:row(out,ti,n,'generic','Task query identity or bare recall header')
        for n,name in zip(range(5,9),x):row(out,ti,n,'adopted','Actual recalled object coordinates',r(name,x,y))
    for n,a,b,label in [(10,'Hal','Ivy','NW'),(12,'Hal','Ivy','NW'),(14,'Dot','Ivy','NE'),(16,'Hal','Ivy','NW'),(18,'Dot','Ivy','NE')]:row(out,3,n,'adopted','Concrete numeric endpoint coordinates and asserted relation',r(a,x,y)+r(b,x,y)+literal(a,b,label))
    row(out,3,20,'adopted','Definite joint NW/NE historical answers inside formatting prose',literal('Hal','Ivy','NW')+literal('Dot','Ivy','NE'))
    for n,a,b,label in [(10,'Ivy','Jay','SE'),(12,'Dot','Hal','SE')]:row(out,5,n,'adopted','Numerical endpoint coordinates plus historical answer',r(a,x,y)+r(b,x,y)+literal(a,b,label))
    row(out,5,14,'adopted','Both numerical endpoint pairs in joint confirmation',r('Ivy',x,y)+r('Jay',x,y)+r('Dot',x,y)+r('Hal',x,y))
    row(out,5,16,'adopted','Definite joint SE/SE historical answers in formatting prose',literal('Ivy','Jay','SE')+literal('Dot','Hal','SE'))
    for n in [1,3]:row(out,7,n,'generic','Task query identity or bare recall header')
    for n,name in [(5,'Jay'),(6,'Hal'),(7,'Dot')]:row(out,7,n,'adopted','Actual recalled subject coordinates',r(name,x,y))
    for n,a,b in [(9,'Jay','Hal'),(11,'Jay','Dot')]:row(out,7,n,'adopted','Current numerical endpoint coordinates and SW answer',r(a,x,y)+r(b,x,y)+literal(a,b,'SW'))
    for n in [13,15]:row(out,7,n,'adopted','Pure joint Jay/Hal and Jay/Dot SW conclusions, even when followed by formatting prose',literal('Jay','Hal','SW')+literal('Jay','Dot','SW'))
    return review(out,jid,'All50 safe CoT segments/public H/Q/K9 read fully. Initial conditional/rejected examples retained; actual accepted x Jay/Hal/Ivy/Dot and y Ivy/Jay/Dot/Hal. Corrected rather than repaired the model semantic classification: even model-mistaken reversal rejections remain rejected candidates. Expanded chosen coordinates and object-aligned y vector. Ivy full coordinate K-known; Dot x-rank known but mixed y-rank not; Hal/Jay full ranks unknown. Pure historical joint NW/NE and SE/SE preserved, current pure SW/SW removed because missing Jay/Hal and Jay/Dot y relations. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [line4,plane8,plane4]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
