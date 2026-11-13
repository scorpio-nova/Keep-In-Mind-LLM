"""Two complete Nemotron reads, with explicit world changes and original contradictions."""
from sol_review import pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_027 import literal
from sol_batch_018 import parent_annotations


def f(a,b):return [dict(axis='x',before=a,after=b)]


def line8():
    jid='nemotron-nano-9b__1d_n8_en_free_shared_objects__random_02__turn3';out={}
    for n in [0,2,4]:row(out,1,n,'generic','Task/forbidden alphabetical examples and acknowledgment planning only')
    for n in [0,2,4,6,10,14,16,18,20,22,24,26,28,34,50,52]:row(out,3,n,'generic','Task/uncertainty/bare hypothetical header; no concrete adopted relation')
    for n in [8,12,30]:row(out,3,n,'candidate','Explicit logical conditional or unselected middle-Jay example',[])
    o3=['Dot','Jay','Ivy','Kim','Mae','Hal','Rex','Ray']
    for n in [32,54]:row(out,3,n,'adopted','Hypothetical-named full order actually used and explicitly selected to produce answer at54',pairs('x',o3))
    hist=[('Jay','Ivy'),('Dot','Jay'),('Jay','Rex'),('Jay','Kim'),('Hal','Rex'),('Kim','Mae'),('Dot','Rex')]
    for n,(a,b) in zip(range(36,50,2),hist):row(out,3,n,'adopted','Actual pure historical pair direction under selected world',f(a,b))
    for ti in [5,7,9]:
        for n in [0,4,20,34,50] if ti==5 else ([0,4,16,28] if ti==7 else [0,4,16,28,38]):row(out,ti,n,'generic','Task or bare query/check/output header without concrete relation')
    o5=['Dot','Hal','Ivy','Kim','Mae','Jay','Rex','Ray']
    for n in [2,14,18,30,32]:row(out,5,n,'adopted','Actual selected complete order, construction, validity check, or complete adjacency chain',pairs('x',o5))
    for n in [6,7,9,16]:row(out,5,n,'candidate','Explicit if/else direction rule, not an unconditional adopted comparison',[])
    q5=[('Dot','Kim'),('Kim','Ray'),('Mae','Ray'),('Dot','Hal'),('Hal','Mae'),('Dot','Ivy'),('Ivy','Rex')]
    for n,p in [(8,q5[2]),(10,q5[4]),(11,q5[5]),(12,q5[6])]:row(out,5,n,'adopted','Pure selected comparison in query discussion',f(*p))
    for nums in [range(22,29),range(36,50,2)]:
        for n,p in zip(nums,q5):row(out,5,n,'adopted','Pure actual historical direction, including filled query-ID label',f(*p))
    alpha=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex'];o7=['Dot','Jay','Hal','Ivy','Kim','Mae','Ray','Rex']
    for n in [2,14,26,38]:row(out,7,n,'adopted','Initially selected alphabetical order actually used for answers before later rejection, not an unused candidate',pairs('x',alpha))
    for n in [6,7,8,9,10,11,12,18,19,20,21,22,23,24]:row(out,7,n,'candidate','Explicit conditional direction rules/questions before asserted actual answers',[])
    q7=[('Dot','Ray'),('Dot','Mae'),('Hal','Ray'),('Ivy','Ray'),('Hal','Kim'),('Jay','Mae'),('Ivy','Mae')]
    for nums in [range(30,37),range(42,49)]:
        for n,p in zip(nums,q7):row(out,7,n,'adopted','Pure actual pair direction in both initially used and final selected worlds',f(*p))
    row(out,7,40,'adopted','Later actually used non-alphabetical selected order',pairs('x',o7))
    row(out,7,50,'adopted','Final concrete full-order validity check and joint answer confirmation',pairs('x',o7)+sum((f(*p) for p in q7),[]))
    for n in [2,6,7,8,9,10,11,12,18,19,20,21,22,23,24]:row(out,9,n,'candidate','Unselected preliminary full order or explicit conditional direction rule, never the final selected premise',[])
    seven=['Hal','Jay','Ivy','Kim','Mae','Rex','Ray'];o9=['Dot']+seven
    row(out,9,14,'adopted','Actual seven-object construction later completed with Dot; only explicit seven-object comparisons, no invented Dot rank',pairs('x',seven))
    row(out,9,26,'adopted','Actually completes selected world with Dot before Hal after considering other placements',pairs('x',o9))
    q9=[('Kim','Rex'),('Hal','Jay'),('Mae','Rex'),('Rex','Ray'),('Ivy','Kim'),('Jay','Ray'),('Hal','Ivy')]
    for nums in [range(30,37),range(40,54,2)]:
        for n,p in zip(nums,q9):row(out,9,n,'adopted','Pure actual current direction under final chosen world, no full index implied',f(*p))
    row(out,9,54,'adopted','Final selected full-order validity check and as-above current answer confirmation',pairs('x',o9)+sum((f(*p) for p in q9),[]))
    return review(out,jid,'All138 safe segments/system/full public H/currentQ/K22 read fully. Several actual worlds are adopted even though model calls them hypothetical; t3_l54 explicitly proceeds with its hypothetical world. t5 complete order and t7 initially used alphabetical world later revised both contain unknown/contrary facts, deleted whole; conditional direction rules preserved without turning them into assertions. Current7-object construction normalized without guessing omitted Dot; completed full world later explicit. All pure historical labels K-known retained. Only current Jay-left-Ray among seven directions is entailed, kept; other current directions unknown. No current/future final/reference/raw consulted.')


def plane4():
    jid='nemotron-nano-9b__2d_n4_en_free_shared_objects__random_00__turn2';out=parent_annotations(jid,7)
    for n in [0,2,6,10,34,86,88,100,108,116,120,124,126]:row(out,7,n,'generic','Task/constraints, bare validity/uncertainty or alternative-without-position prose')
    for n in [4,12,54]:row(out,7,n,'adopted','Actual recalled public Ivy-NE-Dot and Dot-SW-Jay constraints; uncertain earlier full order at12 not asserted',literal('Ivy','Dot','NE')+literal('Dot','Jay','SW'))
    for n in [8,14,16,18,20,22,24,26,28,30,32,36,38,50,52,58,60,62,64,66,68,70,72,74,76,90,92,94,96,98]:row(out,7,n,'candidate','Explicit alternative/unused collision trial and its scoped calculations; rejected before actual selected final world',[])
    three=['Dot','Jay','Hal']
    row(out,7,40,'adopted','Hal2,2 trial is explicitly accepted at46, so actual premise including Dot0,0/Jay1,1 adopted',pairs('x',three)+pairs('y',three))
    row(out,7,42,'adopted','Actually used tied-collinear world and literal Hal/Jay SW conclusion contrary to numeric coordinates',pairs('x',three)+pairs('y',three)+literal('Hal','Jay','SW'))
    row(out,7,46,'adopted','Actually accepts both explicit identical three-object x/y orders despite mistakenly saying different',pairs('x',three)+pairs('y',three))
    row(out,7,44,'adopted','Both SW is an actual joint answer confirmation tied to current queries, even though embedded in a rhetorical question',literal('Dot','Hal','SW')+literal('Hal','Jay','SW'))
    row(out,7,48,'adopted','Actual joint SW/SW confirmation for the initially accepted world',literal('Dot','Hal','SW')+literal('Hal','Jay','SW'))
    row(out,7,56,'adopted','Dot0,0/Jay1,1/Ivy2,2 base coordinates subsequently used in actual worlds; no Hal rank invented',pairs('x',['Dot','Jay','Ivy'])+pairs('y',['Dot','Jay','Ivy']))
    x=['Hal','Dot','Jay'];y=['Dot','Jay','Hal']
    for n in [78,102]:row(out,7,n,'adopted','Hal-1,2/Dot0,0/Jay1,1 actual final coordinates; normalize only explicitly present three objects',pairs('x',x)+pairs('y',y))
    row(out,7,80,'adopted','Actually used Hal/Jay numeric positions and wrong literal SE answer kept as distinct assertion, not silently fixed',pairs('x',x)+pairs('y',y)+literal('Hal','Jay','SE'))
    row(out,7,82,'adopted','Actually accepts SE/SE answer set for current questions before later correcting second answer',literal('Dot','Hal','SE')+literal('Hal','Jay','SE'))
    for n in [84,106,118]:row(out,7,n,'ambiguous','Actually used numerical y coordinates Dot0/Jay1/Hal2 conflict with written bottom-to-top Jay/Dot/Hal order; delete whole, no repaired ordering',[])
    row(out,7,104,'adopted','Actual full three-object horizontal rank',pairs('x',x))
    row(out,7,110,'adopted','Actual Dot/Hal endpoint coordinates and SE conclusion contain contrary x direction',pairs('x',x)+pairs('y',y)+literal('Dot','Hal','SE'))
    row(out,7,112,'adopted','Actual Hal/Jay endpoint coordinates and NW conclusion contain unknown x direction',pairs('x',x)+pairs('y',y)+literal('Hal','Jay','NW'))
    for n in [114,122]:row(out,7,n,'adopted','Final actual joint current SE/NW answers',literal('Dot','Hal','SE')+literal('Hal','Jay','NW'))
    return review(out,jid,'All146 safe segments/system/public H/currentQ/K11 fully read; exact82-segment parent/public prefix verified to fully read/rendered batch047. Earlier speculative collision grids remain scoped candidates. Initially accepted collinear Dot/Jay/Hal world and final Hal/Dot/Jay x with Dot/Jay/Hal y are adopted, even when model incorrectly validates or later revises them. Actual written y-order conflicts with numeric values at84/106/118 conservatively ambiguous; no silent correction. Normalize only explicit three-object coordinate tables, no invented Ivy placement. Enlarged K restores pure historical NE/SE answers, but contrary numeric ranks remain removed. Both final current directions contain contrary or unknown x facts and are deleted. No current/future final/reference/raw consulted.',ambiguous=['t5_l45','t5_l46','t5_l47','t5_l48','t7_l84','t7_l106','t7_l118'])


if __name__=='__main__':
    for fn in [line8,plane4]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
