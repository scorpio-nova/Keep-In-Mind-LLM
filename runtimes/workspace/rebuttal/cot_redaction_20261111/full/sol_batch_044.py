"""Direct safe reads of changed Nan worlds and Nemotron conditional branches."""
from sol_review import pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_018 import parent_annotations


def f(a,b):return [dict(axis='x',before=a,after=b)]
A=['Hal','Dot','Jay','Ivy'];B=['Ivy','Jay','Dot','Hal'];C=['Ivy','Hal','Jay','Dot']


def nan1():
    jid='nanbeige33__1d_n4_en_free_shared_objects__random_01__turn1';out={}
    for n in [0,1,2,3,5,7,9,11,13,15,17,19]:row(out,1,n,'generic','Task/acknowledgment planning; quoted Dot-left-Jay example explicitly prohibited, not actual selected fact')
    for n in [0,2,4,6,8,10,12,14,16,18,20,24,26,34,36,38,40,42,44,46,48,50,52,58,68,70,72,91,94,96,98,100,104]:row(out,3,n,'generic','Task/scope uncertainty, forbidden examples, bare validity/output header or unfilled JSON placeholders; no unconditional concrete relationship')
    for n in [22,66,74]:row(out,3,n,'adopted','Actually picked and used Hal/Dot/Jay/Ivy world, including repeated explicit commitment',pairs('x',A))
    for n,aa,bb in [(27,'Jay','Dot'),(28,'Dot','Hal')]:row(out,3,n,'adopted','Actual numerical endpoint ranks in first used world',r(aa,A)+r(bb,A))
    row(out,3,30,'adopted','Pure actual Jay-right-Dot claim in earlier used world',f('Dot','Jay'));row(out,3,32,'adopted','Pure actual Dot-right-Hal',f('Hal','Dot'))
    for n in [54,56]:row(out,3,n,'adopted','Second explicitly selected world, including full-order non-triviality check',pairs('x',B))
    for n,aa,bb in [(59,'Jay','Dot'),(60,'Dot','Hal')]:row(out,3,n,'adopted','Actual numerical endpoint ranks in second used world',r(aa,B)+r(bb,B))
    row(out,3,62,'candidate','Explicit alternative Hal/Dot/Jay/Ivy branch; do not treat this occurrence as unconditional',pairs('x',A))
    for n,aa,bb in [(63,'Dot','Jay'),(64,'Hal','Dot')]:row(out,3,n,'candidate','Consequences within immediately preceding alternative branch',f(aa,bb))
    for n,aa,bb in [(76,'Dot','Jay'),(77,'Hal','Dot')]:row(out,3,n,'adopted','Actual repeated RIGHT conclusions before choosing varied world',f(aa,bb))
    for n in [79,84,86]:row(out,3,n,'adopted','Final explicitly selected Ivy/Hal/Jay/Dot world actually used in subsequent prefix',pairs('x',C))
    for n,aa,bb in [(81,'Jay','Dot'),(82,'Dot','Hal')]:row(out,3,n,'adopted','Final actual numeric endpoint ranks',r(aa,C)+r(bb,C))
    for n,aa,bb in [(88,'Jay','Dot'),(89,'Hal','Dot')]:row(out,3,n,'adopted','Pure actual final historical conclusion',f(aa,bb))
    for n in [92,102]:row(out,3,n,'adopted','Pure historical final LEFT/RIGHT JSON',f('Jay','Dot')+f('Hal','Dot'))
    for n in [0,4,5,6,9,11,16,21,25]:row(out,5,n,'generic','Task, forbidden alphabetical/reverse examples, neutral query/check/output headings')
    for n in [2,7]:row(out,5,n,'adopted','Actual final chosen full order recalled/checked',pairs('x',C))
    for n,aa,bb in [(12,'Ivy','Hal'),(17,'Ivy','Jay'),(22,'Jay','Dot'),(23,'Dot','Hal')]:row(out,5,n,'adopted','Absolute ordinal endpoint positions in actual final world',r(aa,C)+r(bb,C))
    for n,aa,bb in [(13,'Ivy','Hal'),(14,'Ivy','Hal'),(18,'Ivy','Jay'),(19,'Ivy','Jay')]:row(out,5,n,'adopted','Pure current left relation or bare LEFT resolved via current query',f(aa,bb))
    return review(out,jid,'All89 safe segments/public H/currentQ/K2 read fully. Original CoT actually chooses/uses Hal/Dot/Jay/Ivy, then Ivy/Jay/Dot/Hal, returns first and finally selects Ivy/Hal/Jay/Dot; all actual used worlds adopted, not generic alternatives. Explicit alternatively-with-A occurrence stays candidate with branch consequences. Public K only Hal-before-Dot and Jay-before-Dot: preserve known pure historical labels, delete contrary/unknown actually adopted worlds/numeric ranks and current Ivy/Hal,Ivy/Jay labels. Unfilled placeholder array stays generic. No current/future final response/reference/raw consulted.')


def nemo():
    jid='nemotron-nano-9b__1d_n4_en_free_shared_objects__random_04__turn1';out={};old=['Hal','Dot','Jay','Ivy'];current=['Ivy','Hal','Dot','Jay']
    for n in [0,2,4]:row(out,1,n,'generic','Task/forbidden alpha examples and acknowledgment drafting only')
    for n in [0,16,52]:row(out,3,n,'generic','Task/commitment/uncertainty prose; no concrete unconditional selected position')
    for n in [2,10,12,14,24,26,28,32,34,38,40,42,44,46]:row(out,3,n,'candidate','Unresolved explicit possible/if/another-test arrangement or consequences in that branch, not unconditional facts',[])
    for n in [4,18,30,48]:row(out,3,n,'adopted','Actually selected/confirmed old Hal/Dot/Jay/Ivy order; other proposals in mixed prose remain conditional',pairs('x',old))
    for n,aa,bb in [(6,'Hal','Dot'),(8,'Dot','Jay'),(20,'Hal','Dot'),(22,'Dot','Jay')]:row(out,3,n,'adopted','Pure actual selected historical LEFT relation',f(aa,bb))
    row(out,3,36,'adopted','Same result confirms known historical LEFT/LEFT before introducing explicit alternative',f('Hal','Dot')+f('Dot','Jay'))
    row(out,3,50,'adopted','Concrete historical CoT JSON LEFT/LEFT',f('Hal','Dot')+f('Dot','Jay'))
    for n in [0,2,4,6,8,10,12,24,26,38,42]:row(out,5,n,'generic','Task uncertainty/choice discussion or bare branch header without definite actual geometry')
    for n in [14,16,17,19,21,22,28,30,31,33,35,36,40,44,45,47,49,50,52,54,55,59,61,62,64,73,75,76]:row(out,5,n,'candidate','Explicit assume/suppose/alternative arrangement and its local consequences, not adopted actual world at this occurrence',[])
    for n in [57,71,78]:row(out,5,n,'adopted','Current actual LEFT/RIGHT answer selection/JSON/that cross-reference, even when earlier candidate discussion leads to commitment',f('Ivy','Dot')+f('Hal','Jay'))
    row(out,5,66,'adopted','Explicit final Let us go with Ivy/Hal/Dot/Jay actually selected world',pairs('x',current))
    row(out,5,68,'adopted','Actual current Ivy-left-Dot conclusion',f('Ivy','Dot'));row(out,5,69,'adopted','Actual current Jay-right-Hal conclusion',f('Hal','Jay'))
    return review(out,jid,'All75 safe segments/public H/currentQ/K3 directly read. Historical actual Hal/Dot/Jay/Ivy chosen order must lose unknown Ivy comparisons; known pure Hal/Dot and Dot/Jay LEFT preserved, including Same result which only confirms known historical labels. Numerous explicit assumption/alternative branches stay candidates with original conditional context. Current actual selected Ivy/Hal/Dot/Jay and Ivy-left-Dot label unknown; remove full order/joint LEFT-RIGHT array, preserve actual Jay-right-Hal fact as transitively known. No current/future final response/reference/raw consulted.')


def nan2():
    jid='nanbeige33__1d_n4_en_free_shared_objects__random_01__turn2';out=parent_annotations(jid,7)
    for n in [0,4,10,12,17]:row(out,7,n,'generic','Task/query identity or bare consistency check header')
    row(out,7,2,'adopted','Actual recalled full final Ivy/Hal/Jay/Dot order',pairs('x',C))
    for n,aa,bb in [(5,'Jay','Dot'),(6,'Dot','Hal'),(7,'Ivy','Hal'),(8,'Ivy','Jay'),(13,'Ivy','Dot'),(18,'Hal','Jay')]:row(out,7,n,'adopted','Actual numeric endpoint ordinal ranks, requiring all full subject comparisons',r(aa,C)+r(bb,C))
    for n,aa,bb in [(14,'Ivy','Dot'),(15,'Ivy','Dot'),(19,'Hal','Jay'),(20,'Hal','Jay')]:row(out,7,n,'adopted','Pure current conclusion or bare LEFT resolved via current query',f(aa,bb))
    row(out,7,22,'adopted','Both current answers LEFT/LEFT resolved via query order',f('Ivy','Dot')+f('Hal','Jay'))
    return review(out,jid,'All106 safe segments/public H/currentQ/K5 read. Exact89-segment parent/public prefix identity verified to directly read batch044 first case before reusing explicit original decisions; enlarged K reevaluated for all old worlds. Ivy first and Dot last complete ranks known; Hal/Jay relative order unknown. Thus t7_l13 numeric Ivy/Dot endpoints and pure Ivy-left-Dot kept, current Hal/Jay absolute ranks and pure LEFT plus joint answer removed. Old actual worlds containing contrary Ivy positions remain removed; explicitly hypothetical alternatives unchanged. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [nan1,nemo,nan2]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
