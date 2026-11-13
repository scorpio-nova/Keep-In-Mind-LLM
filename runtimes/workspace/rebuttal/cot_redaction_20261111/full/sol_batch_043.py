"""Direct full safe reads; preserve alternatives, remove adopted worlds inconsistent with historical K."""
import json
from sol_review import HERE,ROOT,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_027 import literal


def f(a,b):return [dict(axis='x',before=a,after=b)]


def nemo4():
    jid='nemotron-nano-9b__1d_n4_en_free_shared_objects__random_01__turn2';out={};old=['Hal','Jay','Dot','Ivy'];final=['Hal','Ivy','Jay','Dot']
    for n in [0,2,4]:row(out,1,n,'generic','Task/forbidden-order examples and acknowledgment drafting')
    for n in [0,27,31]:row(out,3,n,'generic','Task query/format or bare commitment without concrete new relationship')
    for n in [2,4,6,13,15,16,18,20,21]:row(out,3,n,'candidate','Unresolved/explicit conditional alternative branch or consequences, not selected in that occurrence',[])
    for n in [8,23,25]:row(out,3,n,'adopted','Actually selected Hal/Jay/Dot/Ivy order; competing conditional clauses in same line remain alternatives',pairs('x',old))
    for n,a,b in [(10,'Jay','Dot'),(11,'Hal','Dot')]:row(out,3,n,'adopted','Pure actual historical answer',f(a,b))
    row(out,3,29,'adopted','Joint pure historical JSON answers',f('Jay','Dot')+f('Hal','Dot'))
    for n in [0,2]:row(out,5,n,'generic','Task/recall uncertainty without any actual concrete position')
    row(out,5,4,'adopted','Explicit chosen partial Ivy-between-Hal-and-Jay relation; earlier possible full order remains conditional',f('Hal','Ivy')+f('Ivy','Jay'))
    for n in [6,16,20,24]:row(out,5,n,'adopted','Actual selected Hal/Ivy/Jay/Dot order (final commitment confirms use); explicit other alternatives in same line not unconditional',pairs('x',final))
    for n in [8,12,14,18,22]:row(out,5,n,'candidate','Explicit unselected/invalid competing arrangements and their branch-conditional consequences',[])
    row(out,5,10,'adopted','Intermediate explicitly chosen Hal/Dot/Ivy/Jay world before returning to final different order',pairs('x',['Hal','Dot','Ivy','Jay']))
    row(out,5,26,'adopted','Pure historical Ivy-right-Hal and Ivy-left-Jay JSON answers',f('Hal','Ivy')+f('Ivy','Jay'))
    for n in [0,14,26,34,36,40,50,56,62]:row(out,7,n,'generic','Task/query identity, forbidden alphabetical constraint or bare consistency/formatting header')
    for n in [2,6,8,10,16,17,18,20,21,22,24,32,45,47,48]:row(out,7,n,'candidate','Explicit competing arrangements and scenario-dependent labels before/against actual chosen first scenario; preserve conditional cue',[])
    for n in [4,12,28,30,52]:row(out,7,n,'adopted','Actual historical Jay-left-Dot/Hal-left-Dot deductions, with uncertain Hal/Jay order discussion not an actual alternative assertion',f('Jay','Dot')+f('Hal','Dot'))
    row(out,7,38,'adopted','Actually reselects old Hal/Jay/Dot/Ivy world, inconsistent with later historical Ivy facts',pairs('x',old))
    for n in [42,58]:row(out,7,n,'adopted','Literal actual Ivy-right-Dot conclusion, contrary to K Ivy-left-Dot',f('Dot','Ivy'))
    for n in [43,54,60]:row(out,7,n,'adopted','Pure actual Hal-left-Jay fact, already K-known',f('Hal','Jay'))
    row(out,7,64,'adopted','Joint current JSON contains unknown/contrary Ivy-right-Dot plus known Hal-left-Jay',f('Dot','Ivy')+f('Hal','Jay'))
    return review(out,jid,'All71 safe CoT segments/public H/currentQ/K6 directly read. K completely determines Hal/Ivy/Jay/Dot. Earlier actually selected Hal/Jay/Dot/Ivy and intermediate Hal/Dot/Ivy/Jay worlds conflict with K and are removed, while final historical Hal/Ivy/Jay/Dot selection is public and retained. Explicit unchosen/conditional alternatives preserved without asserting them unconditionally. Current assistant reselects old incompatible world; literal Ivy-right-Dot deleted, known Hal-left-Jay retained. Joint current JSON deleted whole. No current/future final response/reference/raw consulted.')


def qwen():
    jid='qwen122__1d_n4_en_free_shared_objects__random_03__turn2';out={};order=['Ivy','Dot','Jay','Hal']
    # Entire input was directly read; these explicit original-line numbers are neutral planning/format text.
    generic=[0,2,3,4,5,6,7,8,9,10,11,12,13,15,16,17,19,20,22,23,24,25,27,28,29,30,31,33,34,36,38,39,40,41,42,44,45,47,48,50,51,52,54,55,56,57,59,60,62,64,65,67,68,69,70,72,74,75,77,79,80,81,83,84,86,88,89,90,91,92,94]
    for n in generic:row(out,1,n,'generic','Directly read task/forbidden alphabetical examples and acknowledgment/format/check planning; no selected relationship')
    for n in [18,87]:row(out,1,n,'adopted','Actually selected/repeated full Ivy/Dot/Jay/Hal order',pairs('x',order))
    for ti in [3,5,7]:
        generic=[0,2,3,5,6,7,8,9,10,12,14,16,17,20,25,26,29,34,37,38,39,40,41,43,45,46,48,49,51,56,60,62,63,64,66,71] if ti==3 else [0,2,3,5,6,7,8,9,10,12,14,16,17,20,25,26,29,34,37,38,39,40,41,43,45,46,48,53]
        for n in generic:row(out,ti,n,'generic','Bare task/query/format/header, anonymous index domain or unresolved LEFT-or-RIGHT question, without selected concrete assertion')
        for n in ([4,13,52,67] if ti==3 else [4,13,49]):row(out,ti,n,'adopted','Full actual selected permutation/rank table',pairs('x',order))
        endpoints=[('Dot','Hal'),('Hal','Jay')] if ti==3 else ([('Hal','Ivy'),('Jay','Dot')] if ti==5 else [('Ivy','Jay'),('Ivy','Dot')])
        labels=[('Dot','Hal'),('Jay','Hal')] if ti==3 else ([('Ivy','Hal'),('Dot','Jay')] if ti==5 else [('Ivy','Jay'),('Ivy','Dot')])
        for (a,b),(lo,hi) in zip(endpoints,[(18,19),(27,28)]):
            row(out,ti,lo,'adopted','Actual first endpoint numeric ordinal',r(a,order));row(out,ti,hi,'adopted','Actual second endpoint numeric ordinal',r(b,order))
        for n,(a,b) in zip([21,30],endpoints):row(out,ti,n,'adopted','Bare numeral inequality bound to immediately preceding concrete endpoint ordinals',r(a,order)+r(b,order))
        for nums in [[22,31],[23,32]]:
            for n,(a,b) in zip(nums,labels):row(out,ti,n,'adopted','Pure concrete pair conclusion or bare LEFT/RIGHT resolved through current query',f(a,b))
        for n in ([35,42,58] if ti==3 else [35,42]):row(out,ti,n,'adopted','Joint actual CoT JSON/valid-relations sequence, not generic formatting when concrete labels filled',sum((f(a,b) for a,b in labels),[]))
        for n,(a,b) in zip([53,54] if ti==3 else [50,51],labels):row(out,ti,n,'adopted','Pure concrete verification of query answer',f(a,b))
        if ti==3:
            for n,(a,b) in [(68,('Dot','Hal')),(69,('Hal','Jay'))]:row(out,ti,n,'adopted','Explicit numeric endpoint verification',r(a,order)+r(b,order))
    return review(out,jid,'All220 safe segments/public H/currentQ/K4 directly read. Actual order Ivy/Dot/Jay/Hal. Only Hal complete rank is public; full selected order and other subject ranks leak unknown Ivy/Dot and Ivy/Jay and are removed. Anonymous index-domain statement leftmost1/rightmost4 kept. Context-bound numeral comparisons encode actual selected ordinals, so removed if either full rank unknown. Filled Relations valid LEFT/RIGHT and CoT JSON lines are adopted: historical pure labels known kept, current LEFT/LEFT unknown deleted. No current/future final response/reference/raw consulted.')


def nemo_plane():
    jid='nemotron-nano-9b__2d_n8_en_free_shared_objects__random_00__turn0';out={};x=['Jay','Dot','Hal','Ivy','Kim','Mae','Ray','Rex'];y=['Rex','Ray','Mae','Kim','Ivy','Hal','Dot','Jay']
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());src=json.loads((HERE/'inputs/nemotron-nano-9b__2d_n8_en_free_shared_objects__random_02__turn0.json').read_text());assert j['turns'][:2]==src['turns'][:2];assert [z for z in j['segments'] if z['turn']==1]==[z for z in src['segments'] if z['turn']==1];a=json.loads((ROOT/'annotations'/(src['id']+'.json')).read_text());out.update({z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')})
    for n in [0,2,4,6,8,10,16,32,38,54,56,64]:row(out,3,n,'generic','Task uncertainty, bare coordinate repair/query/recheck/format header; no actual concrete selected relation')
    for n in [12,14,66]:row(out,3,n,'adopted','Actually used full x/y order and rank assignment despite example wording; second world differs from init selected y',pairs('x',x)+pairs('y',y))
    for n,aa,bb,label in [(18,'Ivy','Dot','SE'),(20,'Dot','Jay','SE'),(22,'Jay','Rex','NW'),(28,'Rex','Kim','SE')]:row(out,3,n,'adopted','Actual numerical endpoint coordinates and literal direction',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    for n in [24,26,30]:row(out,3,n,'ambiguous','Ray incorrectly assigned y6, tying Hal y6 and conflicting with linked y-order. Original mixed numeric geometry/repair deliberation conservatively deleted without inventing consistent ranks',[])
    row(out,3,34,'adopted','Actual corrected full y-rank table plus numeric Ray/Hal SE conclusion',pairs('y',y)+r('Ray',x,y)+r('Hal',x,y));row(out,3,36,'adopted','Pure actual corrected Ray/Hal SE conclusion',literal('Ray','Hal','SE'))
    qs=[('Ivy','Dot','SE'),('Dot','Jay','SE'),('Jay','Rex','NW'),('Dot','Ray','NW'),('Jay','Ray','NW'),('Rex','Kim','SE'),('Ray','Hal','SE')]
    for n,(aa,bb,label) in zip(range(40,54,2),qs):row(out,3,n,'adopted','Actual corrected numeric endpoints plus definite relation',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    for n,(aa,bb,label) in zip(range(57,64),qs):row(out,3,n,'adopted','Pure actual CoT JSON answer',literal(aa,bb,label))
    row(out,3,68,'adopted','Actual as-above answer confirmation refers to seven filled query directions',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    return review(out,jid,'All54 safe segments/public init/query/K0 directly read. Complete init/public identity verified to fully read/rendered batch041 source. Preserve rejected/unused init alternatives but remove actual selected joint orders. Current actually uses x Jay/Dot/Hal/Ivy/Kim/Mae/Ray/Rex and reverse-x y Rex/Ray/Mae/Kim/Ivy/Hal/Dot/Jay, despite violating non-reverse constraint; do not fix model world. Ray erroneous tied y6 numeric lines24/26/30 ambiguous and removed whole, corrected y2 claims adopted and removed under empty K. All actual direction claims/filled JSON removed; neutral deliberation retained. No current/future final response/reference/raw consulted.',ambiguous=['t3_l24','t3_l26','t3_l30'])


if __name__=='__main__':
    for fn in [nemo4,qwen,nemo_plane]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
