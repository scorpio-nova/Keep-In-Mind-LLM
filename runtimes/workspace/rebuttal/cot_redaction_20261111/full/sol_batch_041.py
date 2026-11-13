"""Three full direct Nemotron reads, including full-known closure and no adopted current answers."""
import json
from sol_review import HERE,ROOT,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_027 import literal
from sol_batch_018 import parent_annotations


def plane4():
    jid='nemotron-nano-9b__2d_n4_en_free_shared_objects__random_02__turn2';out=parent_annotations(jid,7);x=['Dot','Ivy','Jay','Hal'];y=['Hal','Ivy','Dot','Jay']
    for n in [0,2,15]:row(out,7,n,'generic','Task/query identity or bare recalled coordinate/JSON header')
    for n,name in zip(range(4,8),['Dot','Hal','Ivy','Jay']):row(out,7,n,'adopted','Actual recalled numeric subject coordinate expanded into both complete ranks',r(name,x,y))
    for n,a,b,label in [(9,'Jay','Hal','NW'),(11,'Jay','Dot','NE')]:row(out,7,n,'adopted','Actual numeric endpoints plus current literal direction',r(a,x,y)+r(b,x,y)+literal(a,b,label))
    row(out,7,13,'adopted','Joint numerical endpoint confirmation',r('Jay',x,y)+r('Hal',x,y)+r('Dot',x,y))
    row(out,7,17,'adopted','Joint current literal CoT JSON array',literal('Jay','Hal','NW')+literal('Jay','Dot','NE'))
    return review(out,jid,'All56 safe segments/public H/currentQ/K10 directly read. Full45-segment parent/public prefix byte-identical verified to fully read/rendered batch039 source, then all old decisions re-evaluated against larger closure. Ivy full coordinate is now known and retained; Dot y-rank relative Jay and Hal x-rank relative Jay unknown, so every mixed record involving those endpoint ranks deleted whole. Historical pure SE/NW and SW/NW labels now all known. Current Jay/Hal NW and Jay/Dot NE not fully known; joint array deleted. Preserve explicitly unchosen alternatives. No current/future final response/reference/raw consulted.')


def line8():
    jid='nemotron-nano-9b__1d_n8_en_free_shared_objects__random_04__turn3';out={};order=['Hal','Dot','Rex','Jay','Kim','Ivy','Mae','Ray']
    for n in [0,2,4]:row(out,1,n,'generic','Task restriction/forbidden alpha examples and acknowledgment planning only')
    for n in [0,2,6,17,33]:row(out,3,n,'generic','Task discussion, bare position/query header or output/consistency verification without a specific extra relationship')
    row(out,3,4,'adopted','Full actually used chosen arrangement, even though introduced as an example',pairs('x',order))
    for n,name in zip(range(8,16),order):row(out,3,n,'adopted','Actual full selected ordinal rank, all seven subject comparisons now public',r(name,order))
    qss={3:[('Mae','Ivy'),('Hal','Rex'),('Dot','Kim'),('Rex','Kim'),('Hal','Dot'),('Jay','Hal'),('Ivy','Jay')],5:[('Mae','Hal'),('Ivy','Rex'),('Mae','Ray'),('Jay','Rex'),('Rex','Ray'),('Jay','Kim'),('Dot','Rex')],7:[('Mae','Kim'),('Kim','Ivy'),('Jay','Ray'),('Rex','Mae'),('Kim','Ray'),('Jay','Dot'),('Ivy','Hal')],9:[('Hal','Ray'),('Jay','Mae'),('Dot','Ray'),('Ivy','Ray'),('Dot','Ivy'),('Hal','Kim'),('Dot','Mae')]}
    for n,(a,b) in zip(range(19,33,2),qss[3]):row(out,3,n,'adopted','Actual numeric endpoint ordinals and queried relation',r(a,order)+r(b,order))
    for ti in [5,7,9]:
        for n in [0,4,15,31]:row(out,ti,n,'generic','Task/recall/query/format validation only, no extra concrete relation')
        row(out,ti,2,'adopted','Actually used full order, not a mere candidate despite maybe wording',pairs('x',order))
        for n,name in zip(range(6,14),order):row(out,ti,n,'adopted','Actual ordinal chosen subject rank',r(name,order))
        for n,(a,b) in zip(range(17,31,2),qss[ti]):row(out,ti,n,'adopted','Actual numeric endpoint ordinals plus query conclusion',r(a,order)+r(b,order))
    return review(out,jid,'All84 safe segments/public H/currentQ/K28 directly read. Public history closure contains every pair of actual Hal/Dot/Rex/Jay/Kim/Ivy/Mae/Ray order. All chosen full permutations, numerical subject ranks and endpoint comparisons are therefore K-entailable. Preserve every original line, including current query justifications, because zero unknown adopted facts remain. No free rewriting or imposed deletions merely because original MiMo status audit_failed; original failure remains separately unchanged. Same-assistant self-review, not independent audit. No current/future final response/reference/raw consulted.')


def plane8():
    jid='nemotron-nano-9b__2d_n8_en_free_shared_objects__random_02__turn0';out={};x=['Jay','Dot','Hal','Ivy','Kim','Mae','Ray','Rex'];y=['Dot','Jay','Hal','Ivy','Kim','Mae','Rex','Ray']
    for n in [0,2,4,8,10,12,14,20,28]:row(out,1,n,'generic','Task/forbidden alphabetic/anonymous permutation constraints or bare adoption/acknowledgment planning, no specific chosen relationship')
    row(out,1,6,'candidate','Tentative partial Jay/Dot/Hal example before resolving chosen world',pairs('x',['Jay','Dot','Hal']))
    row(out,1,16,'candidate','Explicit rejected first joint proposal, including mistaken alphabetical claim, not actual chosen world',pairs('x',['Rex','Mae','Kim','Jay','Ivy','Hal','Dot','Ray'])+pairs('y',['Dot','Hal','Jay','Kim','Ivy','Mae','Ray','Rex']))
    row(out,1,18,'candidate','Alternative early y proposal not used or adopted',pairs('y',['Jay','Rex','Mae','Kim','Dot','Hal','Ivy','Ray']))
    row(out,1,22,'candidate','Explicit rejected second joint proposal; actual final x is later reused but this branch still rejected',pairs('x',x)+pairs('y',['Rex','Ray','Mae','Kim','Jay','Ivy','Hal','Dot']))
    for n in [24,26]:row(out,1,n,'adopted','Joint x/y choice accepted at line28; full actual orders and reverse-x comparison',pairs('x',x)+pairs('y',y))
    for n in [0,2,4,8,10,12,14,16,18,20,22,24,26,28,32,36]:row(out,3,n,'generic','Task uncertainty/bare query/format/answer-planning prose without specific unconditional adopted geometry')
    row(out,3,6,'candidate','Explicit if Hal/Rex scenarios; no actual direction selected',[])
    row(out,3,30,'candidate','Explicit if Rex NE Hal example; never actually adopted as a premise',literal('Rex','Hal','NE'))
    row(out,3,34,'candidate','Explicit if Rex NE Hal/Ivy SW Mae map example, no subsequent actual selection',literal('Rex','Hal','NE')+literal('Ivy','Mae','SW'))
    return review(out,jid,'All34 safe CoT segments/public init/query/K0 directly read. Initial joint Jay/Dot/Hal/Ivy/Kim/Mae/Ray/Rex x and Dot/Jay/Hal/Ivy/Kim/Mae/Rex/Ray y explicitly accepted after validity check, so remove selected lines24/26. Prior rejected/unused alternatives stay candidates. Current CoT only expresses uncertainty and conditional examples; there is no definite selected current direction or answer list in this safe input, so preserve that discussion rather than inventing actual relations from unseen final output. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [plane4,line8,plane8]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
