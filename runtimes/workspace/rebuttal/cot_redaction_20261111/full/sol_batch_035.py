"""Three original audit failures: direct full safe-input reads, hand-written semantic coverage."""
from sol_review import pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_027 import literal


def rank(name,x,y=None,axes='xy'):
    return subject_rank('x',name,x) if y is None else sum((subject_rank(a,name,x if a=='x' else y) for a in axes),[])


def plane4():
    jid='qwen3.8-27b__2d_n4_en_free_shared_objects__random_02__turn2';out={}
    x=['Hal','Dot','Jay','Ivy'];y=['Dot','Ivy','Hal','Jay'];oldy=['Jay','Ivy','Dot','Hal']
    for n in [1,2,3,4,5,7,12,18,23,29,47,51,54,56]:row(out,1,n,'generic','Task constraint, rejected-trial cue, bare verification/adoption heading or acknowledgment planning; no concrete selected relation')
    for n in [9,13]:row(out,1,n,'candidate','First trial explicitly rejected at line18 for reverse axes, never accepted as this joint arrangement',pairs('x',x))
    for n in [10,14]:row(out,1,n,'candidate','First rejected y trial, distinct from subsequently accepted/revised orders',pairs('y',['Ivy','Jay','Dot','Hal']))
    for n in [15,16]:row(out,1,n,'candidate','Comparison of both axes of explicitly rejected initial trial',pairs('x',x)+pairs('y',['Ivy','Jay','Dot','Hal']))
    for n in [20,24,35,49]:row(out,1,n,'adopted','Accepted and actually used complete selected x-order',pairs('x',x))
    for n in [21,25]:row(out,1,n,'adopted','Second y trial explicitly accepted by Good before coordinate revision; preserve its adopted status despite later change',pairs('y',oldy))
    for n in [26,27]:row(out,1,n,'adopted','Both accepted second-trial axis orders; reversal is a comparison of the chosen x-order',pairs('x',x)+pairs('y',oldy))
    for n,name in zip(range(30,34),x):row(out,1,n,'adopted','Selected actual coordinate table expanded to both subject ranks',rank(name,x,y))
    for n in [36,38,45,48,50]:row(out,1,n,'adopted','Actual corrected full y-order, including corrective prose line38',pairs('y',y))
    for n,name in zip(range(40,44),y):row(out,1,n,'adopted','Explicit y-coordinate rank',rank(name,x,y,'y'))
    row(out,1,52,'adopted','Actual x/y order comparison and reverse of selected x',pairs('x',x)+pairs('y',y))
    for ti in [3,5,7]:
        for n in [1,8,16] if ti==3 else [1,8,14]:row(out,ti,n,'generic','Bare recall or query identity')
        if ti==3:row(out,ti,10,'generic','Bare query identity')
        for n,name in zip(range(3,7),x):row(out,ti,n,'adopted','Recalled selected absolute coordinates',rank(name,x,y))
        qs=[('Hal','Ivy','NW'),('Dot','Ivy','SW')] if ti==3 else ([('Ivy','Jay','SE'),('Dot','Hal','SE')] if ti==5 else [('Jay','Hal','NE'),('Jay','Dot','NE')])
        bases=[11,17] if ti==3 else [9,15]
        for (a,b,label),base in zip(qs,bases):
            for n,name in [(base,a),(base+1,b)]:row(out,ti,n,'adopted','Actual numerical endpoint coordinate',rank(name,x,y))
            row(out,ti,base+2,'adopted','Actual endpoint numeric ranks and concrete direction claim',rank(a,x,y)+rank(b,x,y)+literal(a,b,label))
            row(out,ti,base+3,'adopted','Pure asserted concrete direction resolved through immediately preceding query',literal(a,b,label))
    return review(out,jid,'All88 segments and complete safe public history/Q/K9 directly read. Initial reverse-axis joint trial explicitly rejected and retained as candidate; second joint trial explicitly accepted before contradictory numeric-coordinate correction, so both accepted y versions remain adopted. Final x Hal/Dot/Jay/Ivy and y Dot/Ivy/Hal/Jay. Numeric coordinate/rank records expand against complete linked subject ranks, not only queried pair. Ivy full coordinates and Dot/Ivy y ranks are K-known; full chosen orders and Hal/Jay positions are not. Historical pure NW/SW/SE conclusions retained; current Jay/Hal and Jay/Dot labels removed when any axis unknown. No current/future final response or reference/raw consulted.')


def line8():
    jid='qwen3.8-27b__1d_n8_en_free_shared_objects__random_02__turn2';out={};order=['Mae','Rex','Dot','Kim','Hal','Ray','Ivy','Jay']
    for n in [1,2,3,4,5,6,8,11,13]:row(out,1,n,'generic','Task restriction/forbidden alphabetical examples or generic acknowledgment plan; line11 states only validity, not the concrete chosen order')
    row(out,1,9,'adopted','Actually chosen full permutation',pairs('x',order))
    lists={3:[('Jay','Ivy'),('Jay','Dot'),('Jay','Rex'),('Jay','Kim'),('Rex','Hal'),('Kim','Mae'),('Rex','Dot')],5:[('Dot','Kim'),('Kim','Ray'),('Mae','Ray'),('Hal','Dot'),('Mae','Hal'),('Ivy','Dot'),('Ivy','Rex')],7:[('Ray','Dot'),('Mae','Dot'),('Hal','Ray'),('Ivy','Ray'),('Kim','Hal'),('Mae','Jay'),('Ivy','Mae')]}
    for ti,qs in lists.items():
        row(out,ti,1,'adopted','Explicit recalled full chosen order',pairs('x',order))
        for n in [3,13]:row(out,ti,n,'generic','Bare positions/query heading without concrete chosen position')
        for n,name in zip(range(4,12),order):row(out,ti,n,'adopted','Explicit actual ordinal position against all objects',subject_rank('x',name,order))
        for n,(a,b) in zip(range(15,22),qs):row(out,ti,n,'adopted','Same-line absolute endpoint ranks plus direction; whole line removed if any rank comparison unknown',subject_rank('x',a,order)+subject_rank('x',b,order))
    return review(out,jid,'All64 segments, both historical public answer batches/currentQ/K18 read. One actually selected Mae/Rex/Dot/Kim/Hal/Ray/Ivy/Jay order, no rejected candidates. Every numerical query justification includes absolute positions tied to the full selected table; none of the eight full subject ranks is completely K-known, including Rex versus Mae and Dot versus Mae. Thus delete these mixed rank/answer lines even for known pairs, preserving only generic task/forbidden examples and empty headings. No current/future final response/reference/raw consulted.')


def plane8():
    jid='qwen3.8-27b__2d_n8_en_free_shared_objects__random_00__turn1';out={};x=['Jay','Rex','Dot','Mae','Hal','Ivy','Kim','Ray'];y=['Mae','Jay','Rex','Hal','Dot','Kim','Ivy','Ray']
    for n in [1,3,5,7,8,9,10,12,14,18,19,20,23,24,27,28,30,33,34,36,41,51]:row(out,1,n,'generic','Task restriction, alphabetical forbidden examples, bare planning/verification/adoption heading; no chosen concrete position')
    for n in [15,22,31,38]:row(out,1,n,'adopted','Selected full actual x-order including numerical rank table',pairs('x',x))
    for n in [16,26,32,39]:row(out,1,n,'adopted','Selected full actual y-order including numerical rank table',pairs('y',y))
    for n,name in zip(range(42,50),x):row(out,1,n,'adopted','Actual selected coordinate pair',rank(name,x,y))
    qss={3:[('Ivy','Dot','NE'),('Dot','Jay','NE'),('Jay','Rex','SW'),('Dot','Ray','SW'),('Jay','Ray','SW'),('Rex','Kim','SW'),('Ray','Hal','NE')],5:[('Rex','Mae','NW'),('Hal','Kim','SW'),('Ivy','Kim','NW'),('Jay','Kim','SW'),('Rex','Ivy','SW'),('Rex','Dot','SW'),('Mae','Dot','SE')]}
    for ti,qs in qss.items():
        row(out,ti,1,'generic','Bare recall header')
        for n,name in zip(range(3,11),x):row(out,ti,n,'adopted','Actual recalled subject coordinates',rank(name,x,y))
        if ti==3:
            for n in [12,13,14,15,16]:row(out,ti,n,'generic','Anonymous conditional direction definitions; no unconditional concrete relationship')
        for i,(a,b,label) in enumerate(qs):
            base=(18 if ti==3 else 12)+4*i
            row(out,ti,base,'generic','Bare concrete query identity with no answer')
            row(out,ti,base+1,'adopted','Actual complete numeric endpoint coordinate pair',rank(a,x,y)+rank(b,x,y))
            row(out,ti,base+2,'adopted','Numeric coordinate inequalities linked to chosen ranks, plus literal direction claim',rank(a,x,y)+rank(b,x,y)+literal(a,b,label))
    return review(out,jid,'All103 segments and complete safe public H/currentQ/K18 directly read. One selected x Jay/Rex/Dot/Mae/Hal/Ivy/Kim/Ray and y Mae/Jay/Rex/Hal/Dot/Kim/Ivy/Ray; no alternatives. Every coordinate and numeric inequality encodes linked selected ranks, with at least one comparison outside K. All such full-rank mixed lines removed, including historical known pair direction with extra rank information. True anonymous A/B conditional direction definitions and bare query headers preserved. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [plane4,line8,plane8]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
