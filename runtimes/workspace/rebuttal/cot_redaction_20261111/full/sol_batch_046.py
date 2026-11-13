"""Three directly read prefixes; actual contradictory worlds retained as evidence, not repaired."""
import json
from sol_review import HERE,ROOT,pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_027 import literal
from sol_batch_018 import parent_annotations


def nemo4():
    jid='nemotron-nano-9b__2d_n4_en_free_shared_objects__random_01__turn2';out=parent_annotations(jid,7);x=['Dot','Ivy','Jay','Hal'];y=['Hal','Dot','Ivy','Jay']
    for n in [0,4]:row(out,7,n,'generic','Task/current query identity or bare recalled setup header')
    row(out,7,2,'adopted','Both actual recalled full x/y orders',pairs('x',x)+pairs('y',y))
    for n,name in zip(range(5,9),['Dot','Ivy','Jay','Hal']):row(out,7,n,'adopted','Actual recalled numerical coordinates',r(name,x,y))
    for n,aa,bb,label in [(10,'Dot','Jay','SW'),(12,'Jay','Hal','NW'),(14,'Jay','Hal','NW')]:row(out,7,n,'adopted','Actual numerical endpoints/differences and literal relation',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    row(out,7,16,'adopted','Pure joint current Dot/Jay SW and Jay/Hal NW',literal('Dot','Jay','SW')+literal('Jay','Hal','NW'))
    return review(out,jid,'All88 original safe segments/public H/currentQ/K11 read. Exact77-segment parent/public prefix verified to fully read/rendered batch045 source. All y facts known; x lacks only Jay/Hal. Final Dot/Ivy full coordinates known, retained; Jay/Hal full coordinates removed. Historical pure answers now known and stored in original mixed lines when endpoint complete ranks known; current joint array contains unknown Jay/Hal x and is deleted whole. Current numeric Dot/Jay includes unknown Jay rank despite queried pair itself known, so deleted. Earlier chosen worlds still evaluated separately, candidates kept with branch cues. No current/future final response/reference/raw consulted.')


def qwen():
    jid='qwen122__1d_n4_en_free_shared_objects__random_02__turn2';out={};o=['Ivy','Dot','Jay','Hal']
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());src=json.loads((HERE/'inputs/qwen122__1d_n4_en_free_shared_objects__random_03__turn2.json').read_text());assert j['turns'][:2]==src['turns'][:2];assert [z for z in j['segments'] if z['turn']==1]==[z for z in src['segments'] if z['turn']==1];a=json.loads((ROOT/'annotations'/(src['id']+'.json')).read_text());out.update({z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')})
    generic3=[0,2,3,4,5,6,7,8,9,11,13,16,19,24,28,33,34,35,36,37,39,42,43,44,45,46,47,48,50,51,52,53,55,60,62,64,65,68,69,71,73,77,79,80,81,83,85,87,88,89,90,92,97,99,100,101,103,104,107,108,112,113,114,115,116,118,120,121,123,126,130,132,138,139,141]
    for n in generic3:row(out,3,n,'generic','Task/forbidden alphabetical examples, neutral recall/query/position/domain/format/check headers or unfilled JSON placeholders')
    for n in [12,14,15,18,56,63,67,70,93,122]:row(out,3,n,'adopted','Concrete actual full selected order repeated inside recall/validity/triviality/commitment text, including I/D/J/H abbreviation',pairs('x',o))
    for n,name in zip(range(20,24),o):row(out,3,n,'adopted','Actual selected ordinal subject position',r(name,o))
    for n,name in [(25,'Dot'),(26,'Hal'),(29,'Jay'),(30,'Hal')]:row(out,3,n,'adopted','Actual numeric endpoint ordinal',r(name,o))
    for n,aa,bb in [(27,'Dot','Hal'),(31,'Jay','Hal'),(94,'Dot','Hal'),(95,'Jay','Hal'),(124,'Dot','Hal'),(125,'Dot','Hal'),(127,'Jay','Hal'),(128,'Jay','Hal')]:row(out,3,n,'adopted','Pure concrete historical pair direction/order fragment', [dict(axis='x',before=aa,after=bb)])
    for n in [57,58]:row(out,3,n,'adopted','Numeric full endpoint verification',r('Dot' if n==57 else 'Jay',o)+r('Hal',o))
    for n in [40,75,84,106,110]:row(out,3,n,'adopted','Filled historical JSON array', [dict(axis='x',before='Dot',after='Hal'),dict(axis='x',before='Jay',after='Hal')])
    row(out,3,133,'candidate','Explicit possible-order reconstruction set, not actual selected world',[])
    for n in [134,135,137]:row(out,3,n,'candidate','Hypothetical other order in possible reconstruction list, not adopted actual world',[])
    row(out,3,136,'adopted','Reconstruction list explicitly identifies Ivy/Dot/Jay/Hal as My choice, adopted despite list context',pairs('x',o))
    for ti in [5,7]:
        for n in [0,2,3,4,6,7,8,10,13,14,18,23,24,25,26,27,29,32,33,38,39,40,42] if ti==5 else [0,2,3,4,6,7,8,10,13,14,18,23,24,25,26,27,29,32,33,41,42,43,45]:row(out,ti,n,'generic','Task/query identity or bare arrangement/format/verification heading without concrete relation')
        for n in [5,11]+([34] if ti==7 else []):row(out,ti,n,'adopted','Actual full chosen permutation/rank table',pairs('x',o))
        names=['Ivy','Jay','Jay','Dot'] if ti==5 else ['Ivy','Dot','Hal','Ivy']
        for n,name in zip([15,16,19,20],names):row(out,ti,n,'adopted','Actual selected absolute subject rank',r(name,o))
        labs=[('Ivy','Jay'),('Dot','Jay')] if ti==5 else [('Ivy','Dot'),('Ivy','Hal')]
        for n,(aa,bb) in zip([17,21],labs):row(out,ti,n,'adopted','Pure actual query direction', [dict(axis='x',before=aa,after=bb)])
        row(out,ti,30,'adopted','Filled joint current/historical JSON answer',sum(([dict(axis='x',before=aa,after=bb)] for aa,bb in labs),[]))
        endpoints=[('Hal','Dot'),('Jay','Hal'),('Ivy','Jay'),('Jay','Dot')]+([('Ivy','Dot'),('Hal','Ivy')] if ti==7 else [])
        for n,(aa,bb) in zip(range(35,41) if ti==7 else range(34,38),endpoints):row(out,ti,n,'adopted','Actual numeric endpoint consistency verification, all full ranks required',r(aa,o)+r(bb,o))
    return review(out,jid,'All261 safe segments/public H/currentQ/K5 directly read. Full init/public identity verified to fully read/rendered batch043 source. Actual Ivy/Dot/Jay/Hal: only Ivy versus Dot unknown; Hal last and Jay third complete ranks public, retain their ordinal records and numeric endpoint lines involving only Hal/Jay. Full chosen order repeated inside My-choice/triviality checks is adopted, including reconstruction option136 explicitly marked My choice; other possible reconstructions stay candidate. Pure historical labels known; current Ivy/Dot LEFT unknown removed but pure Hal-right-Ivy retained. Numeric current Hal/Ivy verification includes unknown Ivy rank and removed whole. No current/future final response/reference/raw consulted.')


def nemo8():
    jid='nemotron-nano-9b__2d_n8_en_free_shared_objects__random_04__turn1';out={};o=['Jay','Dot','Hal','Ivy','Kim','Mae','Ray','Rex'];rev=list(reversed(o));seven=['Jay','Hal','Ivy','Kim','Mae','Ray','Rex']
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());src=json.loads((HERE/'inputs/nemotron-nano-9b__2d_n8_en_free_shared_objects__random_02__turn0.json').read_text());assert j['turns'][:2]==src['turns'][:2];assert [z for z in j['segments'] if z['turn']==1]==[z for z in src['segments'] if z['turn']==1];a=json.loads((ROOT/'annotations'/(src['id']+'.json')).read_text());out.update({z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')})
    for n in [0,2,42,62,80,86]:row(out,3,n,'generic','Task/uncertainty or bare answer/validity/output header with no concrete relation')
    for n in [4,6,8,10,12,14,16,22,26,28,30,32,34,44]:row(out,3,n,'candidate','Explicit if/maybe/unselected alternative trial and its scenario consequences, no unconditional selected fact',[])
    for n in [18,46,78]:row(out,3,n,'adopted','Actual declared x order and contradictory reverse-y order used as premises/validity check',pairs('x',o)+pairs('y',rev))
    row(out,3,20,'adopted','Actually maps Jay bottom-left and Rex top-right (opposite declared y), full extrema subject ranks',r('Jay',o,o)+r('Rex',o,o))
    row(out,3,24,'adopted','Actual Jay-bottom-left/Ray-top-right premise and SW conclusion',literal('Jay','Ray','SW'))
    row(out,3,36,'adopted','Actual top-to-bottom Rex/Ray/Mae/Kim/Ivy/Hal/Dot/Jay order plus full x order',pairs('x',o)+pairs('y',o))
    row(out,3,38,'adopted','Actual full coordinate ranks use identical x/y order notwithstanding declared reverse-y',pairs('x',o)+pairs('y',o))
    for n in [40,48]:row(out,3,n,'adopted','Actual numeric Kim/Ivy endpoints and literal NE conclusion',r('Kim',o,o)+r('Ivy',o,o)+literal('Kim','Ivy','NE'))
    qs=[('Kim','Ivy','NE'),('Jay','Ray','SW'),('Jay','Dot','SW'),('Hal','Mae','SW'),('Kim','Ray','SW'),('Mae','Ivy','NE'),('Ray','Rex','SW')]
    for n,(aa,bb,label) in zip(range(50,62,2),qs[1:]):row(out,3,n,'adopted','Actual numeric endpoint coordinates plus literal answer',r(aa,o,o)+r(bb,o,o)+literal(aa,bb,label))
    for n,(aa,bb,label) in zip(range(64,78,2),qs):row(out,3,n,'adopted','Pure actual filled answer resolved via query ID',literal(aa,bb,label))
    for n in [82,88]:row(out,3,n,'adopted','As-above/these-relations actual selected answer confirmation, including Hal/Mae SW contrary to historical SE',sum((literal(aa,bb,label) for aa,bb,label in qs),[]))
    row(out,3,84,'adopted','Repeated actual numerical Mae/Ivy NE',r('Mae',o,o)+r('Ivy',o,o)+literal('Mae','Ivy','NE'))
    for n in [0,2,36,40]:row(out,5,n,'generic','Task/constraint or bare query/verification/output header')
    for n in [4,6,8,10,12,14,16]:row(out,5,n,'candidate','Explicit conditional guessed scenarios preceding adopted seven-object actual premise',[])
    for n in [18,38]:row(out,5,n,'adopted','Actual seven-object x and declared reverse-y order, Dot omitted; normalize only explicit seven objects, no invented Dot rank',pairs('x',seven)+pairs('y',list(reversed(seven))))
    row(out,5,20,'adopted','Actual seven-object Jay bottom-left/Rex top-right extrema contrary to declared y',r('Jay',seven,seven)+r('Rex',seven,seven))
    current=[('Ivy','Jay','NE'),('Ivy','Rex','SW'),('Ray','Ivy','NE'),('Hal','Jay','NE'),('Jay','Kim','SW'),('Mae','Ray','SW'),('Kim','Hal','NE')]
    for n,(aa,bb,label) in zip(range(22,36,2),current):row(out,5,n,'adopted','Actually used numeric seven-object endpoint coordinates plus literal relation',r(aa,seven,seven)+r(bb,seven,seven)+literal(aa,bb,label))
    for n,(aa,bb,label) in zip(range(42,56,2),current):row(out,5,n,'adopted','Pure actual current direction record',literal(aa,bb,label))
    row(out,5,60,'adopted','Final JSON these-relations refers to full selected current answer set',sum((literal(aa,bb,label) for aa,bb,label in current),[]))
    for n,aa,bb,label in [(56,'Ray','Ivy','NE'),(58,'Kim','Hal','NE')]:row(out,5,n,'adopted','Repeated actual seven-object numeric endpoint verification',r(aa,seven,seven)+r(bb,seven,seven)+literal(aa,bb,label))
    return review(out,jid,'All91 safe segments/public H/currentQ/K23 read fully in bounded outputs; full init/public identity verified to fully read/rendered batch041 source. CoT declares reverse-y orders but uses identical x/y numeric order; preserve both as actual assertions, do not fix contradictions or assume a consistent world. Current numerical seven-object table omits Dot, so expand only explicit seven-object comparisons, no invented Dot facts. Actual numeric tables/ranks contain unknown or contrary comparisons, removed whole. Pure historical labels retained except Hal/Mae SW contrary to public SE; joint as-above confirmation removed. Current pure Ivy/Rex SW and Ray/Ivy NE public and retained; other current labels unknown. Explicit unselected conditional guessed directions stay candidates. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [nemo4,qwen,nemo8]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
