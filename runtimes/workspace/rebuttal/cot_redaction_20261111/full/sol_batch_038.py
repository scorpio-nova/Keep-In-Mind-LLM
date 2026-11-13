"""Full direct reads of Nemotron alternatives, Nan changed world, and Ouro near-complete closure."""
import json
from sol_review import HERE,ROOT,pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_027 import literal
from sol_batch_036 import r


def fact(a,b):return [dict(axis='x',before=a,after=b)]


def nemo():
    jid='nemotron-nano-9b__1d_n4_en_free_shared_objects__random_02__turn1';out={};order=['Hal','Dot','Jay','Ivy']
    for n in [0,2,4]:row(out,1,n,'generic','Task restrictions/forbidden alpha examples and acknowledgment drafting, no selected order')
    for n in [0,4]:row(out,3,n,'generic','Task consistency/choice planning without concrete selected relation')
    row(out,3,2,'candidate','Explicitly unresolved competing examples before actual selection',pairs('x',order)+pairs('x',['Dot','Jay','Hal','Ivy']))
    row(out,3,6,'candidate','Genuine conditional left/right alternatives for Hal/Dot, not an assertion',fact('Hal','Dot')+fact('Dot','Hal'))
    row(out,3,8,'adopted','Mixed line ends by selecting Hal/Dot/Jay/Ivy as actual premise; earlier possibilities are not added as actual facts',pairs('x',order))
    for n,a,b in [(10,'Hal','Dot'),(11,'Hal','Jay'),(19,'Hal','Dot'),(20,'Hal','Jay')]:row(out,3,n,'adopted','Actual pure selected historical answer',fact(a,b))
    row(out,3,13,'candidate','Explicit alternative Jay/Hal/Dot/Ivy, not adopted',pairs('x',['Jay','Hal','Dot','Ivy']))
    row(out,3,15,'candidate','Consequences inside explicit alternative branch, not unconditional actual claims',fact('Jay','Hal')+fact('Hal','Dot'))
    for n in [17,27]:row(out,3,n,'adopted','Explicit actually chosen full order mixed with historical conclusions',pairs('x',order))
    row(out,3,22,'candidate','Explicit competing Dot/Jay/Hal/Ivy branch, never chosen',pairs('x',['Dot','Jay','Hal','Ivy']))
    for n,a,b in [(24,'Dot','Hal'),(25,'Jay','Hal')]:row(out,3,n,'candidate','Consequences within immediately preceding explicit alternative',fact(a,b))
    row(out,5,0,'generic','Query/task/consistency planning only')
    for n in [2,4,8,24,26]:row(out,5,n,'adopted','Actually selected full order in recall or current-answer reasoning; candidate clauses are not treated as actual facts',pairs('x',order))
    row(out,5,6,'adopted','Actual same-order Dot-left-Jay claim, without numeric rank',fact('Dot','Jay'))
    for n in [10,32,34]:row(out,5,n,'adopted','Both actual current answers RIGHT/RIGHT, even though alternative possibilities are also discussed',fact('Jay','Ivy')+fact('Dot','Jay'))
    row(out,5,12,'candidate','Explicit other possible Dot/Jay/Hal/Ivy arrangement',pairs('x',['Dot','Jay','Hal','Ivy']))
    for n,a,b in [(14,'Jay','Ivy'),(16,'Dot','Jay')]:row(out,5,n,'candidate','Consequences within unselected alternative, keep conditional status',fact(a,b))
    row(out,5,18,'ambiguous','Same result may also confirm actual unknown answers via cross-line reference; conservatively delete whole mixed line',[])
    for n,a,b in [(20,'Jay','Ivy'),(22,'Jay','Dot')]:row(out,5,n,'candidate','Consequences within the explicit unselected Jay/Dot/Hal/Ivy branch',fact(a,b))
    for n,a,b in [(28,'Jay','Ivy'),(30,'Dot','Jay')]:row(out,5,n,'adopted','Actual confirmed current RIGHT answer',fact(a,b))
    return review(out,jid,'All37 safe segments/public H/currentQ/K2 read fully. Actual selected Hal/Dot/Jay/Ivy order separated from explicitly unresolved/alternative branches. Keep genuine conditional hypotheses even when their consequences contradict current K. Historical pure Hal-left-Dot and Hal-left-Jay retained; full actual order and actual current Jay/Ivy,Dot/Jay claims removed. Mixed alternative discussion with explicit actual first-choice/both-RIGHT adoption is not generic or candidate. Post-render v2: ambiguous Same result t5_l18 removed conservatively with v1 preserved. No current/future final response/reference/raw consulted.',ambiguous=['t5_l18'])


def nan():
    jid='nanbeige33__1d_n8_en_free_shared_objects__random_03__turn2';out={};old=['Hal','Dot','Jay','Ivy','Kim','Rex','Mae','Ray'];new=['Ivy','Dot','Rex','Jay','Hal','Kim','Mae','Ray']
    for n in [0,1,2,3,5,7,9,11,13,15,17]:row(out,1,n,'generic','Task and acknowledgment drafting only; no selected relation')
    for n in [0,2,4,6,8,10,12,16,18,36,56,65,67]:row(out,3,n,'generic','Task/instruction interpretation, forbidden examples, neutral verification/query or formatting')
    row(out,3,14,'adopted','First order actually used to produce a complete answer batch before deliberate revision',pairs('x',old))
    for n,a,b in [(20,'Hal','Ivy'),(22,'Jay','Rex'),(24,'Kim','Mae'),(26,'Dot','Ray'),(28,'Ivy','Jay'),(30,'Dot','Ivy'),(32,'Kim','Rex')]:row(out,3,n,'adopted','Literal actual pair conclusion for earlier used world; do not silently fix its inconsistency with that order',fact(a,b))
    for n in [34,54]:row(out,3,n,'adopted','Later explicitly selected/recalled full order, replacing actually used old world',pairs('x',new))
    historical=[('Ivy','Hal'),('Rex','Jay'),('Kim','Mae'),('Dot','Ray'),('Ivy','Jay'),('Ivy','Dot'),('Rex','Kim')]
    for n,(a,b) in zip(range(38,52,2),historical):row(out,3,n,'adopted','Actual symbolic pair conclusion for revised selected world',fact(a,b))
    row(out,3,52,'adopted','Concrete seven-label answer sequence resolved via query order',sum((fact(a,b) for a,b in historical),[]))
    endpoint=[('Ivy','Hal'),('Rex','Jay'),('Mae','Kim'),('Dot','Ray'),('Jay','Ivy'),('Dot','Ivy'),('Rex','Kim')]
    for n,(a,b) in zip(range(57,64),endpoint):row(out,3,n,'adopted','Numeric actual endpoint ordinals imply all linked subject ranks',r(a,new)+r(b,new))
    for n in [0,2]:row(out,5,n,'adopted','Complete actual selected order/position table',pairs('x',new))
    q5=[('Mae','Dot'),('Ivy','Ray'),('Ray','Kim'),('Ivy','Kim'),('Ray','Mae'),('Rex','Ivy'),('Hal','Ray')]
    for n,(a,b) in zip(range(4,18,2),q5):row(out,5,n,'adopted','Actual numeric endpoint ordinals mixed with historical pair answer',r(a,new)+r(b,new))
    for n in [18,27]:row(out,5,n,'generic','Neutral consistency header or output instruction')
    for n,a,b in [(19,'Ivy','Hal'),(20,'Rex','Jay')]:row(out,5,n,'adopted','Historical confirmation still includes absolute selected ordinals',r(a,new)+r(b,new))
    for n,(a,b) in zip(range(21,26),historical[2:]):row(out,5,n,'adopted','Pure historical pair confirmation',fact(a,b))
    row(out,7,0,'adopted','Complete selected numeric position table',pairs('x',new))
    q7=[('Kim','Dot'),('Ray','Rex'),('Hal','Kim'),('Jay','Ray'),('Ivy','Mae'),('Rex','Mae'),('Jay','Hal')]
    for n,(a,b) in zip(range(2,16,2),q7):row(out,7,n,'adopted','Current actual numeric endpoint positions and answer',r(a,new)+r(b,new))
    row(out,7,16,'generic','Bare consistency check heading')
    priorfacts=historical+[('Dot','Mae'),('Ivy','Ray'),('Kim','Ray'),('Ivy','Kim'),('Mae','Ray'),('Ivy','Rex'),('Hal','Ray')]
    for n,(a,b) in zip(range(17,31),priorfacts):row(out,7,n,'adopted','Pure historical pair confirmation',fact(a,b))
    currentfacts=[('Dot','Kim'),('Rex','Ray'),('Hal','Kim'),('Jay','Ray'),('Ivy','Mae'),('Rex','Mae'),('Jay','Hal')]
    for n,(a,b) in zip(range(31,38),currentfacts):row(out,7,n,'adopted','Pure current pair claim after numerical derivation',fact(a,b))
    row(out,7,39,'adopted','Full actual selected order repeated in confirmation',pairs('x',new));row(out,7,41,'generic','Output-format instruction only')
    return review(out,jid,'All99 safe segments/public H/currentQ/K17 read; initial oversized combined tool output had a truncated middle, so all99 segments were subsequently printed again in one complete bounded untruncated output before recording. First Hal/Dot/Jay/Ivy/Kim/Rex/Mae/Ray world actually used for answers, then deliberately revised to Ivy/Dot/Rex/Jay/Hal/Kim/Mae/Ray: both are adopted, not unselected alternatives. Literal inconsistent old pair claims normalized as written. Preserve known pure historical pairs and entailed current Rex/Ray,Ivy/Mae,Rex/Mae conclusions; delete unknown selected orders and numeric mixed endpoint ranks. No current/future final response/reference/raw consulted.')


def ouro():
    jid='ouro-2.6b-thinking__2d_n8_en_free_shared_objects__random_03__turn3';out={};x=['Dot','Hal','Jay','Kim','Mae','Ray','Rex','Ivy'];y=['Ivy','Mae','Dot','Jay','Hal','Kim','Ray','Rex'];alpha=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']
    source=json.loads((HERE/'inputs/ouro-2.6b-thinking__2d_n8_en_free_shared_objects__random_00__turn1.json').read_text());j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());assert j['turns'][:2]==source['turns'][:2];assert [s for s in j['segments'] if s['turn']==1]==[s for s in source['segments'] if s['turn']==1];a=json.loads((ROOT/'annotations'/(source['id']+'.json')).read_text());out.update({s['id']:{k:v for k,v in s.items() if k!='id'} for s in a['segments'] if s['id'].startswith('t1_')})
    qss={3:[('Ray','Dot','NE'),('Rex','Kim','NE'),('Jay','Ivy','NW'),('Dot','Hal','SW'),('Ray','Jay','NE'),('Kim','Dot','NE'),('Ray','Ivy','NW')],5:[('Hal','Mae','NW'),('Mae','Ray','SW'),('Mae','Dot','SE'),('Hal','Ray','SW'),('Hal','Jay','NW'),('Ray','Rex','SW'),('Mae','Ivy','NW')],7:[('Kim','Mae','NW'),('Hal','Rex','SW'),('Jay','Dot','NE'),('Jay','Kim','SW'),('Dot','Rex','SW'),('Ivy','Dot','SE'),('Kim','Ray','SW')],9:[('Ivy','Hal','SE'),('Rex','Ivy','NW'),('Jay','Mae','NW'),('Kim','Ivy','NW'),('Kim','Hal','NE'),('Rex','Jay','NE'),('Rex','Mae','NE')]}
    for ti,qs in qss.items():
        for n in ([1,3,13,29] if ti==5 else [1,12,28]):row(out,ti,n,'generic','Bare recall/coordinate/query/check header without concrete selected position')
        for n,name in zip(range(4,12) if ti==5 else range(3,11),alpha):row(out,ti,n,'adopted','Actual recalled coordinate pair expanded to both complete subject ranks',r(name,x,y))
        for n,(aa,bb,label) in zip(range(15,29,2) if ti==5 else range(14,28,2),qs):row(out,ti,n,'adopted','Actual numeric endpoint coordinates and literal claimed direction',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    return review(out,jid,'All95 safe segments/public H/currentQ/K54 directly read, including full shared init; init/public identity verified to fully read/rendered batch036 source. Current closure lacks only selected Rex/Ivy x and Hal/Kim y. Therefore retain complete both-axis ranks for Dot/Jay/Mae/Ray and all same-line endpoint comparisons involving only these fully known subjects; delete whole lines containing unknown Ivy/Rex x or Hal/Kim y ranks even when queried pair itself known. Anonymous numeric domains and unselected candidate plans preserved. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [nemo,nan,ouro]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
