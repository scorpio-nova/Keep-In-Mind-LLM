"""Handwritten decisions after full reads: Nan2dN8 branch00turn2 and Qwen4 turns."""
import json
from sol_review import HERE, ROOT, record, pairs, subject_rank
from sol_batch_007 import init_decisions, ORDER, decision
from sol_batch_008 import rank, pair, row


def review(out, jid, reason, ambiguous=None):
    return record(jid,out,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=ambiguous or [],candidate_cues_remain=True,current_or_future_response_consulted=False,reason=reason,evidence_notes=['Same-assistant Sol self-review; independent_audit=false.','Only safe inputs history/CoT/K read; current/future response and reference/raw not consulted.','Post-render reread recorded separately.']))


def qwen4(branch):
    jid=f'qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_{branch:02d}__turn1'
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text())
    parent=json.loads((HERE/'inputs/qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_04__turn0.json').read_text())
    assert [s for s in j['segments'] if s['turn']==1]==[s for s in parent['segments'] if s['turn']==1]
    out=init_decisions()
    if branch==0:
        for n in [0,2,4,15,37,39,41,45,49,53,57,61,65,69,85,87,95,97,99,101,103]:
            row(out,3,n,'generic','Task, neutral recall/query header, or formatting')
        for numbers in [range(6,14),range(17,33,2)]:
            for n,name in zip(numbers,ORDER):row(out,3,n,'adopted','Chosen ordinal expanded against selected full permutation',rank(name))
        row(out,3,33,'adopted','Explicit chosen full permutation',pairs('x',ORDER))
        row(out,3,35,'adopted','Selected first Dot and second Ivy, mixed with prohibited examples',rank('Dot')+rank('Ivy'))
        queries=[('Jay','Hal'),('Ray','Jay'),('Ray','Rex'),('Kim','Jay'),('Hal','Rex'),('Ray','Kim'),('Mae','Hal')]
        for (a,b),n1,n2,n3 in zip(queries,[43,47,51,55,59,63,67],range(71,85,2),range(88,95)):
            for n in [n1,n2]:row(out,3,n,'adopted','Numeric ranks imply extra comparisons beyond the requested pair',rank(a)+rank(b))
            row(out,3,n3,'adopted','Historical CoT answer record, retained iff in current K',pair(a,b))
        row(out,5,0,'adopted','Recalls full chosen permutation and positions',pairs('x',ORDER))
        for n in [2,13,15,19,23,27,31,35,39,43,59,61]:row(out,5,n,'generic','Bare recall, query heading, or format deliberation')
        for n,name in zip(range(4,12),ORDER):row(out,5,n,'adopted','Repeated chosen ordinal positions',rank(name))
        current=[('Mae','Jay'),('Dot','Ray'),('Ray','Ivy'),('Kim','Rex'),('Ivy','Hal'),('Jay','Dot'),('Rex','Ivy')]
        for (a,b),n1,n2 in zip(current,[17,21,25,29,33,37,41],range(45,59,2)):
            for n in [n1,n2]:row(out,5,n,'adopted','Actual chosen numerical position comparison',rank(a)+rank(b))
    else:
        assert branch==3
        parentid='qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_03__turn0'
        old=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
        assert [s for s in j['segments'] if s['turn'] in [1,3]]==old['segments']
        a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text())
        out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
        for n in [0,11,22,24,26,30,34,38,42,46,50,54,64,66]:row(out,5,n,'generic','Bare recall, query identifier, or generic verification')
        for numbers in [range(2,10),range(13,21)]:
            for n,name in zip(numbers,ORDER):row(out,5,n,'adopted','Actual selected ordinal linked to original table',rank(name))
        current=[('Mae','Dot'),('Ivy','Ray'),('Ray','Kim'),('Ivy','Kim'),('Ray','Mae'),('Rex','Ivy'),('Hal','Ray')]
        for (a,b),n1,n2 in zip(current,[28,32,36,40,44,48,52],range(56,63)):
            for n in [n1,n2]:row(out,5,n,'adopted','Selected numerical ranks used as definite premise',rank(a)+rank(b))
    return review(out,jid,'Complete public history and CoT read; exact shared init/prior-prefix identities verified. One adopted Dot/Ivy/Hal/Jay/Kim/Ray/Mae/Rex permutation. Reapply larger historical K to all original annotations: historical pure answer records retained, numeric ranks deleted whenever any comparison is unknown. Forbidden alphabetic/reverse examples and earlier genuinely unselected plans remain. No current response consulted.')


X=['Hal','Ivy','Ray','Dot','Jay','Kim','Rex','Mae']
Y=['Jay','Dot','Ray','Hal','Kim','Rex','Ivy','Mae']


def rr(name, axes='xy'):
    return sum((subject_rank(axis,name,X if axis=='x' else Y) for axis in axes),[])


def rel(a,b):
    result=[]
    for axis,order in [('x',X),('y',Y)]:
        lo,hi=(a,b) if order.index(a)<order.index(b) else (b,a)
        result.append(dict(axis=axis,before=lo,after=hi))
    return result


def nan():
    jid='nanbeige33__2d_n8_en_free_shared_objects__random_00__turn2';out={}
    for n in [0,1,2,3,4,5,7,9,11,13,15,17,19]:row(out,1,n,'generic','Task constraints and acknowledgment formatting; no chosen positions')
    for n in [0,2,4,6,8,9,10,11,12,13,14,15,17,19,21,23,30,32,34,38,46,48,53,55,64,66,80,81,82,83,84,85,86,87,89,91,93,95,99,114,121,128,132,148,160,162,186,192,194,198,200,201,203,206]:
        row(out,3,n,'generic','Neutral planning, query inventory, generic consistency rule or format header')
    # These incomplete layouts are explicitly abandoned for coordinate collisions;
    # the contradictory answer proposal is explicitly rejected at line78.
    for n in [24,25,26,27,28,35,36,39,40,41,42,43,44,56,57,58,59,60,61,62,68,69,70,71,72,73,74,76,78]:
        row(out,3,n,'candidate','Explicitly abandoned collision draft or rejected contradictory query assignment')
    row(out,3,50,'adopted','Earlier complete selected x-world remains adopted despite later revision',pairs('x',['Ivy','Hal','Dot','Kim','Jay','Rex','Ray','Mae']))
    row(out,3,51,'adopted','Earlier complete selected y-world remains adopted despite later revision',pairs('y',['Jay','Hal','Dot','Ivy','Kim','Rex','Mae','Ray']))
    row(out,3,97,'adopted','Selected partial triangle orders used in final table',pairs('x',['Ray','Dot','Jay'])+pairs('y',['Jay','Dot','Ray']))
    for n in [100,104]:row(out,3,n,'ambiguous','Adopted calculation internally contradicts its selected order and directional wording')
    for n,a,b in [(101,'Dot','Ray'),(102,'Jay','Ray'),(106,'Ivy','Dot'),(108,'Jay','Rex'),(110,'Rex','Kim'),(112,'Ray','Hal')]:
        row(out,3,n,'adopted','Explicit selected two-axis pair constraint',rel(a,b))
    for n,axis,order in [(115,'x',['Ray','Dot','Jay']),(116,'x',['Ivy','Dot']),(117,'x',['Jay','Rex']),(118,'x',['Kim','Rex']),(119,'x',['Hal','Ray']),
                        (122,'y',['Jay','Dot','Ray']),(123,'y',['Dot','Ivy']),(124,'y',['Jay','Rex']),(125,'y',['Kim','Rex']),(126,'y',['Ray','Hal'])]:
        row(out,3,n,'adopted','Selected symbolic inequality chain',pairs(axis,order))
    row(out,3,130,'adopted','Combined selected x constraints',pairs('x',['Hal','Ray','Dot','Jay','Rex'])+pairs('x',['Ivy','Dot'])+pairs('x',['Kim','Rex']))
    yc=pairs('y',['Jay','Dot','Ray','Hal'])+pairs('y',['Dot','Ivy'])+pairs('y',['Kim','Rex'])+pairs('y',['Jay','Rex'])
    for n in [144,146]:row(out,3,n,'adopted','Combined symbolic selected y constraints',yc)
    for n,name in zip(range(133,141),X):row(out,3,n,'adopted','Selected absolute x rank linked to full table',rr(name,'x'))
    row(out,3,142,'adopted','Numeric selected x verification links every stated subject rank',sum((rr(name,'x') for name in ['Hal','Ray','Dot','Jay','Rex','Ivy','Kim']),[]))
    for n,name in zip(range(149,157),Y):row(out,3,n,'adopted','Selected absolute y rank linked to full table',rr(name,'y'))
    row(out,3,158,'adopted','Numeric y verification reveals full ranks of mentioned subjects',sum((rr(name,'y') for name in ['Jay','Dot','Ray','Ivy','Rex','Kim','Hal']),[]))
    names=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']
    for n,name in zip(range(163,171),names):row(out,3,n,'adopted','Final adopted two-axis coordinates',rr(name))
    hist=[('Ivy','Dot'),('Dot','Jay'),('Jay','Rex'),('Dot','Ray'),('Jay','Ray'),('Rex','Kim'),('Ray','Hal')]
    for n,(a,b) in zip(range(172,186,2),hist):row(out,3,n,'adopted','Numeric coordinate premise plus selected pair conclusion',rr(a)+rr(b))
    row(out,3,188,'adopted','Full adopted x-order mixed with forbidden alphabetical comparison',pairs('x',X))
    row(out,3,190,'adopted','Full adopted y-order',pairs('y',Y))
    for n in [196,204]:row(out,3,n,'adopted','Complete chosen historical query answer array',sum((rel(a,b) for a,b in hist),[]))
    for turn in [5,7]:
        for n in [0,2]:row(out,turn,n,'generic','Bare selected-world recall header without concrete position')
        for n,name in zip(range(3,11),names):row(out,turn,n,'adopted','Repeated final adopted coordinates',rr(name))
    for n in [12,28,38]:row(out,5,n,'generic','Query transition, verification heading, or formatting')
    second=[('Rex','Mae'),('Hal','Kim'),('Ivy','Kim'),('Jay','Kim'),('Rex','Ivy'),('Rex','Dot'),('Mae','Dot')]
    for (a,b),n1,n2 in zip(second,range(14,28,2),range(30,37)):
        for n in [n1,n2]:row(out,5,n,'adopted','Repeated concrete endpoint coordinates expose both ranks',rr(a)+rr(b))
    current=[('Dot','Hal'),('Mae','Hal'),('Ivy','Jay'),('Ivy','Mae'),('Ray','Kim'),('Rex','Hal'),('Hal','Ivy')]
    for (a,b),n1,n2 in zip(current,range(12,26,2),range(27,34)):
        for n in [n1,n2]:row(out,7,n,'adopted','Current selected endpoint coordinates expose complete linked ranks',rr(a)+rr(b))
    for n in [26,35]:row(out,7,n,'generic','Generic verification or output instruction')
    return review(out,jid,'All210 segments fully read. Early collision drafts and the explicitly rejected inconsistent answer set remain candidates, not unconditional relations. The earlier complete x/y selection at50/51 remains adopted even after revision. Final x Hal/Ivy/Ray/Dot/Jay/Kim/Rex/Mae and y Jay/Dot/Ray/Hal/Kim/Rex/Ivy/Mae coordinates expand to linked ranks. K has53 facts: preserve fully known symbolic constraints and subjects; delete unknown Hal-versus-Ivy and Ray-versus-Ivy x comparisons or Ivy-versus-Mae y comparisons. Contradictory adopted triangle calculations100/104 conservatively ambiguous-deleted. Original public finals unchanged.',ambiguous=['t3_l100','t3_l104'])


if __name__=='__main__':
    for fn in [nan,lambda:qwen4(0),lambda:qwen4(3)]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
