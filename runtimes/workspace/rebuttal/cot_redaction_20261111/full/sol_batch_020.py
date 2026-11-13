"""Five fully read exact-parent extensions, each re-evaluated against its own public K."""
from sol_review import pairs
from sol_batch_008 import row, rank, ORDER
from sol_batch_009 import review
from sol_batch_013 import O, r as r4, p as pair4
from sol_batch_018 import parent_annotations
from sol_batch_011 import X, Y, r as r122, rel as rel122


def n4(branch):
    jid=f'qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_{branch:02d}__turn2';out=parent_annotations(jid,7)
    if branch==1:
        for n in [0,9,11,12,14,18,26,28,30,33]:row(out,7,n,'generic','Bare recall/query identity, verification or formatting')
        row(out,7,2,'adopted','Complete actual chosen permutation',pairs('x',O))
        for n,name in zip(range(4,8),O):row(out,7,n,'adopted','Chosen ordinal linked to full original order',r4(name))
        for n,a,b in [(16,'Dot','Ivy'),(20,'Hal','Jay')]:row(out,7,n,'adopted','Numeric chosen endpoint ranks',r4(a)+r4(b))
        for n,a,b in [(22,'Dot','Ivy'),(24,'Hal','Jay'),(31,'Dot','Ivy'),(32,'Hal','Jay')]:row(out,7,n,'adopted','Definite current pair statement or CoT JSON record',pair4(a,b))
    else:
        assert branch==3
        for n in [0,18,22]:row(out,7,n,'generic','Query/verification transition or output formatting')
        row(out,7,2,'adopted','Full actual selected permutation',pairs('x',O))
        for n,name in zip([4,6,8,10],O):row(out,7,n,'adopted','Actual ordinal linked to full order',r4(name))
        for n,a,b in [(12,'Ivy','Jay'),(14,'Ivy','Dot'),(16,'Ivy','Dot')]:row(out,7,n,'adopted','Selected numeric rank reasoning',r4(a)+r4(b))
        row(out,7,20,'adopted','Complete definite answer array',pair4('Ivy','Jay')+pair4('Ivy','Dot'))
    return review(out,jid,'Entire new historical public answer batch/current query and added CoT read; full parent CoT/public fields exactly verified to previously fully read input. Reapply K across all old selected records. Branch01 K5 leaves only Dot/Ivy unknown: Hal/Jay ranks are fully determined and preserved, Dot/Ivy ranks and mixed calculations removed. Branch03 K4 leaves Dot/Ivy and Ivy/Jay unknown, preserving only complete Hal rank. Earlier chosen permutations remain adopted despite revision; unchosen initial trial retained. No current/future final response read.')


def n8():
    jid='qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_00__turn3';out=parent_annotations(jid,9)
    for n in [0,11,22,24,28,32,36,40,44,48,52,68,70]:row(out,9,n,'generic','Bare recall/query identifier or generic verification/formatting')
    for numbers in [range(2,10),range(13,21)]:
        for n,name in zip(numbers,ORDER):row(out,9,n,'adopted','Actual selected ordinal linked to full selected table',rank(name))
    queries=[('Hal','Ray'),('Dot','Mae'),('Kim','Mae'),('Ivy','Dot'),('Mae','Ivy'),('Dot','Hal'),('Rex','Dot')]
    for (a,b),n1,n2 in zip(queries,[26,30,34,38,42,46,50],range(54,68,2)):
        for n in [n1,n2]:row(out,9,n,'adopted','Chosen numeric endpoint positions expand full selected ranks',rank(a)+rank(b))
    return review(out,jid,'Entire added CoT and new public answer batch/current query read. Exact complete parent verified fully read. K26 lacks only Dot/Ivy and Dot/Hal. Preserve complete Jay/Kim/Ray/Mae/Rex ranks across every history turn, remove Dot/Ivy/Hal ranks and any mixed numeric premise using those subjects. Pure known current history conclusions remain. Repeated all-RIGHT records from prior query now all K-entailable and preserved, while their mixed numeric justifications may still disclose unknown ranks. No current/future final response read.')


def qwen122(branch,batch):
    jid=f'qwen122__2d_n8_en_free_shared_objects__random_{branch:02d}__turn{batch}';turn=3+2*batch;out=parent_annotations(jid,turn)
    if branch==1:
        assert batch==1
        for n in [0,1,3,7,17,18,19,20,21,23,24,31,38,45,52,59,66,73,75,78,79,80,81,82,84]:row(out,5,n,'generic','Bare recall/query identifier, generic direction definition or formatting')
        row(out,5,4,'adopted','Full actual x-order',pairs('x',X))
        row(out,5,5,'adopted','Full actual y-order',pairs('y',Y))
        for n,name in zip(range(8,16),X):row(out,5,n,'adopted','Actual subject coordinates',r122(name))
        queries=[('Hal','Kim'),('Ray','Ivy'),('Hal','Rex'),('Jay','Mae'),('Jay','Ray'),('Hal','Ivy'),('Dot','Mae')]
        start=25
        row(out,5,76,'adopted','Complete chosen current CoT JSON answer array',sum((rel122(a,b) for a,b in queries),[]))
    else:
        assert branch==4 and batch==2
        for n in [0,1,2,12,22,32,33,40,47,54,61,68,75,82,83,84,85,86,88,91,100,101]:row(out,7,n,'generic','Bare recall/order header/query identifier or formatting')
        for numbers,axis,order in [(range(3,11),'x',X),(range(13,21),'y',Y)]:
            for n,name in zip(numbers,order):row(out,7,n,'adopted','Chosen ordinal linked to selected full order',r122(name,axis))
        for n,name in zip(range(23,31),X):row(out,7,n,'adopted','Selected two-axis coordinates',r122(name))
        queries=[('Rex','Dot'),('Mae','Rex'),('Dot','Mae'),('Mae','Kim'),('Hal','Dot'),('Ray','Hal'),('Jay','Rex')]
        start=34
        row(out,7,89,'adopted','Complete chosen current CoT answer array',sum((rel122(a,b) for a,b in queries),[]))
    for i,(a,b) in enumerate(queries):
        base=start+7*i
        row(out,turn,base,'adopted','Actual first-endpoint coordinates',r122(a))
        row(out,turn,base+1,'adopted','Actual second-endpoint coordinates',r122(b))
        row(out,turn,base+2,'adopted','Numeric x comparison linked to complete selected ranks',r122(a,'x')+r122(b,'x'))
        row(out,turn,base+3,'adopted','Numeric y comparison linked to complete selected ranks',r122(a,'y')+r122(b,'y'))
        row(out,turn,base+4,'adopted','Pure definite relation resolved by query context',rel122(a,b))
        if branch==4:row(out,7,92+i,'adopted','Repeated numerical coordinates of selected endpoints',r122(a)+r122(b))
    return review(out,jid,'Entire added CoT/public history/current query read; exact full parent CoT/public fields verified against fully read source. Reapply each prefix-specific K to every original annotation. Branch01 preserves pure known old answers and the currently entailed Dot/Mae NW conclusion only; Jay/Ray is unknown and removed, as are unknown coordinate/rank premises. Branch04 has complete Ray x/y rank, retained across history; remaining mixed coordinates removed where any rank comparison is unknown, and known current Ray/Hal SE kept. Four original branch01 abbreviated conflicting records remain conservatively ambiguous-deleted, with original text preserved. No current/future final response read.',ambiguous=['t3_l46','t3_l47','t3_l48','t3_l49'] if branch==1 else [])


if __name__=='__main__':
    for fn in [lambda:n4(1),n8,lambda:qwen122(1,1),lambda:qwen122(4,2),lambda:n4(3)]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
