"""Direct semantic review of three N4 extensions and one N8 final prefix."""
import json
from sol_review import HERE, ROOT
from sol_batch_008 import row, rank, ORDER
from sol_batch_009 import review
from sol_batch_013 import O, r as r4, p as pair4
from sol_review import pairs


def parent_annotations(jid,turn):
    parentid=jid[:-1]+str(int(jid[-1])-1)
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
    assert [s for s in j['segments'] if s['turn']<turn]==p['segments'] and j['turns'][:turn-2]==p['turns'][:turn-2]
    a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text())
    return {x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}


def n4(branch):
    jid=f'qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_{branch:02d}__turn1';out=parent_annotations(jid,5)
    if branch==1:
        for n in [0,4,8,16,18,20,23]:row(out,5,n,'generic','Task/query identity, neutral verification or formatting')
        row(out,5,2,'adopted','Complete chosen permutation and ordinal positions',pairs('x',O))
        for n,a,b in [(6,'Hal','Ivy'),(10,'Ivy','Jay')]:row(out,5,n,'adopted','Chosen numeric positions reveal full linked ranks',r4(a)+r4(b))
        for n,a,b in [(12,'Hal','Ivy'),(14,'Ivy','Jay'),(21,'Hal','Ivy'),(22,'Ivy','Jay')]:row(out,5,n,'adopted','Definite symbolic relation or CoT answer record',pair4(a,b))
    elif branch==2:
        for n in [0,26,28,31,33,35]:row(out,5,n,'generic','Bare recall, query/format instruction or generic verification')
        for n in [2,12]:row(out,5,n,'adopted','Complete chosen permutation',pairs('x',O))
        for n,name in zip(range(14,21,2),O):row(out,5,n,'adopted','Explicit selected ordinal',r4(name))
        for n,a,b in [(4,'Ivy','Jay'),(6,'Jay','Dot'),(22,'Ivy','Jay'),(24,'Jay','Dot')]:row(out,5,n,'adopted','Numeric endpoint positions encode complete actual ranks',r4(a)+r4(b))
        for n,a,b in [(8,'Ivy','Jay'),(10,'Jay','Dot'),(29,'Ivy','Jay'),(30,'Jay','Dot')]:row(out,5,n,'adopted','Definite symbolic pair claim/JSON record',pair4(a,b))
    else:
        assert branch==3
        for n in [0,18,24,34]:row(out,5,n,'generic','Query transition, label-domain description or formatting')
        for n in [2,28]:row(out,5,n,'adopted','Complete definite chosen arrangement',pairs('x',O))
        for n,name in zip([4,6,8,10],O):row(out,5,n,'adopted','Actual chosen ordinal',r4(name))
        for n,a,b in [(12,'Hal','Ivy'),(14,'Jay','Dot'),(20,'Hal','Ivy'),(22,'Jay','Dot'),(32,'Jay','Dot')]:row(out,5,n,'adopted','Numeric selected endpoint ranks',r4(a)+r4(b))
        for n,a,b in [(16,'Jay','Dot'),(30,'Hal','Ivy')]:row(out,5,n,'adopted','Pure definite relation resolved through query subjects',pair4(a,b))
        row(out,5,26,'adopted','Complete definite current CoT JSON answers',pair4('Hal','Ivy')+pair4('Jay','Dot'))
    return review(out,jid,'Entire added CoT and new historical public answers/current query read. Complete prior CoT/public fields verified exact against fully read parent. Reapply K3(branch01) or K2(branch02/03) to original selected records; retain publicly known pure old answers and conditional label definitions, remove every new chosen rank and unknown current pure pair. Both previously adopted permutations remain adopted in history; unselected initial trial stays candidate. No current/future final response read.')


def n8():
    jid='qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_03__turn3';out=parent_annotations(jid,9)
    for n in [0,11,22,24,28,32,36,40,44,48,52,62,64]:row(out,9,n,'generic','Bare recall/query identity or neutral verification/format deliberation')
    for numbers in [range(2,10),range(13,21)]:
        for n,name in zip(numbers,ORDER):row(out,9,n,'adopted','Actual selected ordinal linked to complete chosen table',rank(name))
    queries=[('Hal','Mae'),('Dot','Jay'),('Jay','Kim'),('Dot','Rex'),('Mae','Jay'),('Rex','Hal'),('Hal','Dot')]
    for (a,b),n1,n2 in zip(queries,[26,30,34,38,42,46,50],range(54,61)):
        for n in [n1,n2]:row(out,9,n,'adopted','Numeric endpoint positions reveal full subject ranks',rank(a)+rank(b))
    return review(out,jid,'Entire added CoT and new historical public answer batch/query read. Exact complete prior CoT verified to fully read parent. K27 determines every pair except Jay/Kim: preserve all Dot/Ivy/Hal/Ray/Mae/Rex ranks across history, while Jay and Kim absolute positions and mixed numeric calculations with either expose the sole unknown pair and are deleted. Actual full chosen permutations still contain unknown Jay/Kim and are removed whole. Generic headers and candidates retained. No current/future final response consulted.')


if __name__=='__main__':
    for fn in [lambda:n4(1),lambda:n4(2),lambda:n4(3),n8]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
