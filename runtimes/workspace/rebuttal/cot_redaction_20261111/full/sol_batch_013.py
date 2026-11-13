"""Three N4 initial-query prefixes read in full; shared init re-read after truncation."""
import json
from sol_review import HERE, pairs, subject_rank
from sol_batch_008 import row
from sol_batch_009 import review

O=['Hal','Dot','Ivy','Jay']


def r(name):return subject_rank('x',name,O)


def p(a,b):
    lo,hi=(a,b) if O.index(a)<O.index(b) else (b,a)
    return [dict(axis='x',before=lo,after=hi)]


def init():
    out={}
    generic=[0,2,4,6,10,*range(16,40,2),42,44,*range(48,168,2),168,169,170,171,*range(173,269,2),273,*range(275,303,2)]
    for n in generic:row(out,1,n,'generic','Task, forbidden alphabetical example or acknowledgment-only deliberation')
    row(out,1,8,'candidate','Dot/Ivy/Hal/Jay is an unselected initial alternative among multiple trials')
    for n in [12,14,269,271]:row(out,1,n,'adopted','Chosen Hal/Dot/Ivy/Jay world confirmed and later used as premise',pairs('x',O))
    for n in [40,46]:row(out,1,n,'adopted','Earlier actually selected Hal/Ivy/Dot/Jay world, later revised',pairs('x',['Hal','Ivy','Dot','Jay']))
    return out


def build(branch):
    jid=f'qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_{branch:02d}__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());par=json.loads((HERE/'inputs/qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_02__turn0.json').read_text())
    assert [s for s in j['segments'] if s['turn']==1]==[s for s in par['segments'] if s['turn']==1]
    assert j['turns'][:2]==par['turns'][:2] and j['closure']['facts']==[]
    out=init()
    if branch==2:
        for n in [0,20,24,42,44,47,49,51,53,55,63]:row(out,3,n,'generic','Task/output instruction or genuine conditional inverse-label explanation')
        for n in [2,4,14,26,36,57]:row(out,3,n,'adopted','Recalls complete actual chosen permutation',pairs('x',O))
        for numbers in [[6,8,10,12],[28,30,32,34]]:
            for n,name in zip(numbers,O):row(out,3,n,'adopted','Selected ordinal/rank linked to full order',r(name))
        for n in [16,38,45,59]:row(out,3,n,'adopted','Definite Hal-left-of-Dot claim, including query answer records',p('Hal','Dot'))
        for n in [22,40,46,61]:row(out,3,n,'adopted','Definite Hal-left-of-Jay claim',p('Hal','Jay'))
        row(out,3,18,'adopted','Actual Hal/Jay absolute positions and conclusion',r('Hal')+r('Jay'))
    elif branch==3:
        for n in [0,17,21,29,31,34,42,44,46,48,50,52]:row(out,3,n,'generic','Task/output instruction or genuine conditional inverse-label explanation')
        for n in [2,4,11,36]:row(out,3,n,'adopted','Complete chosen permutation recalled and used',pairs('x',O))
        for n,name in zip([6,7,8,9],O):row(out,3,n,'adopted','Selected ordinal linked to full chosen order',r(name))
        for n,a,b in [(13,'Dot','Hal'),(15,'Hal','Jay'),(38,'Dot','Hal'),(40,'Hal','Jay')]:row(out,3,n,'adopted','Explicit selected numeric positions',r(a)+r(b))
        for n in [19,25,27,33]:row(out,3,n,'adopted','Actual Hal-left-of-Jay conclusion',p('Hal','Jay'))
        for n in [23,32]:row(out,3,n,'adopted','Actual Hal-left-of-Dot conclusion',p('Hal','Dot'))
        row(out,3,54,'adopted','Complete definite JSON answer pair',p('Hal','Dot')+p('Hal','Jay'))
    else:
        assert branch==1
        for n in [0,4,18,20,24,28,30,38,48,62,64,67,69,71,73,83]:row(out,3,n,'generic','Task, forbidden alphabetical example, pure conditional explanation or format instruction')
        for n in [2,6,16,32,44,46,75,77]:row(out,3,n,'adopted','Complete chosen order, also explicit recalled-choice references',pairs('x',O))
        for n,name in zip([8,10,12,14],O):row(out,3,n,'adopted','Actual chosen ordinal',r(name))
        for n,a,b in [(22,'Dot','Jay'),(26,'Hal','Dot'),(79,'Dot','Jay'),(81,'Hal','Dot')]:row(out,3,n,'adopted','Selected numeric endpoint positions',r(a)+r(b))
        for n in [34,40,54,65]:row(out,3,n,'adopted','Actual Dot-left-of-Jay conclusion',p('Dot','Jay'))
        for n in [36,42,60,66]:row(out,3,n,'adopted','Actual Hal-left-of-Dot conclusion',p('Hal','Dot'))
        for n,name in [(50,'Dot'),(52,'Jay'),(56,'Hal'),(58,'Dot')]:row(out,3,n,'adopted','Selected absolute ordinal restatement',r(name))
        row(out,3,85,'adopted','Both RIGHT labels resolved through preceding queries',p('Dot','Jay')+p('Hal','Dot'))
    return review(out,jid,'All shared init and branch-specific current CoT/public query read fully. Initial tool truncation was repaired by a complete untruncated init re-read plus complete current-text reads before recording. K empty. Hal/Dot/Ivy/Jay adopted; earlier selected-and-validated Hal/Ivy/Dot/Jay remains adopted after revision. Dot/Ivy/Hal/Jay was a genuinely unselected initial alternative among multiple trials. Remove all chosen order/rank/definite answer records; retain prohibited alphabetic lists and genuine if-then inverse-label explanations. Same assistant self-review; no current/future final response read.')


if __name__=='__main__':
    for branch in [2,3,1]:
        c=build(branch);print(c['id'],'deleted',len(c['deleted_ids']))
