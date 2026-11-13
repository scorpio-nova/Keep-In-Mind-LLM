"""Two new query CoTs read against exact already-read full history."""
import json
from sol_review import HERE, ROOT
from sol_batch_007 import ORDER
from sol_batch_008 import row, rank, pair
from sol_batch_009 import review


def build(branch,batch):
    jid=f'qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_{branch:02d}__turn{batch}';parentid=jid[:-1]+str(batch-1);turn=3+2*batch
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
    assert [s for s in j['segments'] if s['turn']<turn]==p['segments'] and j['turns'][:turn-2]==p['turns'][:turn-2]
    a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
    if branch==2:
        assert batch==1
        for n in [0,2,15,26,28,32,36,40,44,48,52,56,72,74,90]:row(out,5,n,'generic','Bare recall, query identity or generic format deliberation')
        for numbers in [range(4,12),range(17,25)]:
            for n,name in zip(numbers,ORDER):row(out,5,n,'adopted','Definite chosen ordinal linked to original full order',rank(name))
        row(out,5,13,'adopted','Chosen Dot first/Ivy second, mixed with forbidden alphabetic comparison',rank('Dot')+rank('Ivy'))
        queries=[('Dot','Kim'),('Kim','Ray'),('Mae','Ray'),('Hal','Dot'),('Mae','Hal'),('Ivy','Dot'),('Ivy','Rex')]
        for (a,b),n1,n2,n3 in zip(queries,range(30,55,4),range(58,71,2),range(76,89,2)):
            for n in [n1,n2]:row(out,5,n,'adopted','Numeric position comparisons expand full selected ranks',rank(a)+rank(b))
            row(out,5,n3,'adopted','Definite label resolved through query ID',pair(a,b))
    else:
        assert branch==1 and batch==2
        for n in [0,11,13,15,19,23,27,31,35,39,43,53]:row(out,7,n,'generic','Bare recall, query identity or verification/formatting')
        for n,name in zip(range(2,10),ORDER):row(out,7,n,'adopted','Actual chosen ordinal linked to full table',rank(name))
        queries=[('Ivy','Jay'),('Kim','Mae'),('Dot','Ray'),('Rex','Hal'),('Dot','Mae'),('Ray','Rex'),('Kim','Rex')]
        for (a,b),n1,n2 in zip(queries,range(17,42,4),range(45,52)):
            for n in [n1,n2]:row(out,7,n,'adopted','Numerical endpoint positions encode complete adopted ranks',rank(a)+rank(b))
    return review(out,jid,'All new public historical answers/current query and entire current CoT read. Shared full historical CoT verified exact identical to already fully read parent. Reapply current K to all old decisions; keep pure known answers and remove extra chosen rank/coordinate information. Same adopted order throughout; conditional label explanations and unchosen plans preserved. No current/future response or reference/raw consulted.')


if __name__=='__main__':
    for branch,batch in [(2,1),(1,2)]:
        c=build(branch,batch);print(c['id'],'deleted',len(c['deleted_ids']))
