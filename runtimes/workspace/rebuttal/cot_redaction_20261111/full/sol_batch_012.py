"""Two fully read third-query Qwen4 prefixes with exact already-read parents."""
import json
from sol_review import HERE, ROOT
from sol_batch_007 import ORDER
from sol_batch_008 import row, rank, pair
from sol_batch_009 import review


def build(branch):
    jid=f'qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_{branch:02d}__turn2'
    parentid=jid[:-1]+'1'
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
    assert [s for s in j['segments'] if s['turn']<7]==p['segments']
    assert j['turns'][:5]==p['turns'][:5]
    a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
    if branch==3:
        for n in [0,11,22,24,28,32,36,40,44,48,52,62,64]:row(out,7,n,'generic','Bare recall, query identity or generic verification/formatting')
        for numbers in [range(2,10),range(13,21)]:
            for n,name in zip(numbers,ORDER):row(out,7,n,'adopted','Selected ordinal linked to full actual table',rank(name))
        queries=[('Kim','Dot'),('Ray','Rex'),('Hal','Kim'),('Jay','Ray'),('Ivy','Mae'),('Rex','Mae'),('Jay','Hal')]
        for (a,b),n1,n2 in zip(queries,[26,30,34,38,42,46,50],range(54,61)):
            for n in [n1,n2]:row(out,7,n,'adopted','Numeric endpoint positions encode complete chosen ranks',rank(a)+rank(b))
    else:
        assert branch==4
        for n in [0,2,13,24,26,30,36,40,44,48,52,56,66,68,70,78]:row(out,7,n,'generic','Bare recall, query identifier or output formatting')
        for numbers in [range(4,12),range(15,23)]:
            for n,name in zip(numbers,ORDER):row(out,7,n,'adopted','Selected position table expands subject rank',rank(name))
        queries=[('Mae','Kim'),('Kim','Ivy'),('Jay','Ray'),('Rex','Mae'),('Kim','Ray'),('Jay','Dot'),('Ivy','Hal')]
        for (a,b),n1,n2,n3 in zip(queries,[28,32,38,42,46,50,54],range(58,65),range(71,78)):
            for n in [n1,n2]:row(out,7,n,'adopted','Numeric selected endpoint comparisons reveal complete ranks',rank(a)+rank(b))
            row(out,7,n3,'adopted','Pure definite CoT JSON answer; subject resolved by query ID',pair(a,b))
        row(out,7,34,'adopted','Extra numeric Kim/Ivy verification',rank('Kim')+rank('Ivy'))
    return review(out,jid,'New public historical answer batch, K and entire new CoT read; complete prior CoT verified exactly identical to fully read parent. Re-evaluate all original selected records against larger K: branch03 now knows complete Dot and Ivy ranks, so retain those linked records and their joint numerical comparisons. Branch04 lacks any complete subject rank, retaining only pure K-entailable answers. Candidates/prohibited examples and bare headers preserved. Current numeric answers expand full selected ranks, not merely query pair. No current/future final response consulted.')


if __name__=='__main__':
    for branch in [3,4]:
        c=build(branch);print(c['id'],'deleted',len(c['deleted_ids']))
