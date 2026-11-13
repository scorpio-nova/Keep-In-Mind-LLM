"""Full Qwen122 branch03 first-query read and exact-parent Qwen4 branch00 third-query read."""
import json
from sol_review import HERE, ROOT, pairs
from sol_batch_008 import row, rank, ORDER, pair
from sol_batch_009 import review
from sol_batch_011 import init, X, Y, r, rel


def qwen122():
    jid='qwen122__2d_n8_en_free_shared_objects__random_03__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs/qwen122__2d_n8_en_free_shared_objects__random_04__turn0.json').read_text())
    assert [s for s in j['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1] and j['turns'][:2]==p['turns'][:2]
    out=init()
    generic=[0,2,4,6,8,10,12,14,16,17,19,20,22,33,44,46,47,57,67,68,69,70,71,72,74,81,88,95,102,109,116,123,124,125,126,128,130,133,134,135,136,137,139,140,165,166,167,168,170,171,172,174,177,178,179,180,182,191,193,194,195,197,198,199,200,202,203,204,205,207,209,210,215,217,219]
    for n in generic:row(out,3,n,'generic','Task, bare coordinate header, forbidden example or output/consistency deliberation')
    for numbers,axis,order in [(range(23,31),'x',X),(range(34,42),'y',Y),(range(48,56),'x',X),(range(58,66),'y',Y)]:
        for n,name in zip(numbers,order):row(out,3,n,'adopted','Selected ordinal position linked to complete actual order',r(name,axis))
    row(out,3,31,'adopted','Chosen D/I/H prefix at first three positions',r('Dot','x')+r('Ivy','x')+r('Hal','x'))
    for n in [42,213,214]:row(out,3,n,'adopted','Selected x/y orders including reverse of selected x',pairs('x',X)+pairs('y',Y))
    for n in [141,211,212]:row(out,3,n,'adopted','Complete chosen x-order including explicit abbreviation mapping',pairs('x',X))
    row(out,3,142,'adopted','Complete chosen y-order',pairs('y',Y))
    queries=[('Ray','Dot'),('Rex','Kim'),('Jay','Ivy'),('Dot','Hal'),('Ray','Jay'),('Kim','Dot'),('Ray','Ivy')]
    for i,(a,b) in enumerate(queries):
        base=75+7*i
        row(out,3,base,'adopted','Selected first-endpoint coordinates',r(a))
        row(out,3,base+1,'adopted','Selected second-endpoint coordinates',r(b))
        row(out,3,base+2,'adopted','Numeric x premise expands linked subject ranks',r(a,'x')+r(b,'x'))
        row(out,3,base+3,'adopted','Numeric y premise expands linked subject ranks',r(a,'y')+r(b,'y'))
        row(out,3,base+4,'adopted','Definite conclusion resolved through current query',rel(a,b))
        row(out,3,144+3*i,'adopted','Repeated actual coordinate pair',r(a)+r(b))
        row(out,3,145+3*i,'adopted','Definite symbolic two-axis comparison with no numeric ranks',rel(a,b))
        row(out,3,183+i,'adopted','Definite query-ID pair answer',rel(a,b))
    for n in [131,175]:row(out,3,n,'adopted','Complete definite CoT answer array',sum((rel(a,b) for a,b in queries),[]))
    return review(out,jid,'Entire173-segment current CoT/public query read, and exact full shared init verified against already fully read source. K empty. Full-name and explicitly mapped abbreviation orders agree, unlike branch01. Delete chosen rank/coordinate/order records, selected-order reversals and query-bound conclusions. Keep task-only collinearity/format discussion, neutral headers and quoted alphabetic constraints. No current/future final response or reference/raw read.')


def qwen4():
    jid='qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_00__turn2';parentid=jid[:-1]+'1';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
    assert [s for s in j['segments'] if s['turn']<7]==p['segments'] and j['turns'][:5]==p['turns'][:5]
    a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
    for n in [0,11,22,24,28,32,36,40,44,48,70,92,94,104,108]:row(out,7,n,'generic','Bare recall, query identity, direction definition or verification header')
    for numbers in [range(2,10),range(13,21),range(72,88,2)]:
        for n,name in zip(numbers,ORDER):row(out,7,n,'adopted','Actual selected ordinal expanded to full subject rank',rank(name))
    queries=[('Kim','Dot'),('Rex','Jay'),('Kim','Ivy'),('Mae','Ray'),('Jay','Ivy'),('Kim','Hal'),('Rex','Mae')]
    facts=sum((pair(a,b) for a,b in queries),[])
    for (a,b),n1,n2 in zip(queries,[26,30,34,38,42,46,50],range(54,68,2)):
        for n in [n1,n2]:row(out,7,n,'adopted','Numerical endpoint positions encode complete selected ranks',rank(a)+rank(b))
    for n in [52,68,98,106]:row(out,7,n,'adopted','All-RIGHT claim jointly encodes all seven current query pairs',facts)
    for n,a,b in [(88,'Mae','Ray'),(90,'Rex','Mae'),(100,'Mae','Ray'),(102,'Rex','Mae')]:row(out,7,n,'adopted','Repeated numeric endpoint ranking verification',rank(a)+rank(b))
    row(out,7,96,'adopted','Definite Kim-right-of-Dot statement without numeric rank',pair('Kim','Dot'))
    return review(out,jid,'Entire current CoT/new public answer batch read. Exact prior complete CoT/public history verified against fully read parent. K23 gives complete Jay rank only; preserve linked Jay records across all history, remove every mixed numeric record with any unknown counterpart rank. All-RIGHT phrases encode seven query pairs and include unknown Mae/Ray and Rex/Mae, so delete these whole lines, including question phrasing later confirmed as definite. Pure known Kim-right-of-Dot retained. No current/future final response consulted.')


if __name__=='__main__':
    for fn in [qwen122,qwen4]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
