"""Directly read two full Qwen122 first-query prefixes and one Qwen4 second-query prefix."""
import json
from sol_review import HERE, ROOT, pairs, subject_rank
from sol_batch_007 import decision
from sol_batch_008 import row, rank, ORDER
from sol_batch_009 import review

X=['Dot','Ivy','Hal','Jay','Mae','Kim','Rex','Ray']
Y=['Ray','Mae','Kim','Jay','Ivy','Hal','Dot','Rex']


def r(name,axes='xy'):
    return sum((subject_rank(axis,name,X if axis=='x' else Y) for axis in axes),[])


def rel(a,b,axes='xy'):
    out=[]
    for axis in axes:
        order=X if axis=='x' else Y
        lo,hi=(a,b) if order.index(a)<order.index(b) else (b,a)
        out.append(dict(axis=axis,before=lo,after=hi))
    return out


def init():
    out={}
    generic=[0,2,*range(3,15),*range(16,21),23,24,26,27,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49,51,52,53,54,56,57,58,60,62,63,64,66,67,68,70,71,73,74,75,77,78,79,81,83,84,86,87,88,89,91,92,94,95,96,97,99,100,101,102,104,105,106,107,108,109,110,111,113,115,116,117,118,119,121,122,124,125,126,128,129,131,132,133,135,136,137,139,141,142,143,144,146,147,149,150,151,153,154,155,156,158,159,161,163,164,165,166,168,170,171,172,174,176,177,178,180,182,183,184,185,186,188,189,190,191,192,193,194,196,198,199,200,201,202,203,205,206,207,209,210,211,213,214,215,217,219,220,222,223,224,225]
    for n in generic:row(out,1,n,'generic','Task, prohibited alphabetical example, neutral selection header or acknowledgment formatting')
    row(out,1,21,'adopted','Actual selected x-order',pairs('x',X))
    row(out,1,22,'adopted','Actual selected y-order',pairs('y',Y))
    return out


def qwen122(branch):
    jid=f'qwen122__2d_n8_en_free_shared_objects__random_{branch:02d}__turn0'
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());parent=json.loads((HERE/'inputs/qwen122__2d_n8_en_free_shared_objects__random_04__turn0.json').read_text())
    assert [s for s in j['segments'] if s['turn']==1]==[s for s in parent['segments'] if s['turn']==1]
    assert j['closure']['facts']==[]
    out=init()
    if branch==4:
        generic=[0,2,3,4,*range(6,30),31,32,33,34,36,46,47,50,51,53,63,64,67,68,71,72,74,75,76,77,79,89,99,100,101,102,103,104,106,108,115,122,129,136,143,150,157,182,185,186,187,188,189,190,192,194,195,196,198,200,202,209,210,212,213]
        for n in generic:row(out,3,n,'generic','Neutral recall/task/query/format reasoning or unselected prohibited alpha example')
        for numbers,axis,order in [(range(37,45),'x',X),(range(54,62),'y',Y),(range(80,88),'x',X),(range(90,98),'y',Y)]:
            for n,name in zip(numbers,order):row(out,3,n,'adopted','Selected ordinal position linked to its full order',r(name,axis))
        for n in [48,65,158,197,204]:row(out,3,n,'adopted','Full actual x-order including abbreviation mapping',pairs('x',X))
        for n in [66,70,159,203,207]:row(out,3,n,'adopted','Full actual y-order including abbreviation mapping',pairs('y',Y))
        for n in [69,206]:row(out,3,n,'adopted','Explicit reverse of chosen x-order reconstructs original selected order',pairs('x',X))
        row(out,3,49,'adopted','Explicit selected Ivy second and Hal third',r('Ivy','x')+r('Hal','x'))
        row(out,3,199,'adopted','Three swaps from alphabetical list encode actual chosen permutation',pairs('x',X))
        row(out,3,201,'adopted','Selected x-order starts with Dot',r('Dot','x'))
        row(out,3,205,'adopted','Selected y starts Ray and x starts Dot',r('Ray','y')+r('Dot','x'))
        row(out,3,208,'adopted','Y second Mae versus reversed-X second Rex gives actual ranks',r('Mae','y')+r('Rex','x'))
        queries=[('Kim','Ivy'),('Jay','Ray'),('Jay','Dot'),('Hal','Mae'),('Kim','Ray'),('Mae','Ivy'),('Ray','Rex')]
        for i,(a,b) in enumerate(queries):
            base=109+7*i
            row(out,3,base,'adopted','Actual endpoint coordinates',r(a))
            row(out,3,base+1,'adopted','Actual endpoint coordinates',r(b))
            row(out,3,base+2,'adopted','Numeric x comparison implies linked endpoint ranks',r(a,'x')+r(b,'x'))
            row(out,3,base+3,'adopted','Numeric y comparison implies linked endpoint ranks',r(a,'y')+r(b,'y'))
            row(out,3,base+4,'adopted','Directional conclusion bound to current query subjects',rel(a,b))
            for n in [161+3*i,162+3*i]:row(out,3,n,'adopted','Repeated coordinate pair and numeric two-axis comparison',r(a)+r(b))
        row(out,3,183,'adopted','Complete definite CoT answer array',sum((rel(a,b) for a,b in queries),[]))
    else:
        assert branch==2
        generic=[0,2,3,4,5,6,7,8,10,11,12,13,14,15,16,18,19,20,21,22,23,24,25,26,27,29,30,31,32,34,35,36,38,47,50,62,63,64,66,67,77,79,82,87,88,91,93,95,96,97,98,99,100,102,112,119,126,133,140,147,154,161,162,170,172,173,174,175,176,177,179,180,181,182,183,185,201,203,204,205,206,208,209,211,212,213,214,215,216,217,218,219,220,221,223]
        for n in generic:row(out,3,n,'generic','Task constraint, query heading, prohibited alpha example or output deliberation')
        for numbers,axis,order in [(range(39,47),'x',X),(range(51,59),'y',Y)]:
            for n,name in zip(numbers,order):row(out,3,n,'adopted','Chosen ordinal position linked to selected order',r(name,axis))
        for n in [48,78,80,85]:row(out,3,n,'adopted','Full actual chosen x-order',pairs('x',X))
        for n in [60,84,86,90]:row(out,3,n,'adopted','Full actual chosen y-order',pairs('y',Y))
        row(out,3,89,'adopted','Reversed actual x-order exposes chosen world',pairs('x',X))
        row(out,3,59,'adopted','Actual x starts Dot; actual reversed x starts Ray,Rex',r('Dot','x')+r('Ray','x')+r('Rex','x'))
        row(out,3,81,'adopted','Chosen Ivy before Hal comparison',[dict(axis='x',before='Ivy',after='Hal')])
        names=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']
        for numbers in [range(68,76),range(103,111)]:
            for n,name in zip(numbers,names):row(out,3,n,'adopted','Full actual subject coordinates',r(name))
        queries=[('Rex','Hal'),('Ivy','Mae'),('Rex','Mae'),('Ray','Jay'),('Jay','Mae'),('Hal','Ray'),('Ray','Mae')]
        for i,(a,b) in enumerate(queries):
            base=113+7*i
            row(out,3,base,'adopted','Chosen endpoint coordinates',r(a))
            row(out,3,base+1,'adopted','Chosen endpoint coordinates',r(b))
            row(out,3,base+2,'adopted','Numeric x comparison expands linked ranks',r(a,'x')+r(b,'x'))
            row(out,3,base+3,'adopted','Numeric y comparison expands linked ranks',r(a,'y')+r(b,'y'))
            row(out,3,base+4,'adopted','Definite relation bound to query ID',rel(a,b))
            row(out,3,163+i,'adopted','Definite CoT JSON answer',rel(a,b))
            for n in [186+2*i,187+2*i]:row(out,3,n,'adopted','Repeated concrete coordinate reasoning',r(a)+r(b))
    return review(out,jid,'Entire173-segment init plus entire current CoT and public query read. One actual x Dot/Ivy/Hal/Jay/Mae/Kim/Rex/Ray and y Ray/Mae/Kim/Jay/Ivy/Hal/Dot/Rex arrangement; K empty. Remove chosen orders, ranks, coordinates, implicit query-bound labels, chosen-order reversal/transformation, and selected first/second-position comparisons. Prohibited alphabetic inventories and task-only constraints are generic; extensive acknowledgment and JSON formatting retained. No factual candidate used; no current/future response consulted.')


def qwen4():
    jid='qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_01__turn1';parentid=jid[:-1]+'0'
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());parent=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
    assert [s for s in j['segments'] if s['turn']<5]==parent['segments']
    a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
    row(out,5,0,'adopted','Recalls definite full chosen arrangement and positions',pairs('x',ORDER))
    for n in [2,13,15,19,23,27,31,35,39,43,53]:row(out,5,n,'generic','Bare recall, query identity, generic verification or formatting')
    for n,name in zip(range(4,12),ORDER):row(out,5,n,'adopted','Repeated definite ordinal positions',rank(name))
    queries=[('Kim','Jay'),('Hal','Ivy'),('Rex','Dot'),('Ivy','Mae'),('Kim','Dot'),('Jay','Mae'),('Kim','Ray')]
    for (a,b),n1,n2 in zip(queries,range(17,43,4),range(45,52)):
        for n in [n1,n2]:row(out,5,n,'adopted','Numeric selected endpoint positions expand all linked ranks',rank(a)+rank(b))
    return review(out,jid,'Complete new query/CoT and past public batch read; exact full parent CoT identity verified. Reapply historical K9 to all prior decisions. Keep seven old pure CoT JSON facts plus the genuinely conditional label definition; remove chosen world/ordinal/numeric records with extra facts. Current numeric answers all expose beyond-K rank information. Forbidden example and explicitly unselected alternatives retained. No current final response read.')


if __name__=='__main__':
    for fn in [lambda:qwen122(4),lambda:qwen122(2),qwen4]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
