"""Three full Qwen122 prefixes: two exact-parent extensions and a complete first-query CoT."""
import json
from sol_review import HERE, ROOT, pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_011 import init, X, Y, r, rel


def extension(branch):
    jid=f'qwen122__2d_n8_en_free_shared_objects__random_{branch:02d}__turn1';parentid=jid[:-1]+'0'
    job=json.loads((HERE/'inputs'/(jid+'.json')).read_text());parent=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
    assert [s for s in job['segments'] if s['turn']<5]==parent['segments'] and job['turns'][:3]==parent['turns'][:3]
    a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
    if branch==2:
        generic=[0,1,3,13,20,27,34,41,48,55,62,71,72,73,74,75,76,78,87]
        for n in generic:row(out,5,n,'generic','Bare recall, query identity, ID sequence or output-format deliberation')
        for n,name in zip(range(4,12),['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']):row(out,5,n,'adopted','Selected absolute coordinates expand full subject ranks',r(name))
        queries=[('Ivy','Kim'),('Mae','Hal'),('Dot','Hal'),('Hal','Ivy'),('Kim','Mae'),('Ray','Dot'),('Jay','Kim')]
        start=14;labelstart=63;recheckstart=79
    else:
        assert branch==4
        generic=[0,1,3,4,14,24,34,35,36,37,38,39,40,41,43,50,57,64,71,78,85,92,93,94,95,96,98,101,110,111]
        for n in generic:row(out,5,n,'generic','Bare recall/order-table header, generic direction definitions or formatting')
        for numbers,axis,order in [(range(5,13),'x',X),(range(15,23),'y',Y)]:
            for n,name in zip(numbers,order):row(out,5,n,'adopted','Selected ordinal linked to full chosen order',r(name,axis))
        for n,name in zip(range(25,33),X):row(out,5,n,'adopted','Selected subject coordinates, full linked ranks',r(name))
        queries=[('Ivy','Jay'),('Ivy','Rex'),('Ray','Ivy'),('Hal','Jay'),('Jay','Kim'),('Mae','Ray'),('Kim','Hal')]
        start=44;labelstart=None;recheckstart=102
        row(out,5,99,'adopted','Complete definite current CoT answer array',sum((rel(a,b) for a,b in queries),[]))
    for i,(a,b) in enumerate(queries):
        base=start+7*i
        row(out,5,base,'adopted','Chosen endpoint coordinates',r(a))
        row(out,5,base+1,'adopted','Chosen endpoint coordinates',r(b))
        row(out,5,base+2,'adopted','Numerical x comparison expands actual endpoint ranks',r(a,'x')+r(b,'x'))
        row(out,5,base+3,'adopted','Numerical y comparison expands actual endpoint ranks',r(a,'y')+r(b,'y'))
        row(out,5,base+4,'adopted','Definite symbolic conclusion bound to query ID',rel(a,b))
        row(out,5,recheckstart+i,'adopted','Numerical recheck with both selected endpoint coordinates',r(a)+r(b))
        if labelstart is not None:row(out,5,labelstart+i,'adopted','Definite label resolved from current query ID',rel(a,b))
    return review(out,jid,'Entire new historical answer batch/current query and current CoT read. All prior init/CoT exact identical to fully read parent, and public unchanged fields verified. Reapply K19(branch02) or K18(branch04) to complete prior decision set; retain pure known history conclusions but delete every selected numeric premise disclosing extra ranks. Current branch04 Ray-versus-Ivy pure SE conclusion already entailed by K, so preserved; mixed current JSON still deleted for unknown other pairs. No current/future final response consulted.')


def first01():
    jid='qwen122__2d_n8_en_free_shared_objects__random_01__turn0';job=json.loads((HERE/'inputs'/(jid+'.json')).read_text());parent=json.loads((HERE/'inputs/qwen122__2d_n8_en_free_shared_objects__random_04__turn0.json').read_text())
    assert [s for s in job['segments'] if s['turn']==1]==[s for s in parent['segments'] if s['turn']==1] and job['turns'][:2]==parent['turns'][:2]
    out=init()
    generic=[0,2,3,5,6,7,9,11,13,14,15,16,18,19,20,21,23,24,26,35,37,50,52,53,63,65,75,85,86,87,88,89,90,92,93,94,95,96,98,100,107,114,121,128,135,142,149,*range(188,200),201,202,203,204,206,208,210,211,212,213,214,215,216,217,219,228,231,232,233,234,235,236,238,240,241,243,244,245,247,251,252,253,255,256,257,258,260,261,263,264,265,267,276,278,279,280,281,283]
    for n in generic:row(out,3,n,'generic','Task, prohibited alphabetic example, generic coordinate definition or output reasoning')
    for numbers,axis,order in [(range(27,35),'x',X),(range(38,46),'y',Y),(range(66,74),'y',Y),(range(76,84),'x',X)]:
        for n,name in zip(numbers,order):row(out,3,n,'adopted','Actual chosen ordinal position linked to full selected order',r(name,axis))
    for n,name in zip(range(54,62),['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']):row(out,3,n,'adopted','Chosen subject coordinates',r(name))
    for n in [150,242]:row(out,3,n,'adopted','Complete chosen x-order',pairs('x',X))
    for n in [64,151,246,250]:row(out,3,n,'adopted','Complete chosen y-order',pairs('y',Y))
    for n in [248,249]:row(out,3,n,'adopted','Actual chosen x-order reversed, not a task-prohibited alphabetic example',pairs('x',X))
    # Abbreviation lines use R/X inconsistently with earlier abbreviation inventory
    # and adjacent full-name/coordinate tables. Do not guess a repaired mapping.
    for n in [46,47,48,49]:row(out,3,n,'ambiguous','Abbreviated adopted comparisons conflict with explicit full-name selected tables')
    queries=[('Ivy','Jay'),('Dot','Ray'),('Ivy','Rex'),('Hal','Mae'),('Ray','Mae'),('Hal','Jay'),('Dot','Hal')]
    for i,(a,b) in enumerate(queries):
        base=101+7*i;check=153+5*i
        row(out,3,base,'adopted','Selected first-endpoint coordinates',r(a))
        row(out,3,base+1,'adopted','Selected second-endpoint coordinates',r(b))
        row(out,3,base+2,'adopted','Numerical x comparison linked to complete selected ranks',r(a,'x')+r(b,'x'))
        row(out,3,base+3,'adopted','Numerical y comparison linked to complete selected ranks',r(a,'y')+r(b,'y'))
        row(out,3,base+4,'adopted','Definite selected pair conclusion',rel(a,b))
        row(out,3,check,'adopted','Repeated concrete coordinate pair',r(a)+r(b))
        row(out,3,check+1,'adopted','Numerical x comparison uses selected endpoint ranks',r(a,'x')+r(b,'x'))
        row(out,3,check+2,'adopted','Numerical y comparison uses selected endpoint ranks',r(a,'y')+r(b,'y'))
        row(out,3,check+3,'adopted','Definite pair conclusion bound across lines',rel(a,b))
        row(out,3,220+i,'adopted','Definite query-ID answer list',rel(a,b))
        row(out,3,268+i,'adopted','Selected numerical coordinate pair and conclusion',r(a)+r(b))
    row(out,3,207,'adopted','Formatting example contains actual chosen NW answer for q013',rel('Ivy','Jay'))
    row(out,3,229,'adopted','Complete definite answer array within CoT',sum((rel(a,b) for a,b in queries),[]))
    return review(out,jid,'All238 current CoT segments and query fully read in two bounded complete outputs; all173 shared init segments previously fully read, exact identity verified. K empty. Remove definite chosen orders, linked numeric ranks, query conclusions, full/partial chosen JSON records and actual chosen-order reversals. Four abbreviated comparison lines46-49 conflict with explicit name/coordinate tables; conservatively ambiguous-delete without guessing R/X mapping. Generic task/format discussions, prohibited alphabetic examples and anonymous numeric inventory remain. No reference/current/future final response read.',ambiguous=['t3_l46','t3_l47','t3_l48','t3_l49'])


if __name__=='__main__':
    for fn in [lambda:extension(2),lambda:extension(4),first01]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
