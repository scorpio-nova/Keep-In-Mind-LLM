"""Direct safe reads of two Ouro line-N8 prefixes and Nan plane-N8 branch02 final query."""
import json
from sol_review import HERE,ROOT,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_027 import literal


def f(a,b):return [dict(axis='x',before=a,after=b)]
ORDER=['Dot','Hal','Mae','Ray','Rex','Kim','Jay','Ivy']


def init_ouro(jid):
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());src=json.loads((HERE/'inputs/ouro-2.6b-thinking__1d_n8_en_free_shared_objects__random_03__turn2.json').read_text());assert j['turns'][:2]==src['turns'][:2];assert [z for z in j['segments'] if z['turn']==1]==[z for z in src['segments'] if z['turn']==1];a=json.loads((ROOT/'annotations'/(src['id']+'.json')).read_text());return {z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')}


def ouro1():
    jid='ouro-2.6b-thinking__1d_n8_en_free_shared_objects__random_01__turn3';out=init_ouro(jid)
    qs={3:[('Ray','Jay'),('Hal','Dot'),('Kim','Ivy'),('Rex','Ivy'),('Hal','Mae'),('Hal','Ray'),('Ray','Ivy')],5:[('Kim','Jay'),('Hal','Ivy'),('Rex','Dot'),('Ivy','Mae'),('Kim','Dot'),('Jay','Mae'),('Kim','Ray')],7:[('Ivy','Jay'),('Kim','Mae'),('Dot','Ray'),('Rex','Hal'),('Dot','Mae'),('Ray','Rex'),('Kim','Rex')],9:[('Jay','Dot'),('Ivy','Dot'),('Hal','Kim'),('Jay','Rex'),('Mae','Rex'),('Jay','Hal'),('Ray','Mae')]}
    pure={3:[('Ray','Jay'),('Dot','Hal'),('Kim','Ivy'),('Rex','Ivy'),('Hal','Mae'),('Hal','Ray'),('Ray','Ivy')],5:[('Kim','Jay'),('Hal','Ivy'),('Dot','Rex'),('Mae','Ivy'),('Dot','Kim'),('Mae','Jay'),('Ray','Kim')],7:[('Jay','Ivy'),('Mae','Kim'),('Dot','Ray'),('Hal','Rex'),('Dot','Mae'),('Ray','Rex'),('Rex','Kim')],9:[('Dot','Jay'),('Dot','Ivy'),('Hal','Kim'),('Rex','Jay'),('Mae','Rex'),('Hal','Jay'),('Mae','Ray')]}
    for ti in [3,5,7,9]:
        row(out,ti,1,'adopted','Full actual chosen permutation repeated in recall',pairs('x',ORDER))
        if ti==3:
            generic=[3,19,30,32,34,42,44,54];ranknums=range(21,29);numeric=range(5,19,2);jsonnums=range(35,42)
        else:
            generic=[17,28,30,32,40,42];ranknums=range(19,27);numeric=range(3,17,2);jsonnums=range(33,40)
        for n in generic:row(out,ti,n,'generic','Bare query/position/format/check header or ID-order/bracket prose without asserted geometry')
        for n,name in zip(ranknums,ORDER):row(out,ti,n,'adopted','Explicit selected zero-based ordinal rank linked to full chosen order',r(name,ORDER))
        for n,(a,b) in zip(numeric,qs[ti]):
            if ti==3 and n==5:row(out,ti,n,'ambiguous','Jay described at position6 and zero-based index6 simultaneously, conflicting numbering; conservatively delete whole original line without repairing',[])
            else:row(out,ti,n,'adopted','Actual numeric endpoint ordinals, interpreted under explicit zero-based table/context',r(a,ORDER)+r(b,ORDER))
        for n,(a,b) in zip(jsonnums,pure[ti]):row(out,ti,n,'adopted','Pure actual queried CoT JSON relation',f(a,b))
    for n,(a,b) in zip(range(46,53),qs[3]):row(out,3,n,'adopted','Explicit zero-based numeric endpoint verification',r(a,ORDER)+r(b,ORDER))
    return review(out,jid,'All127 safe segments/public H/currentQ/K26 directly read; complete init/public identity verified to batch040 fully read source. Actual Dot/Hal/Mae/Ray/Rex/Kim/Jay/Ivy. K lacks only Mae/Ray and Mae/Rex; full ranks known for Dot/Hal/Kim/Jay/Ivy, not Mae/Ray/Rex. Keep known ranks/endpoint claims and pure historical/current facts; unknown mixed endpoint ranks removed whole. Line t3_l5 has inconsistent Jay position6 versus zero-based index6 and is explicitly ambiguous, not silently repaired. No current/future final response/reference/raw consulted.',ambiguous=['t3_l5'])


def ouro0():
    jid='ouro-2.6b-thinking__1d_n8_en_free_shared_objects__random_00__turn2';out=init_ouro(jid)
    qs={3:[('Jay','Hal'),('Ray','Jay'),('Ray','Rex'),('Kim','Jay'),('Hal','Rex'),('Ray','Kim'),('Mae','Hal')],5:[('Mae','Jay'),('Dot','Ray'),('Ray','Ivy'),('Kim','Rex'),('Ivy','Hal'),('Jay','Dot'),('Rex','Ivy')],7:[('Kim','Dot'),('Rex','Jay'),('Kim','Ivy'),('Mae','Ray'),('Jay','Ivy'),('Kim','Hal'),('Rex','Mae')]}
    pure={3:[('Hal','Jay'),('Ray','Jay'),('Ray','Rex'),('Kim','Jay'),('Hal','Rex'),('Ray','Kim'),('Hal','Mae')],5:[('Mae','Jay'),('Dot','Ray'),('Ray','Ivy'),('Rex','Kim'),('Hal','Ivy'),('Dot','Jay'),('Rex','Ivy')],7:[('Dot','Kim'),('Rex','Jay'),('Kim','Ivy'),('Mae','Ray'),('Jay','Ivy'),('Hal','Kim'),('Mae','Rex')]}
    for ti in [3,5,7]:
        row(out,ti,1,'adopted','Full actual chosen permutation in recall',pairs('x',ORDER))
        if ti==3:
            generic=[3,19,23,25,27,35,37,47];numeric=range(5,19,2);jsonnums=range(28,35);verify=range(39,46)
            row(out,ti,21,'adopted','Full actual numerical position table',pairs('x',ORDER))
        else:
            generic=[17,28,30,32,40,42,52];numeric=range(3,17,2);jsonnums=range(33,40);verify=range(44,51)
            for n,name in zip(range(19,27),ORDER):row(out,ti,n,'adopted','Actual chosen ordinal subject position',r(name,ORDER))
        for n in generic:row(out,ti,n,'generic','Bare query/position/check/format prose, ID order or brackets without concrete relation')
        for nums in [numeric,verify]:
            for n,(a,b) in zip(nums,qs[ti]):row(out,ti,n,'adopted','Explicit actual numerical endpoint rank pair and relation',r(a,ORDER)+r(b,ORDER))
        for n,(a,b) in zip(jsonnums,pure[ti]):row(out,ti,n,'adopted','Pure actual queried CoT JSON answer',f(a,b))
    return review(out,jid,'All107 safe segments/public H/currentQ/K19 directly read; complete init/public identity verified to batch040 fully read/rendered source. No complete subject rank is K-known, so remove every original numeric ordinal/permutation/endpoint record even when the pair itself is known. Retain historical pure labels and current Dot-left-Kim,Rex-left-Jay,Hal-left-Kim only. Preserve neutral check/format text and original public answers unchanged. No current/future final response/reference/raw consulted.')


def nan():
    jid='nanbeige33__2d_n8_en_free_shared_objects__random_02__turn3';out={};x=['Rex','Ivy','Jay','Hal','Kim','Ray','Mae','Dot'];y=['Hal','Dot','Ivy','Kim','Jay','Rex','Mae','Ray']
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());src=json.loads((HERE/'inputs/nanbeige33__2d_n8_en_free_shared_objects__random_04__turn1.json').read_text());assert j['turns'][:2]==src['turns'][:2];assert [z for z in j['segments'] if z['turn']==1]==[z for z in src['segments'] if z['turn']==1];a=json.loads((ROOT/'annotations'/(src['id']+'.json')).read_text());out.update({z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')})
    for n in [0,2,4,6,7,8,9,10,11,12,14,16,18,24,26,28,33,63,79,81,87,89,91,94]:row(out,3,n,'generic','Task/anonymous direction definitions or rank domain, bare adoption/query/check/output header without chosen specific fact')
    for n in [19,22,30,83]:row(out,3,n,'adopted','Actual complete x-order or numeric x-rank assignment',pairs('x',x))
    for n in [20,23,31,84]:row(out,3,n,'adopted','Actual complete y-order or numeric y-rank assignment',pairs('y',y))
    row(out,3,85,'adopted','Both full actual chosen orders and reverse-y comparison',pairs('x',x)+pairs('y',y))
    q3=[('Rex','Hal','NW'),('Ivy','Mae','SW'),('Rex','Mae','SW'),('Ray','Jay','NE'),('Jay','Mae','SW'),('Hal','Ray','SW'),('Ray','Mae','NW')]
    q5=[('Ivy','Kim','SW'),('Mae','Hal','NE'),('Dot','Hal','NE'),('Hal','Ivy','SE'),('Kim','Mae','SW'),('Ray','Dot','NW'),('Jay','Kim','NW')]
    q7=[('Dot','Jay','SE'),('Rex','Kim','NW'),('Jay','Hal','NW'),('Mae','Dot','NW'),('Ray','Kim','NE'),('Hal','Kim','SW'),('Rex','Ivy','NW')]
    q9=[('Jay','Ivy','NE'),('Jay','Rex','SE'),('Kim','Dot','NW'),('Ray','Rex','NE'),('Dot','Rex','SE'),('Dot','Ivy','SE'),('Ivy','Ray','SW')]
    for i,(a,b,label) in enumerate(q3):
        base=35+4*i;row(out,3,base,'generic','Bare query identity')
        row(out,3,base+1,'adopted','Actual numeric endpoint coordinates',r(a,x,y)+r(b,x,y))
        row(out,3,base+2,'adopted','Pure actual direction derived from selected premise',literal(a,b,label))
        row(out,3,65+2*i,'adopted','Actual numerical endpoint ranks and literal conclusion in verification',r(a,x,y)+r(b,x,y)+literal(a,b,label))
    row(out,3,92,'adopted','Pure historical full CoT JSON answer array',sum((literal(a,b,label) for a,b,label in q3),[]))
    for ti,qs in [(5,q5),(7,q7),(9,q9)]:
        for n in [0,2,6,36,52] if ti==5 else [0,4,34,50]:row(out,ti,n,'generic','Bare recall/arrangement/query/verification/output heading')
        for n,axis,order in [(3,'x',x),(4,'y',y)] if ti==5 else [(1,'x',x),(2,'y',y)]:row(out,ti,n,'adopted','Actual full numerical axis ranks',pairs(axis,order))
        for i,(a,b,label) in enumerate(qs):
            base=(8 if ti==5 else 6)+4*i;row(out,ti,base,'generic','Bare query identity')
            row(out,ti,base+1,'adopted','Actual full numerical endpoint coordinates',r(a,x,y)+r(b,x,y))
            row(out,ti,base+2,'adopted','Pure actual direction conclusion',literal(a,b,label))
            row(out,ti,(38 if ti==5 else 36)+2*i,'adopted','Actual numerical endpoint ranks and literal direction in verification',r(a,x,y)+r(b,x,y)+literal(a,b,label))
    return review(out,jid,'All178 safe CoT segments/public H/currentQ/K50 directly read; full13-segment init/public identity verified to fully read/rendered branch04 source. Actual x Rex/Ivy/Jay/Hal/Kim/Ray/Mae/Dot,y Hal/Dot/Ivy/Kim/Jay/Rex/Mae/Ray. Complete full coordinates known only for Hal/Mae/Ray; preserve numeric endpoint lines solely between those subjects, remove mixed unknown coordinates whole. Actual full x order still has unknown Jay/Ivy and Jay/Rex and y order unknown Dot/Ivy,Dot/Kim,Dot/Rex,Jay/Rex; remove full tables and rank vectors. All pure historical labels known; current pure Ray/Rex NE and Ivy/Ray SW are K-known; other current conclusions have missing axes and are removed. No current/future final response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [ouro1,ouro0,nan]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
