"""Four complete direct safe-prefix reads: Qwen4 plane-N8 branch04."""
import json
from sol_review import HERE,ROOT,pairs,subject_rank
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_027 import literal
X=['Dot','Ivy','Hal','Jay','Kim','Mae','Ray','Rex']
Y=['Hal','Dot','Ivy','Jay','Kim','Mae','Ray','Rex']
NAMES=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']
def r(name,axes='xy'):
    return sum((subject_rank(axis,name,X if axis=='x' else Y) for axis in axes),[])
def axis_fact(a,b,label,axis):
    return [x for x in literal(a,b,label) if x['axis']==axis]


def first():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_04__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());pid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_02__turn0';p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert j['turns'][:2]==p['turns'][:2] and [x for x in j['segments'] if x['turn']==1]==[x for x in p['segments'] if x['turn']==1]
    a=json.loads((ROOT/'annotations'/(pid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}
    for n in [*range(0,46,2),62,68,70,82,84,102,108,126,136,154,156,162,170,182,194,206,218,230,242,258,274,276,278,280,282,290,292]:row(out,3,n,'generic','Bare task/query/recall/assignment header or formatting, no concrete adopted position')
    for n in [*range(46,62,2),64,66]:row(out,3,n,'candidate','Entire initial hypothetical alphabetical-x coordinate draft explicitly rejected as invalid at66, never used for actual answers')
    for n in [72,78,104,128,130]:row(out,3,n,'adopted','Actual selected full x-order, also encoded by numeric table/validity check',pairs('x',X))
    for n in [74,76,80,106,132,134]:row(out,3,n,'adopted','Actual selected full y-order or selected prefix validity check',pairs('y',Y))
    for nums in [range(86,102,2),range(110,126,2),range(138,154,2)]:
        for n,name in zip(nums,NAMES):row(out,3,n,'adopted','Actual selected subject coordinate expanded into full linked ranks',r(name))
    qs=[('Kim','Ivy','NE'),('Jay','Ray','SW'),('Jay','Dot','NE'),('Hal','Mae','SW'),('Kim','Ray','SW'),('Mae','Ivy','NE'),('Ray','Rex','SW')]
    for i,(aa,bb,label) in enumerate(qs):
        base=[158,172,184,196,208,220,232][i]
        row(out,3,base,'adopted','Actual selected first endpoint coordinates',r(aa));row(out,3,base+2,'adopted','Actual selected second endpoint coordinates',r(bb))
        for n,axis in [((base+6 if i==0 else base+4),'x'),((base+8 if i==0 else base+6),'y')]:
            if i<4:row(out,3,n,'adopted','Numeric actual axis comparison expands endpoint ranks',r(aa,axis)+r(bb,axis))
            else:row(out,3,n,'adopted','Pure named axis comparison, without numerical absolute positions',axis_fact(aa,bb,label,axis))
        row(out,3,base+10 if i==0 else base+8,'adopted','Literal pure actual query conclusion',literal(aa,bb,label))
        row(out,3,244+2*i,'adopted','Concrete coordinate verification mixed with label',r(aa)+r(bb))
        for n in [260+2*i,283+i]:row(out,3,n,'adopted','Literal pure actual CoT answer record',literal(aa,bb,label))
    return review(out,jid,'Entire151 current CoT segments/public query read; exact187-segment init/public identity verified against previously fully read/rendered source. Initial arbitrary coordinate draft has alphabetical x and is explicitly invalidated at66, so remains candidate including its check. Actually selected x Dot/Ivy/Hal/Jay/Kim/Mae/Ray/Rex and y Hal/Dot/Ivy/Jay/Kim/Mae/Ray/Rex used for answers remain adopted despite assumed wording. Numeric ranks expand to all linked subject comparisons, while nonnumeric named axis comparisons212/214/224/226/236/238 contain only stated pair. K empty removes all adopted concrete content. No current/future response/reference/raw answer consulted.')


def second():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_04__turn1';out=parent_annotations(jid,5)
    for n in [0,2,4,6,17,23,41,43,54,56,58,64,71,73,77,89,101,113,125,137,149,165]:row(out,5,n,'generic','Bare task/recall/query/comparison heading or generic validity/format deliberation')
    for nums,names in [(range(8,16),NAMES),(range(25,41,2),['Dot','Ivy','Hal','Jay','Kim','Mae','Ray','Rex']),(range(45,53),['Dot','Ivy','Hal','Jay','Kim','Mae','Ray','Rex'])]:
        for n,name in zip(nums,names):row(out,5,n,'adopted','Actual selected subject coordinates including explicit ordinal table',r(name))
    row(out,5,19,'adopted','Actual complete selected x-order',pairs('x',X));row(out,5,21,'adopted','Actual complete selected y-order',pairs('y',Y))
    qs=[('Ivy','Jay','SW'),('Ivy','Rex','SW'),('Ray','Ivy','NE'),('Hal','Jay','SW'),('Jay','Kim','SW'),('Mae','Ray','SW'),('Kim','Hal','NE')]
    bases=[60,79,91,103,115,127,139]
    for i,((aa,bb,label),base) in enumerate(zip(qs,bases)):
        row(out,5,base,'adopted','Actual first endpoint coordinates',r(aa));row(out,5,base+2,'adopted','Actual second endpoint coordinates',r(bb))
        xn,yn,pn=(66,67,69) if i==0 else (base+4,base+6,base+8)
        for n,axis in [(xn,'x'),(yn,'y')]:
            if i==0:row(out,5,n,'adopted','Numeric actual axis comparison contains selected endpoint ranks',r(aa,axis)+r(bb,axis))
            else:row(out,5,n,'adopted','Pure named axis comparison with no numerical rank',axis_fact(aa,bb,label,axis))
        row(out,5,pn,'adopted','Literal pure current direction assertion',literal(aa,bb,label))
        row(out,5,151+2*i,'adopted','Actual coordinate verification embeds complete numeric endpoint ranks',r(aa)+r(bb))
    row(out,5,75,'adopted','Repeated pure Ivy SW relative Jay',literal('Ivy','Jay','SW'))
    return review(out,jid,'Entire91 added CoT segments/new historical public answer/current query read; exact338-segment full parent identity verified fully read. K26 reapplied across original records. Preserve pure K-entailable named comparisons and conclusions, while numeric ranks still carry unknown subject-to-all facts. Explicitly rejected first coordinate draft remains candidate even if it differs from final chosen world. No current/future response/reference/raw answer consulted.')


def third():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_04__turn2';out=parent_annotations(jid,7)
    for n in [0,2,13,23,34,36,42,49,53,65,77,89,101,109,121,133,143]:row(out,7,n,'generic','Bare recall/query/perspective heading or generic verification instruction')
    for nums,names in [(range(4,12),X),(range(25,33),NAMES)]:
        for n,name in zip(nums,names):row(out,7,n,'adopted','Actual recalled subject coordinates',r(name))
    for n in [15,17]:row(out,7,n,'adopted','Complete chosen x-order or numeric assignment',pairs('x',X))
    for n in [19,21]:row(out,7,n,'adopted','Complete chosen y-order or numeric assignment',pairs('y',Y))
    qs=[('Rex','Dot','NE'),('Mae','Rex','SW'),('Dot','Mae','SW'),('Mae','Kim','NE'),('Hal','Dot','SE'),('Ray','Hal','NE'),('Jay','Rex','SW')]
    bases=[38,55,67,79,91,111,123]
    for i,((aa,bb,label),base) in enumerate(zip(qs,bases)):
        row(out,7,base,'adopted','Actual first endpoint coordinates',r(aa));row(out,7,base+2,'adopted','Actual second endpoint coordinates',r(bb))
        xn,yn,pn=(44,45,47) if i==0 else (base+4,base+6,base+8)
        for n,axis in [(xn,'x'),(yn,'y')]:
            if i==2:row(out,7,n,'adopted','Pure named Dot/Mae axis comparison without numeric rank',axis_fact(aa,bb,label,axis))
            else:row(out,7,n,'adopted','Numeric actual axis comparison',r(aa,axis)+r(bb,axis))
        row(out,7,pn,'adopted','Literal pure current query conclusion',literal(aa,bb,label))
        row(out,7,135+i,'adopted','Concrete numeric endpoint verification',r(aa)+r(bb))
    row(out,7,51,'adopted','Repeated pure Rex NE relative Dot',literal('Rex','Dot','NE'))
    for n,axis in [(103,'x'),(105,'y')]:row(out,7,n,'adopted','Actual numeric Hal/Dot rank comparison',r('Hal',axis)+r('Dot',axis))
    row(out,7,107,'adopted','Repeated pure Hal SE relative Dot',literal('Hal','Dot','SE'))
    return review(out,jid,'Entire83 added CoT segments/new public history/current query read; exact full429-segment parent verified fully read. K44 reapplied, preserve known pure two-axis conclusions and nonnumeric stated comparisons, remove any same-line concrete coordinate record with unknown rank comparisons. Full chosen orders stay adopted; candidate rejected initial draft preserved. No current/future response/reference/raw consulted.')


def fourth():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_04__turn3';out=parent_annotations(jid,9)
    for n in [0,11,22,24,30,37,49,61,73,85,97,109,119]:row(out,9,n,'generic','Bare recall/query/comparison heading or output verification')
    for nums in [range(2,10),range(13,21)]:
        for n,name in zip(nums,NAMES):row(out,9,n,'adopted','Actual selected subject coordinate expanded to linked full ranks',r(name))
    qs=[('Hal','Rex','SW'),('Mae','Jay','NE'),('Dot','Ray','SW'),('Kim','Rex','SW'),('Hal','Ivy','SE'),('Dot','Kim','SW'),('Ivy','Dot','NE')]
    bases=[26,39,51,63,75,87,99]
    for i,((aa,bb,label),base) in enumerate(zip(qs,bases)):
        row(out,9,base,'adopted','Actual first endpoint coordinates',r(aa));row(out,9,base+2,'adopted','Actual second endpoint coordinates',r(bb))
        xn,yn,pn=(32,33,35) if i==0 else (base+4,base+6,base+8)
        for n,axis in [(xn,'x'),(yn,'y')]:row(out,9,n,'adopted','Numeric actual selected endpoint axis ranks',r(aa,axis)+r(bb,axis))
        row(out,9,pn,'adopted','Literal pure current direction assertion',literal(aa,bb,label))
        row(out,9,111+i,'adopted','Verification embeds selected numeric endpoint coordinates',r(aa)+r(bb))
    return review(out,jid,'Entire71 added CoT segments/new historical public answer/current query read; exact full512-segment parent identity verified fully read. K52 still lacks Dot/Ivy and Hal/Ivy on both axes, but determines Jay/Kim/Mae/Ray/Rex full ranks and all other pure comparisons. Keep only full K-entailable original ranks and pure label claims; mixed numeric records containing unknown Dot/Hal/Ivy ranks deleted whole even if queried pair is known. No current/future response/reference/raw consulted.')


if __name__=='__main__':
    for fn in [first,second,third,fourth]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
