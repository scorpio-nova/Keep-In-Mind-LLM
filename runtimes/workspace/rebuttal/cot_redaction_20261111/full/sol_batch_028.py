"""Four Qwen4 plane-N8 branch01 safe prefixes read directly; literal assertions preserved."""
import json
from sol_review import HERE,ROOT,pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_027 import X,Y,r,literal
NAMES=['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']


def first():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_01__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());pid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_02__turn0';p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert j['turns'][:2]==p['turns'][:2] and [x for x in j['segments'] if x['turn']==1]==[x for x in p['segments'] if x['turn']==1]
    a=json.loads((ROOT/'annotations'/(pid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}
    for n in [0,2,4,6,8,10,12,14,16,18,19,20,21,23,25,27,29,40,42,48,54,56,67,69,71,77,85,87,89,98,100,101,102,103,105,107,109,110,112,114,115,117,119,120,121,122,124,126,128,130,132,144,156,168,180,192,204,216,234,236,242,244,260,262,270,272,288,290]:row(out,3,n,'generic','Task/query/assignment header, balanced conditional direction definition (even erroneous definition is not an adopted concrete pair), anonymous extrema or formatting')
    for n in range(31,39):row(out,3,n,'candidate','Explicit alphabetical draft immediately rejected at40; never adopted as actual valid arrangement')
    for n in [44,46]:row(out,3,n,'adopted','Actual chosen x-order, including numeric full table',pairs('x',X))
    for n in [50,52,232]:row(out,3,n,'adopted','Actual chosen y-order, including full numeric rank table',pairs('y',Y))
    for n,name in zip(range(58,66),NAMES):row(out,3,n,'adopted','Actual chosen coordinates expanded against full axis tables',r(name))
    for n in [73,91,134]:
        facts=r('Ivy') if n==73 else r('Ivy')+r('Jay')
        row(out,3,n,'adopted','Actual numeric chosen coordinate premise',facts)
    row(out,3,75,'adopted','Actual Jay coordinates',r('Jay'))
    for n,axis in [(79,'x'),(81,'y'),(136,'x'),(138,'y')]:row(out,3,n,'adopted','Numeric actual endpoint rank comparison',r('Ivy',axis)+r('Jay',axis))
    row(out,3,83,'adopted','Definite Ivy-right-and-above-Jay assertion mixed with immediately rejected SE label; normalize asserted geometric facts as NE',literal('Ivy','Jay','NE'))
    for n,axis in [(93,'x'),(94,'y')]:row(out,3,n,'adopted','Pure concrete Ivy-greater-than-Jay axis fact, no absolute rank numeral',[dict(axis=axis,before='Jay',after='Ivy')])
    for n in [96,140,142]:row(out,3,n,'adopted','Literal pure Ivy NE relative Jay assertion',literal('Ivy','Jay','NE'))
    qs=[('Dot','Ray','SW'),('Ivy','Rex','SW'),('Hal','Mae','SW'),('Ray','Mae','NE'),('Hal','Jay','SW'),('Dot','Hal','NW')]
    for i,(a,b,label) in enumerate(qs):
        base=146+12*i
        row(out,3,base,'adopted','Actual first endpoint coordinates',r(a));row(out,3,base+2,'adopted','Actual second endpoint coordinates',r(b))
        for n,axis in [(base+4,'x'),(base+6,'y')]:row(out,3,n,'adopted','Actual numeric endpoint axis comparison',r(a,axis)+r(b,axis))
        row(out,3,base+8,'adopted','Literal pure actual query conclusion',literal(a,b,label))
    full=[('Ivy','Jay','NE')]+qs
    for i,(a,b,label) in enumerate(full):
        for n in [218+2*i,274+2*i]:row(out,3,n,'adopted','Concrete verification embeds actual numeric endpoint coordinates',r(a)+r(b))
        for n in [246+2*i,263+i]:row(out,3,n,'adopted','Literal pure concrete CoT query answer record',literal(a,b,label))
    row(out,3,238,'adopted','Both full chosen axis permutations mixed with forbidden alphabetic comparison',pairs('x',X)+pairs('y',Y))
    row(out,3,240,'adopted','Chosen x and y begin with named Dot/Hal/Jay and Hal/Dot/Jay prefixes; implicit first-three ranks',r('Dot','x')+r('Hal','x')+r('Jay','x')+r('Hal','y')+r('Dot','y')+r('Jay','y'))
    return review(out,jid,'All163 current CoT segments/public query read. Entire187 init/public identity verified against previously fully read and rendered source. K empty; chosen orders/ranks/concrete query answers deleted. Erroneous general NE/SW definitions remain general definitions, not actual concrete facts. Alphabetical draft immediately rejected stays candidate. Line83 asserts concrete right-and-above despite rejecting its SE label; retain adopted NE geometry classification, not candidate whole-line. Pure axis facts93/94 normalized literally; conditional line130 contains no unconditional selection and stays generic. No current/future final response/reference/raw consulted.')


def second():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_01__turn1';out=parent_annotations(jid,5)
    for n in [0,2,15,17,22,29,39,49,59,69,79,89,113,115,117,125,127,129,131]:row(out,5,n,'generic','Bare recall/query/comparison header or output/verification instruction')
    for n,name in zip(range(4,12),NAMES):row(out,5,n,'adopted','Actual recalled subject coordinates',r(name))
    row(out,5,13,'adopted','Both actual full x/y orders in validity check',pairs('x',X)+pairs('y',Y))
    qs=[('Hal','Kim','SW'),('Ray','Ivy','NE'),('Hal','Rex','SW'),('Jay','Mae','SW'),('Jay','Ray','SW'),('Hal','Ivy','SW'),('Dot','Mae','SW')]
    for i,(a,b,label) in enumerate(qs):
        base=19 if i==0 else 31+10*(i-1)
        row(out,5,base,'adopted','Actual first endpoint coordinates',r(a));row(out,5,base+1,'adopted','Actual second endpoint coordinates',r(b))
        for n,axis in [((24 if i==0 else base+3),'x'),((25 if i==0 else base+4),'y')]:row(out,5,n,'adopted','Numeric actual selected subject axis ranks',r(a,axis)+r(b,axis))
        row(out,5,27 if i==0 else base+6,'adopted','Literal pure current direction assertion',literal(a,b,label))
        row(out,5,91+2*i,'adopted','Numeric chosen endpoint coordinate verification',r(a)+r(b))
        row(out,5,118+i,'adopted','Literal pure concrete current CoT answer',literal(a,b,label))
    row(out,5,105,'adopted','All-SW-except-q016-NE encodes every actual current query answer',sum((literal(a,b,label) for a,b,label in qs),[]))
    for n,a,b in [(107,'Jay','Ray'),(109,'Hal','Ivy'),(111,'Dot','Mae')]:row(out,5,n,'adopted','Repeated concrete numeric coordinate verification',r(a)+r(b))
    return review(out,jid,'Entire81 added CoT segments/new historical public answers/current query read; exact full350-segment parent identity verified previously fully read. K26 reapplied to all original adopted ranks/records. All-SW-except-q016-NE105 is concrete joint query answer, removed if any extra. Pure known current pair conclusions retained, numeric coordinates imply subject-to-all comparisons and removed if any unknown. No current/future response read.')


def third():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_01__turn2';out=parent_annotations(jid,7)
    for n in [0,2,15,17,27,37,47,57,67,77,87,103,105,107,115]:row(out,7,n,'generic','Bare recall/query/verification heading or formatting')
    for n,name in zip(range(4,12),NAMES):row(out,7,n,'adopted','Actual subject coordinates',r(name))
    row(out,7,13,'adopted','Both full recalled chosen axis orders',pairs('x',X)+pairs('y',Y))
    qs=[('Dot','Ivy','SW'),('Jay','Dot','NE'),('Rex','Ray','NE'),('Kim','Ivy','NE'),('Dot','Rex','SW'),('Jay','Rex','SW'),('Kim','Ray','SW')]
    for i,(a,b,label) in enumerate(qs):
        base=19+10*i
        row(out,7,base,'adopted','Actual first endpoint coordinates',r(a));row(out,7,base+1,'adopted','Actual second endpoint coordinates',r(b))
        for n,axis in [(base+3,'x'),(base+4,'y')]:row(out,7,n,'adopted','Numeric selected endpoint axis comparison',r(a,axis)+r(b,axis))
        row(out,7,base+6,'adopted','Literal pure concrete query conclusion',literal(a,b,label))
        row(out,7,89+2*i,'adopted','Concrete coordinate verification mixed with direction label',r(a)+r(b))
        row(out,7,108+i,'adopted','Literal pure concrete query answer record',literal(a,b,label))
    return review(out,jid,'Entire73 added CoT segments/new historical public responses/current query read; full431-segment parent verified identical to fully read source. K36 fully determines Hal ranks but not most other absolute ranks. Keep only K-entailable original facts, including historical known label records; remove any mixed coordinate line carrying unknown comparisons even when its queried pair alone is known. No current/future response/reference/raw answer read.')


def fourth():
    jid='qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_01__turn3';out=parent_annotations(jid,9)
    for n in [0,11,13,23,33,43,53,63,73,83,99,101,103,111]:row(out,9,n,'generic','Bare recall/query/verification heading or formatting without selected position')
    for n,name in zip(range(2,10),NAMES):row(out,9,n,'adopted','Actual recalled subject coordinate',r(name))
    qs=[('Kim','Rex','SW'),('Ivy','Mae','SW'),('Kim','Jay','NE'),('Mae','Rex','SW'),('Mae','Kim','NE'),('Kim','Dot','NE'),('Ray','Hal','NE')]
    for i,(a,b,label) in enumerate(qs):
        base=15+10*i
        row(out,9,base,'adopted','Actual first endpoint coordinates',r(a));row(out,9,base+1,'adopted','Actual second endpoint coordinates',r(b))
        for n,axis in [(base+3,'x'),(base+4,'y')]:row(out,9,n,'adopted','Numeric chosen endpoint axis ranks',r(a,axis)+r(b,axis))
        row(out,9,base+6,'adopted','Literal pure current direction conclusion',literal(a,b,label))
        row(out,9,85+2*i,'adopted','Concrete coordinate verification mixed with label',r(a)+r(b))
        row(out,9,104+i,'adopted','Literal pure concrete current CoT answer record',literal(a,b,label))
    return review(out,jid,'Entire71 added CoT segments/new historical public answer batch/current query read; complete504-segment parent/public field identity verified to fully read source. K52 lacks Ivy/Mae and Kim/Mae pairs on both axes; preserve fully known Dot/Hal/Jay/Ray/Rex ranks and K-known pure labels. Concrete Ivy/Kim/Mae coordinates and mixed records with unknown ranks removed whole. Current literal query labels normalized from text, never repaired using aggregate/current answers. No current/future response/reference/raw answer read.')


if __name__=='__main__':
    for fn in [first,second,third,fourth]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
