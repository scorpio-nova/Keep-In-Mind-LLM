"""Five direct reads, retaining known pair facts separately from selected numeric ranks."""
import json
from sol_review import HERE, ROOT, pairs
from sol_batch_008 import row, rank, pair, ORDER
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_017 import X as X4, r as r4, rel as rel4
from sol_batch_011 import X, Y, r as r122, rel as rel122


def n8():
    jid='qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_02__turn3';out=parent_annotations(jid,9)
    for n in [0,11,22,24,28,32,36,40,44,48,52,68,70,86]:row(out,9,n,'generic','Bare recall/query identity or format/verification instruction')
    for numbers in [range(2,10),range(13,21)]:
        for n,name in zip(numbers,ORDER):row(out,9,n,'adopted','Actual ordinal linked to full selected order',rank(name))
    qs=[('Rex','Kim'),('Jay','Hal'),('Rex','Mae'),('Ray','Rex'),('Kim','Ivy'),('Jay','Ray'),('Ivy','Hal')]
    for (a,b),n1,n2,n3 in zip(qs,[26,30,34,38,42,46,50],range(54,68,2),range(72,86,2)):
        for n in [n1,n2]:row(out,9,n,'adopted','Numeric endpoints expose full chosen ranks',rank(a)+rank(b))
        row(out,9,n3,'adopted','Pure definite pair answer bound to query ID',pair(a,b))
    return review(out,jid,'Entire new public historical answers/query/CoT read. Complete prior prefix exactly verified to fully read parent. K23 still leaves five comparisons unknown; only Dot has a complete rank. Preserve Dot rank and pure known relations, delete mixed numeric premises involving subjects with unknown ranks. No current/future final response consulted.')


def shared_plane_init(job):
    pid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_02__turn0';p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert [s for s in job['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1] and job['turns'][:2]==p['turns'][:2]
    a=json.loads((ROOT/'annotations'/(pid+'.json')).read_text());return {x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}


def plane(branch):
    jid=f'qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_{branch:02d}__turn1';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text())
    if branch==3:
        out=parent_annotations(jid,5)
        for n in [0,2,9,11,16,22,24,30,35,41,48,56]:row(out,5,n,'generic','Bare recall/query heading, generic Cartesian definition or formatting')
        for n,name in zip(range(4,8),X4):row(out,5,n,'adopted','Chosen remembered coordinates',r4(name))
        for n,name in [(13,'Dot'),(14,'Hal'),(32,'Ivy'),(33,'Jay')]:row(out,5,n,'adopted','Actual endpoint coordinates',r4(name))
        for n,a,b in [(25,'Dot','Hal'),(43,'Jay','Ivy'),(50,'Hal','Dot'),(52,'Ivy','Jay')]:row(out,5,n,'adopted','Selected endpoint coordinates and resulting relation',r4(a)+r4(b))
        for n,a,b,axis in [(17,'Hal','Dot','x'),(18,'Hal','Dot','y'),(36,'Ivy','Jay','x'),(37,'Ivy','Jay','y'),(44,'Ivy','Jay','x'),(45,'Ivy','Jay','y')]:row(out,5,n,'adopted','Numeric comparison reveals selected linked endpoint ranks',r4(a,axis)+r4(b,axis))
        for n,a,b in [(20,'Hal','Dot'),(28,'Hal','Dot'),(39,'Ivy','Jay'),(46,'Ivy','Jay')]:row(out,5,n,'adopted','Definite direction bound across lines to actual endpoint pair',rel4(a,b))
        row(out,5,26,'adopted','Pure x direction bound to Dot/Hal without numerical rank',[dict(axis='x',before='Dot',after='Hal')])
        row(out,5,27,'adopted','Pure y direction bound to Dot/Hal without numerical rank',[dict(axis='y',before='Dot',after='Hal')])
        row(out,5,54,'adopted','Purported format instruction embeds actual NE/SW pair answers',rel4('Hal','Dot')+rel4('Ivy','Jay'))
    else:
        assert branch==0
        out=shared_plane_init(j)
        for n in [0,2,9,11,16,20,22,23,24,26,38,43,49,51,53,55,57,59,61,63,64,65,66,68,70,77,84,86,92,94,98,102,104,110,115,120,122]:row(out,3,n,'generic','Task/query/format transition or genuine general coordinate direction definition')
        for n,name in zip(range(4,8),X4):row(out,3,n,'adopted','Remembered selected coordinates',r4(name))
        for n,name in [(13,'Dot'),(14,'Ivy'),(40,'Dot'),(41,'Jay'),(106,'Dot'),(107,'Ivy'),(108,'Jay')]:row(out,3,n,'adopted','Chosen subject coordinates',r4(name))
        for n,a,b in [(28,'Dot','Ivy'),(72,'Ivy','Dot'),(79,'Dot','Jay'),(87,'Jay','Dot')]:row(out,3,n,'adopted','Selected numeric endpoint coordinate pair',r4(a)+r4(b))
        for n,a,b,axis in [(17,'Ivy','Dot','x'),(18,'Ivy','Dot','y'),(29,'Ivy','Dot','x'),(30,'Ivy','Dot','y'),(44,'Jay','Dot','x'),(45,'Jay','Dot','y'),(73,'Ivy','Dot','x'),(74,'Ivy','Dot','y'),(80,'Dot','Jay','x'),(81,'Dot','Jay','y'),(88,'Dot','Jay','x'),(89,'Dot','Jay','y'),(111,'Ivy','Dot','x'),(112,'Ivy','Dot','y'),(116,'Dot','Jay','x'),(117,'Dot','Jay','y')]:row(out,3,n,'adopted','Numeric single-axis premise exposes full linked ranks',r4(a,axis)+r4(b,axis))
        for n,a,b in [(32,'Ivy','Dot'),(34,'Ivy','Dot'),(36,'Ivy','Dot'),(47,'Jay','Dot'),(75,'Ivy','Dot'),(82,'Dot','Jay'),(90,'Dot','Jay'),(95,'Ivy','Dot'),(96,'Dot','Jay'),(113,'Ivy','Dot'),(118,'Dot','Jay')]:row(out,3,n,'adopted','Definite symbolic selected pair statement',rel4(a,b))
        row(out,3,100,'adopted','Formatting example contains actual selected historical answer pair',rel4('Ivy','Dot')+rel4('Dot','Jay'))
        for n in [0,2,9,11,16,23,28,35,45,48]:row(out,5,n,'generic','Bare recall/query, perspective definition, verification or formatting')
        for n,name in zip(range(4,8),X4):row(out,5,n,'adopted','Repeated chosen subject coordinates',r4(name))
        for n,name in [(13,'Ivy'),(14,'Hal'),(25,'Ivy'),(26,'Jay')]:row(out,5,n,'adopted','Chosen endpoint coordinates',r4(name))
        for n,a,b in [(37,'Ivy','Hal'),(40,'Ivy','Jay')]:row(out,5,n,'adopted','Selected coordinate pair in recheck',r4(a)+r4(b))
        for n,a,b,axis in [(18,'Hal','Ivy','x'),(19,'Hal','Ivy','y'),(30,'Jay','Ivy','x'),(31,'Jay','Ivy','y')]:row(out,5,n,'adopted','Numeric comparison linked to complete chosen ranks',r4(a,axis)+r4(b,axis))
        for n,a,b in [(21,'Hal','Ivy'),(33,'Jay','Ivy'),(38,'Hal','Ivy'),(41,'Jay','Ivy')]:row(out,5,n,'adopted','Concrete nonnumeric direction conclusion linked to endpoint names',rel4(a,b))
        for n in [43,46]:row(out,5,n,'adopted','Both-NE assertion encodes both actual query pairs',rel4('Hal','Ivy')+rel4('Jay','Ivy'))
    return review(out,jid,'Complete public history/current query and every past/current CoT segment read. Shared full270-segment init exactly verified against already fully read source; branch03 full prior query CoT exact-parent check. K5 preserves historical pure direction claims, including inverse formulations. Current numeric selected coordinates/ranks reveal unknown comparisons and are removed. Branch03 current x-only Dot<Hal line26 is known and retained; y-only line27 is unknown and deleted. Branch00 neither current Hal/Ivy nor Jay/Ivy full pair follows K, so both pure conclusions and joint both-NE records are removed. Explicit invalidated init drafts and generic Cartesian rules preserved. No current/future final response consulted.')


def qwen122(branch,batch):
    jid=f'qwen122__2d_n8_en_free_shared_objects__random_{branch:02d}__turn{batch}';turn=3+2*batch;out=parent_annotations(jid,turn)
    if branch==1:
        assert batch==2
        for n in [0,1,3,7,17,18,19,20,21,23,24,31,38,45,52,59,66,73,75,78,79,80,81,82,84]:row(out,7,n,'generic','Bare recall/query identifier, generic direction definition or formatting')
        row(out,7,4,'adopted','Full actual selected x-order',pairs('x',X))
        row(out,7,5,'adopted','Full actual selected y-order',pairs('y',Y))
        for n,name in zip(range(8,16),X):row(out,7,n,'adopted','Selected subject coordinates',r122(name))
        qs=[('Dot','Ivy'),('Jay','Dot'),('Rex','Ray'),('Kim','Ivy'),('Dot','Rex'),('Jay','Rex'),('Kim','Ray')];start=25
        row(out,7,76,'adopted','Complete current definite CoT answer array',sum((rel122(a,b) for a,b in qs),[]))
    else:
        assert branch==4 and batch==3
        for n in [0,1,2,12,22,32,33,40,47,54,61,68,75,82,83,84,85,86,88,91,100,101]:row(out,9,n,'generic','Bare recall/order header/query identity or formatting')
        for nums,axis,order in [(range(3,11),'x',X),(range(13,21),'y',Y)]:
            for n,name in zip(nums,order):row(out,9,n,'adopted','Actual chosen ordinal expanded to linked rank',r122(name,axis))
        for n,name in zip(range(23,31),X):row(out,9,n,'adopted','Selected two-axis coordinates',r122(name))
        qs=[('Hal','Rex'),('Mae','Jay'),('Dot','Ray'),('Kim','Rex'),('Hal','Ivy'),('Dot','Kim'),('Ivy','Dot')];start=34
        row(out,9,89,'adopted','Complete actual current CoT answer array',sum((rel122(a,b) for a,b in qs),[]))
    for i,(a,b) in enumerate(qs):
        base=start+7*i
        row(out,turn,base,'adopted','Chosen first-endpoint coordinates',r122(a))
        row(out,turn,base+1,'adopted','Chosen second-endpoint coordinates',r122(b))
        row(out,turn,base+2,'adopted','Numeric x premise expands linked selected endpoint ranks',r122(a,'x')+r122(b,'x'))
        row(out,turn,base+3,'adopted','Numeric y premise expands linked selected endpoint ranks',r122(a,'y')+r122(b,'y'))
        row(out,turn,base+4,'adopted','Definite pure pair conclusion bound to query ID',rel122(a,b))
        if branch==4:row(out,turn,92+i,'adopted','Repeated selected numeric coordinate pair',r122(a)+r122(b))
    return review(out,jid,'All added CoT, new historical public answer batch and current query fully read. Exact complete prior CoT/public fields verified to fully read parent. Reapply each prefix K jointly across history. Preserve only fully known subject ranks, axis-only numeric comparisons and pure pair conclusions; any unknown selected comparison deletes the whole mixed record. Current/future final response withheld. Branch01 retains original conservative ambiguous deletion of conflicting abbreviation lines; no independent checker.',ambiguous=['t3_l46','t3_l47','t3_l48','t3_l49'] if branch==1 else [])


if __name__=='__main__':
    for fn in [n8,lambda:plane(3),lambda:plane(0),lambda:qwen122(1,2),lambda:qwen122(4,3)]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
