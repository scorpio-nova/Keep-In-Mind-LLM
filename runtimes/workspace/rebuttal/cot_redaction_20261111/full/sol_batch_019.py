"""Five full-prefix reviews after complete new-text and exact-parent input reads."""
import json
from sol_review import HERE, ROOT
from sol_batch_008 import row, rank, pair, ORDER
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_011 import r as r122, rel as rel122
from sol_batch_017 import X as X4, r as r2d4, rel as rel2d4


def n8(branch,batch):
    jid=f'qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_{branch:02d}__turn{batch}';turn=3+batch*2;out=parent_annotations(jid,turn)
    if batch==3:
        for n in [0,2,12,22,25,28,31,34,37,40,43,65,71] if branch==4 else [0,2,12,22,25,28,31,34,37,40,43,53]:
            row(out,9,n,'generic','Bare recall, query identity or output/verification instruction')
        for numbers in [range(3,11),range(13,21)]:
            for n,name in zip(numbers,ORDER):row(out,9,n,'adopted','Chosen ordinal linked to complete selected table',rank(name))
        if branch==1:
            queries=[('Jay','Dot'),('Ivy','Dot'),('Hal','Kim'),('Jay','Rex'),('Mae','Rex'),('Jay','Hal'),('Ray','Mae')]
            repeated=range(45,52)
        else:
            assert branch==4
            queries=[('Hal','Ray'),('Jay','Mae'),('Dot','Ray'),('Ivy','Ray'),('Dot','Ivy'),('Hal','Kim'),('Dot','Mae')]
            repeated=range(45,58,2)
            facts=sum((pair(a,b) for a,b in queries),[])
            for n in [59,63,67,69]:row(out,9,n,'adopted','All-LEFT statement encodes all seven current query facts',facts)
            row(out,9,61,'adopted','All seven pairs asserted plus selected Ray/Mae ranks',facts+rank('Ray')+rank('Mae'))
        for (a,b),n1,n2 in zip(queries,[23,26,29,32,35,38,41],repeated):
            for n in [n1,n2]:row(out,9,n,'adopted','Numeric selected endpoint comparisons expand complete ranks',rank(a)+rank(b))
    else:
        assert branch==2 and batch==2
        for n in [0,11,22,24,28,32,36,40,44,48,52,68,70,86]:row(out,7,n,'generic','Bare recall/query heading or generic formatting')
        for numbers in [range(2,10),range(13,21)]:
            for n,name in zip(numbers,ORDER):row(out,7,n,'adopted','Selected ordinal in chosen table',rank(name))
        queries=[('Ray','Dot'),('Mae','Dot'),('Hal','Ray'),('Ivy','Ray'),('Kim','Hal'),('Mae','Jay'),('Ivy','Mae')]
        for (a,b),n1,n2,n3 in zip(queries,[26,30,34,38,42,46,50],range(54,68,2),range(72,86,2)):
            for n in [n1,n2]:row(out,7,n,'adopted','Numeric selected ranks expose comparisons beyond the pair',rank(a)+rank(b))
            row(out,7,n3,'adopted','Pure definite current pair answer resolved through query ID',pair(a,b))
    return review(out,jid,'Entire new historical public answer batch/current query and complete current CoT read. Exact complete prior CoT verified against fully read parent. Reapply K to every original decision. Branch04turn3 K27 lacks only Dot/Ivy: preserve six other full ranks, remove mixed numeric records involving Dot/Ivy. All-LEFT phrases include unknown Dot/Ivy and are deleted whole, including the mixed Ray/Mae numeric explanatory line61. Branch01turn3 has no fully determined subject rank; branch02turn2 only Dot rank is complete. Preserve pure K-known facts. No current/future final response consulted.')


def qwen122():
    jid='qwen122__2d_n8_en_free_shared_objects__random_02__turn2';out=parent_annotations(jid,7)
    for n in [0,1,11,18,25,32,39,46,53,60,69,70]:row(out,7,n,'generic','Bare recall/query identifier or formatting')
    for n,name in zip(range(2,10),['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']):row(out,7,n,'adopted','Chosen coordinates expand complete linked ranks',r122(name))
    queries=[('Dot','Jay'),('Rex','Kim'),('Jay','Hal'),('Mae','Dot'),('Ray','Kim'),('Hal','Kim'),('Rex','Ivy')]
    for i,(a,b) in enumerate(queries):
        base=12+7*i
        row(out,7,base,'adopted','Actual first-endpoint coordinates',r122(a))
        row(out,7,base+1,'adopted','Actual second-endpoint coordinates',r122(b))
        row(out,7,base+2,'adopted','Numeric x comparison expands full selected endpoint ranks',r122(a,'x')+r122(b,'x'))
        row(out,7,base+3,'adopted','Numeric y comparison expands full selected endpoint ranks',r122(a,'y')+r122(b,'y'))
        row(out,7,base+4,'adopted','Definite pair conclusion bound to query ID',rel122(a,b))
        row(out,7,61+i,'adopted','Definite current answer list',rel122(a,b))
    return review(out,jid,'Entire new CoT/public history/query read and exact prior prefix verified fully read. Reapply K44 to all selected history. Mae is the only subject with complete x and y ranks, so keep Mae coordinates; some y-only records are also fully known. Delete mixed coordinates whenever either axis reveals an unknown adopted comparison, even if current pure pair conclusion is known. Keep pure known Mae/Dot, Hal/Kim, Rex/Ivy conclusions. No current/future final response consulted.')


def n4plane():
    jid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_03__turn0';parentid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_02__turn0'
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
    assert [s for s in j['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1] and j['turns'][:2]==p['turns'][:2]
    a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}
    for n in [0,2,9,11,16,22,23,24,25,26,27,29,34,36,37,38,39,40,47,52,57,59,75,79,80,83,85,87]:row(out,3,n,'generic','Bare recall/query heading, Cartesian label definition or format instruction')
    for numbers in [range(4,8),range(60,64)]:
        for n,name in zip(numbers,X4):row(out,3,n,'adopted','Actual chosen coordinates linked to full selected tables',r2d4(name))
    for n,name in [(13,'Dot'),(14,'Ivy'),(49,'Ivy'),(50,'Hal')]:row(out,3,n,'adopted','Chosen endpoint coordinates',r2d4(name))
    for n,a,b in [(42,'Dot','Ivy'),(65,'Ivy','Dot'),(70,'Hal','Ivy')]:row(out,3,n,'adopted','Concrete numeric endpoint coordinate pair',r2d4(a)+r2d4(b))
    for n,a,b,axis in [(17,'Ivy','Dot','x'),(18,'Ivy','Dot','y'),(30,'Ivy','Dot','x'),(31,'Ivy','Dot','y'),(53,'Hal','Ivy','x'),(54,'Hal','Ivy','y'),(66,'Ivy','Dot','x'),(67,'Ivy','Dot','y'),(71,'Hal','Ivy','x'),(72,'Hal','Ivy','y')]:
        row(out,3,n,'adopted','Numeric single-axis premise reveals selected ranks',r2d4(a,axis)+r2d4(b,axis))
    for n,a,b in [(20,'Ivy','Dot'),(32,'Ivy','Dot'),(45,'Ivy','Dot'),(68,'Ivy','Dot'),(81,'Ivy','Dot'),(55,'Hal','Ivy'),(73,'Hal','Ivy'),(82,'Hal','Ivy')]:
        row(out,3,n,'adopted','Actual selected symbolic pair conclusion',rel2d4(a,b))
    row(out,3,43,'adopted','East comparison linked to preceding Dot/Ivy coordinates',[dict(axis='x',before='Dot',after='Ivy')])
    row(out,3,44,'adopted','South comparison linked to preceding Dot/Ivy coordinates',[dict(axis='y',before='Ivy',after='Dot')])
    row(out,3,77,'adopted','Purported request paraphrase embeds actual selected SE/NE answers',rel2d4('Ivy','Dot')+rel2d4('Hal','Ivy'))
    return review(out,jid,'Complete current CoT/query read; entire270-segment shared init exactly verified against previously fully read parent and public init. K empty: remove all actual coordinates, numeric comparisons, cross-line directional conclusions and selected-answer paraphrases. Keep generic Cartesian definitions, label-domain validity, pure formatting, and explicitly invalidated init candidates under same original policy. No current/future final response consulted.')


if __name__=='__main__':
    for fn in [lambda:n8(1,3),qwen122,n4plane,lambda:n8(2,2),lambda:n8(4,3)]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
