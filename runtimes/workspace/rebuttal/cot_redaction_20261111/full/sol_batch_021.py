"""Five complete safe-input reads; case-specific serialization of semantic decisions."""
import json
from sol_review import HERE, ROOT, pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_013 import init as init4, O, r as r4, p as pair4
from sol_batch_017 import X as X4, r as r2d4, rel as rel2d4
from sol_batch_011 import X, Y, r as r122, rel as rel122


def plane4():
    jid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_01__turn0';pid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_02__turn0'
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert [s for s in j['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1] and j['turns'][:2]==p['turns'][:2]
    a=json.loads((ROOT/'annotations'/(pid+'.json')).read_text());out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments'] if x['id'].startswith('t1_')}
    for n in [0,2,9,11,16,18,19,20,21,23,29,34,40,42,53,55,72,74,76,77,78,84,86,89,91,93,95,97,99,101,103,107,109]:row(out,3,n,'generic','Bare recall/query heading, balanced if-then direction definitions or formatting')
    for numbers in [range(4,8),range(57,61)]:
        for n,name in zip(numbers,X4):row(out,3,n,'adopted','Actual chosen subject coordinates',r2d4(name))
    for n,name in [(13,'Dot'),(14,'Hal'),(31,'Ivy'),(32,'Jay')]:row(out,3,n,'adopted','Selected endpoint coordinates',r2d4(name))
    for n,a,b in [(43,'Hal','Dot'),(48,'Jay','Ivy'),(62,'Hal','Dot'),(65,'Jay','Ivy'),(66,'Jay','Ivy')]:row(out,3,n,'adopted','Explicit selected endpoint coordinates and/or numeric comparison',r2d4(a)+r2d4(b))
    for n,a,b,axis in [(24,'Hal','Dot','x'),(25,'Hal','Dot','y'),(35,'Jay','Ivy','x'),(36,'Jay','Ivy','y'),(44,'Hal','Dot','x'),(45,'Hal','Dot','y'),(49,'Jay','Ivy','x'),(50,'Jay','Ivy','y')]:row(out,3,n,'adopted','Numeric single-axis premise encodes linked selected ranks',r2d4(a,axis)+r2d4(b,axis))
    for n,a,b in [(27,'Hal','Dot'),(38,'Jay','Ivy'),(46,'Hal','Dot'),(51,'Jay','Ivy'),(63,'Hal','Dot'),(80,'Hal','Dot'),(82,'Jay','Ivy'),(87,'Hal','Dot'),(88,'Jay','Ivy')]:row(out,3,n,'adopted','Definite selected pair conclusion/answer record',rel2d4(a,b))
    for n in [68,70,105]:row(out,3,n,'adopted','Both-NE assertion resolved to the two actual query pairs',rel2d4('Hal','Dot')+rel2d4('Jay','Ivy'))
    return review(out,jid,'Entire current CoT/query read; complete shared270-segment init/public init verified identical to fully read source. K empty. Keep explicit invalidated drafts and genuine balanced conditional direction rules; remove chosen positions, selected numeric premises, definite pair conclusions and both-NE joint records. Original line-only policy; no current/future final response consulted.')


def n4_extension():
    jid='qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_02__turn2';out=parent_annotations(jid,7)
    for n in [0,9,11,13,17,21,25,30,32,35,37]:row(out,7,n,'generic','Query/header/formatting or genuinely conditional label explanation')
    row(out,7,2,'adopted','Complete chosen order',pairs('x',O))
    for n,name in zip(range(4,8),O):row(out,7,n,'adopted','Actual ordinal linked to full selected order',r4(name))
    for n,a,b in [(15,'Dot','Ivy'),(23,'Hal','Ivy'),(27,'Ivy','Dot'),(28,'Hal','Ivy')]:row(out,7,n,'adopted','Numeric selected endpoint ranks',r4(a)+r4(b))
    for n,a,b in [(19,'Dot','Ivy'),(33,'Dot','Ivy'),(34,'Hal','Ivy')]:row(out,7,n,'adopted','Definite current pair conclusion/JSON answer',pair4(a,b))
    return review(out,jid,'Entire new historical answers/current query/CoT read and exact complete parent verified fully read. Reapply K4 to all original adopted records. Preserve complete Jay rank and pure known old facts; unknown Dot/Ivy and Hal/Ivy records removed. Genuine if-then label explanation remains generic. No current/future final response read.')


def n4_first04():
    jid='qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_04__turn0';pid='qwen3-4b-thinking__1d_n4_en_free_shared_objects__random_02__turn0';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());p=json.loads((HERE/'inputs'/(pid+'.json')).read_text());assert [s for s in j['segments'] if s['turn']==1]==[s for s in p['segments'] if s['turn']==1] and j['turns'][:2]==p['turns'][:2]
    out=init4()
    for n in [0,17,23,25,38,40,43,45,49,57,59,61,65,67,71,73,83,85,87,89,92,94,96,98,104,108,112,125]:row(out,3,n,'generic','Bare recall/query/format deliberation, prohibited alpha example or if-then rule')
    for n in [47,51,53,55,100]:row(out,3,n,'candidate','Explicitly unselected alternative permutation or its conditional query consequences')
    for n in [2,4,11,19,27,32,63,69,75,102,106,110]:row(out,3,n,'adopted','Actually adopted Hal/Dot/Ivy/Jay order, despite tentative wording/revisions',pairs('x',O))
    for numbers in [[6,7,8,9],[114,115,116,117]]:
        for n,name in zip(numbers,O):row(out,3,n,'adopted','Actual chosen ordinal linked to selected world',r4(name))
    for n,a,b in [(13,'Hal','Dot'),(15,'Dot','Jay'),(21,'Dot','Jay')]:row(out,3,n,'adopted','Numeric chosen endpoint positions',r4(a)+r4(b))
    for n,a,b in [(29,'Hal','Dot'),(30,'Dot','Jay'),(34,'Hal','Dot'),(36,'Dot','Jay'),(41,'Hal','Dot'),(42,'Dot','Jay'),(77,'Hal','Dot'),(79,'Dot','Jay'),(90,'Hal','Dot'),(91,'Dot','Jay'),(119,'Hal','Dot'),(121,'Dot','Jay')]:row(out,3,n,'adopted','Definite selected pair statement or actual answer record',pair4(a,b))
    for n in [81,123]:row(out,3,n,'adopted','Both-LEFT statement encodes both current query pairs',pair4('Hal','Dot')+pair4('Dot','Jay'))
    return review(out,jid,'Entire current CoT/query fully read; exact complete shared init/public init verified fully read. K empty. Actual HDIJ order and prior selected HIDJ world removed. Current DIHJ and DHJI alternatives are explicitly unselected and not used as actual premises, so retain their conditional consequences without merging into facts. Both-LEFT actual conclusions removed; genuine conditional label definitions retained. No current/future final response consulted.')


def qwen122(branch,batch):
    jid=f'qwen122__2d_n8_en_free_shared_objects__random_{branch:02d}__turn{batch}';turn=3+2*batch;out=parent_annotations(jid,turn)
    if branch==2:
        assert batch==3
        for n in [0,1,11,18,25,32,39,46,53,60,69,70]:row(out,9,n,'generic','Bare recall/query identity or formatting')
        for n,name in zip(range(2,10),['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']):row(out,9,n,'adopted','Chosen subject coordinates, full linked ranks',r122(name))
        queries=[('Jay','Ivy'),('Jay','Rex'),('Kim','Dot'),('Ray','Rex'),('Dot','Rex'),('Dot','Ivy'),('Ivy','Ray')];start=12
    else:
        assert branch==3 and batch==1
        for n in [0,2,3,13,23,33,35,42,49,56,63,70,77,84,85,94,97,98]:row(out,5,n,'generic','Bare recall/order/query heading or formatting')
        for numbers,axis,order in [(range(4,12),'x',X),(range(14,22),'y',Y)]:
            for n,name in zip(numbers,order):row(out,5,n,'adopted','Actual selected ordinal linked to full chosen table',r122(name,axis))
        for n,name in zip(range(24,32),X):row(out,5,n,'adopted','Selected subject coordinates',r122(name))
        queries=[('Hal','Mae'),('Mae','Ray'),('Mae','Dot'),('Hal','Ray'),('Hal','Jay'),('Ray','Rex'),('Mae','Ivy')];start=36
        row(out,5,95,'adopted','Complete actual current CoT answer array',sum((rel122(a,b) for a,b in queries),[]))
    for i,(a,b) in enumerate(queries):
        base=start+7*i
        row(out,turn,base,'adopted','Actual first-endpoint coordinates',r122(a))
        row(out,turn,base+1,'adopted','Actual second-endpoint coordinates',r122(b))
        row(out,turn,base+2,'adopted','Numeric x premise expands full actual endpoint ranks',r122(a,'x')+r122(b,'x'))
        row(out,turn,base+3,'adopted','Numeric y premise expands full actual endpoint ranks',r122(a,'y')+r122(b,'y'))
        row(out,turn,base+4,'adopted','Definite query-bound symbolic conclusion',rel122(a,b))
        row(out,turn,(61 if branch==2 else 86)+i,'adopted','Definite answer list resolved through query IDs',rel122(a,b))
    return review(out,jid,'Entire new CoT/current query and new historical public responses read; complete prior CoT/public fields exactly verified against fully read parent. Reapply each job-specific K to every existing adopted record. Numeric coordinates/ordinals expand their complete linked subject comparisons; retain only when every one is known. Pure query conclusions retained only if both selected axis facts are in historical K. Prior complete selected-order/coordinate encodings and mixed lines retain original policy. No current/future final response or reference/raw read.')


if __name__=='__main__':
    for fn in [plane4,lambda:qwen122(2,3),n4_extension,lambda:qwen122(3,1),n4_first04]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
