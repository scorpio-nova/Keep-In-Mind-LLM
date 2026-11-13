"""Four directly read plane-N4 extensions, including direction reversals and cross-line claims."""
from sol_review import pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_018 import parent_annotations
from sol_batch_017 import X,r,rel


def second02():
    jid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_02__turn1';out=parent_annotations(jid,5)
    for n in [0,2,9,13,22,26,39,41,43,50,54,56,57,58,59,61,63,64,65,66,68,72,79,81,83,85,87,100,102,104,106,108,114,121,123,136,140,142,144,150,156,158,165,175,177,179,187,189,191,194,196,198,200,202,212,214,216,222,224,226,236]:row(out,5,n,'generic','Bare recall/query/perspective heading, neutral rules or output deliberation')
    for nums in [range(4,8),range(45,49),range(160,164)]:
        for n,name in zip(nums,X):row(out,5,n,'adopted','Actual selected subject coordinate',r(name))
    for n,a,b in [(11,'Ivy','Jay'),(24,'Dot','Hal'),(33,'Dot','Hal'),(37,'Dot','Ivy'),(70,'Ivy','Jay'),(93,'Jay','Ivy'),(129,'Hal','Dot'),(138,'Dot','Ivy'),(146,'Jay','Ivy'),(152,'Hal','Dot'),(167,'Ivy','Jay'),(171,'Dot','Hal'),(181,'Ivy','Jay'),(183,'Dot','Hal'),(218,'Ivy','Dot'),(220,'Ivy','Dot'),(228,'Ivy','Jay'),(230,'Dot','Hal')]:row(out,5,n,'adopted','Chosen endpoint coordinates or numeric vectors carry full selected ranks',r(a)+r(b))
    for n,a,b,axis in [(15,'Jay','Ivy','x'),(16,'Jay','Ivy','y'),(28,'Hal','Dot','x'),(29,'Hal','Dot','y'),(74,'Jay','Ivy','x'),(75,'Jay','Ivy','y'),(95,'Ivy','Jay','x'),(96,'Ivy','Jay','y'),(116,'Ivy','Jay','x'),(117,'Ivy','Jay','y'),(131,'Dot','Hal','x'),(132,'Dot','Hal','y')]:row(out,5,n,'adopted','Numeric axis comparison resolved through concrete endpoint table',r(a,axis)+r(b,axis))
    # At18/20 the text wrongly asserts Ivy NE of Jay, opposite to its coordinates.
    # Preserve that literal asserted relation, never substitute the later corrected SW.
    for n in [18,20]:row(out,5,n,'adopted','Earlier actually asserted NE for Ivy relative to Jay; later corrected, retains its literal opposite-axis facts',[dict(axis=axis,before='Jay',after='Ivy') for axis in ['x','y']])
    row(out,5,31,'candidate','NE proposal immediately explicitly rejected with Wait no; no absolute coordinates on this line')
    row(out,5,35,'adopted','Pure historical Dot-relative-Ivy NW record',rel('Dot','Ivy'))
    row(out,5,52,'adopted','Chosen Ivy-y1/Dot-y2 positions linked to full chosen y table',r('Ivy','y')+r('Dot','y'))
    for n,name in [(89,'Jay'),(91,'Ivy'),(110,'Jay'),(112,'Ivy'),(125,'Hal'),(127,'Dot')]:row(out,5,n,'adopted','Chosen absolute subject coordinates',r(name))
    row(out,5,77,'ambiguous','West/South claim followed immediately by Wait no and a changing reference frame; conservatively remove unresolved assertion')
    row(out,5,210,'ambiguous','Chosen coordinates Dot(1,2),Ivy(2,1) conflict with claimed x-increases/NE when moving Ivy to Dot; preserve original contradictory line, delete conservatively')
    for n,a,b in [(98,'Ivy','Jay'),(119,'Ivy','Jay'),(134,'Dot','Hal'),(148,'Ivy','Jay'),(169,'Ivy','Jay'),(173,'Dot','Hal'),(192,'Ivy','Jay'),(193,'Dot','Hal'),(204,'Ivy','Jay'),(206,'Dot','Hal')]:row(out,5,n,'adopted','Actual pure SW pair claim, including Similarly cross-line conclusion',rel(a,b))
    row(out,5,154,'adopted','Dot/Hal conclusion mixed with concrete numeric coordinates',r('Dot')+r('Hal'))
    for n in [185,208,232,234]:row(out,5,n,'adopted','Both-SW concrete answer statement resolved through both current query IDs',rel('Ivy','Jay')+rel('Dot','Hal'))
    return review(out,jid,'All added current CoT/new historical public answer/current query read; exact complete parent verified to fully read source. Do not repair malformed original public JSON. Extract earlier NE query assertions literally, even though opposite to numeric premises; later corrected SW remains separate adopted claim. Immediately rejected NE proposal31 remains candidate; unresolved changing perspective77 and internally contradictory numeric direction210 conservatively ambiguous-deleted. Treat Similarly-for206 and both-SW format wording as concrete adopted assertions. Reapply K5 to every original segment; no current/future response/reference/raw answer consulted.',ambiguous=['t5_l77','t5_l210'])


def second04():
    jid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_04__turn1';out=parent_annotations(jid,5)
    for n in [0,2,9,11,16,18,20,22,26,27,28,30,35,37,38,39,41,48,50,52,57,63,65,70,72,78,86,90,92,93,94,95,97,99,100,101,102,104,109,116,118,124,126,132]:row(out,5,n,'generic','Bare recall/query heading, balanced direction definition or formatting instruction without chosen position')
    for nums in [range(4,8)]:
        for n,name in zip(nums,X):row(out,5,n,'adopted','Actual selected coordinate',r(name))
    for n,name in [(13,'Dot'),(14,'Jay'),(23,'Dot'),(24,'Jay'),(54,'Jay'),(55,'Dot'),(67,'Dot'),(68,'Hal'),(80,'Hal'),(82,'Dot')]:row(out,5,n,'adopted','Actual absolute subject coordinate, including named A/B references',r(name))
    for n,a,b,axis in [(32,'Dot','Jay','x'),(33,'Dot','Jay','y'),(43,'Dot','Jay','x'),(44,'Dot','Jay','y'),(58,'Dot','Jay','x'),(59,'Dot','Jay','y'),(73,'Dot','Hal','x'),(74,'Dot','Hal','y'),(105,'Dot','Jay','x'),(106,'Dot','Jay','y'),(110,'Dot','Hal','x'),(111,'Dot','Hal','y')]:row(out,5,n,'adopted','Numeric axis comparison carries selected endpoint ranks',r(a,axis)+r(b,axis))
    for n,a,b in [(46,'Dot','Jay'),(61,'Dot','Jay'),(76,'Dot','Hal'),(84,'Dot','Hal'),(107,'Dot','Jay'),(112,'Dot','Hal'),(120,'Dot','Jay'),(122,'Dot','Hal')]:row(out,5,n,'adopted','Pure adopted current direction tied to exact queried pair',rel(a,b))
    row(out,5,88,'adopted','Recalls pure historical Ivy-relative-Dot SE',rel('Ivy','Dot'))
    both=rel('Dot','Jay')+rel('Dot','Hal')
    row(out,5,114,'adopted','Historical both-SE plus current both-SW concrete assertions',rel('Jay','Hal')+rel('Ivy','Dot')+both)
    for n in [128,130]:row(out,5,n,'adopted','Complete current SW/SW answer array or formatting paraphrase',both)
    return review(out,jid,'Complete new public history/current query and added CoT read; full prior prefix exactly verified fully read. K4 contains only historical Jay/Hal and Ivy/Dot pairs. Numeric coordinates/ranks encode extra comparisons, remove whole; retain pure known historical SE claims. Full historical/current both-label comparison114 contains unknown current facts and is deleted whole, as is format paraphrase130 carrying actual both-SW answers. All unchanged general direction definitions remain. No current/future response consulted.')


def third02():
    jid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_02__turn2';out=parent_annotations(jid,7)
    for n in [0,2,9,11,16,24,29,35,37,43,49,51,53,55,58]:row(out,7,n,'generic','Bare recall/query/perspective heading or generic format/verification')
    for nums in [range(4,8)]:
        for n,name in zip(nums,X):row(out,7,n,'adopted','Actual recalled subject coordinate',r(name))
    for n,name in [(13,'Hal'),(14,'Jay'),(26,'Dot'),(27,'Jay')]:row(out,7,n,'adopted','Actual recalled endpoint coordinate',r(name))
    for n,a,b in [(22,'Hal','Jay'),(38,'Hal','Jay'),(44,'Dot','Jay')]:row(out,7,n,'adopted','Concrete endpoint coordinate pair',r(a)+r(b))
    for n,a,b,axis in [(17,'Jay','Hal','x'),(18,'Jay','Hal','y'),(30,'Jay','Dot','x'),(31,'Jay','Dot','y'),(39,'Jay','Hal','x'),(40,'Jay','Hal','y'),(45,'Jay','Dot','x'),(46,'Jay','Dot','y')]:row(out,7,n,'adopted','Numeric absolute rank or subtraction using linked selected coordinates',r(a,axis)+r(b,axis))
    for n,a,b in [(20,'Jay','Hal'),(33,'Jay','Dot'),(41,'Jay','Hal'),(47,'Jay','Dot'),(56,'Jay','Hal'),(57,'Jay','Dot')]:row(out,7,n,'adopted','Definite pure current pair conclusion/CoT answer',rel(a,b))
    return review(out,jid,'Entire added CoT/new historical public answers/current query read; exact complete parent432 segments verified fully read. K9 makes Ivy full coordinates known, but Jay-versus-Hal and Dot-versus-Jay y remain unknown. Keep K-entailable prior numeric ranks/known pair claims, delete unknown current two-axis conclusions and concrete vectors containing unknown ranks. Parent literal earlier reversed NE claims remain opposite facts rather than silently mapped to corrected SW; ambiguous parent lines retain conservative deletion. No current/future final response read.',ambiguous=['t5_l77','t5_l210'])


def third04():
    jid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_04__turn2';out=parent_annotations(jid,7)
    for n in [0,2,9,11,12,13,15,17,22,24,32,37,39,45,49,51,53,54,55,56,58,63,68,70,74]:row(out,7,n,'generic','Bare recall/query heading, balanced coordinate direction definitions or format instruction')
    for nums in [range(4,8)]:
        for n,name in zip(nums,X):row(out,7,n,'adopted','Actual selected subject coordinate',r(name))
    for n,name in [(19,'Ivy'),(20,'Jay'),(34,'Hal'),(35,'Ivy')]:row(out,7,n,'adopted','Actual endpoint coordinate',r(name))
    for n,a,b,axis in [(25,'Ivy','Jay','x'),(26,'Ivy','Jay','y'),(40,'Hal','Ivy','x'),(41,'Hal','Ivy','y'),(59,'Ivy','Jay','x'),(60,'Ivy','Jay','y'),(64,'Hal','Ivy','x'),(65,'Hal','Ivy','y')]:row(out,7,n,'adopted','Numeric selected endpoint axis ranks',r(a,axis)+r(b,axis))
    for n,a,b in [(28,'Ivy','Jay'),(30,'Ivy','Jay'),(43,'Hal','Ivy'),(47,'Hal','Ivy'),(61,'Ivy','Jay'),(66,'Hal','Ivy')]:row(out,7,n,'adopted','Actual pure direction conclusion bound to current query',rel(a,b))
    row(out,7,72,'adopted','Complete concrete current CoT answer array',rel('Ivy','Jay')+rel('Hal','Ivy'))
    return review(out,jid,'Complete new history/current query/added CoT read; whole455-segment parent exactly verified fully read. K10 includes every selected y comparison, Dot complete coordinates and prior query answers. Restore those original y ranks/known historical pure facts without modifying original wording. Current Ivy/Jay and Ivy/Hal x comparisons are unknown; remove mixed coordinates and pure two-axis current conclusions, keep known y-only numeric lines. No current/future response consulted.')


if __name__=='__main__':
    for fn in [second02,second04,third02,third04]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
