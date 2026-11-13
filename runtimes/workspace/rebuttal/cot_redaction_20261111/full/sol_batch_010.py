"""Final Nan branch00 prefix after full joint-history read and exact-parent check."""
import json
from sol_review import HERE, ROOT
from sol_batch_008 import row
from sol_batch_009 import rr, review


def nan_tail():
    jid='nanbeige33__2d_n8_en_free_shared_objects__random_00__turn3'
    parentid=jid[:-1]+'2'
    job=json.loads((HERE/'inputs'/(jid+'.json')).read_text())
    parent=json.loads((HERE/'inputs'/(parentid+'.json')).read_text())
    assert [s for s in job['segments'] if s['turn']<9]==parent['segments']
    assert job['turns'][:7]==parent['turns'][:7]
    a=json.loads((ROOT/'annotations'/(parentid+'.json')).read_text())
    out={x['id']:{k:v for k,v in x.items() if k!='id'} for x in a['segments']}
    for n in [0,2,26,35]:row(out,9,n,'generic','Bare recall, verification heading, or output instruction')
    for n,name in zip(range(3,11),['Dot','Hal','Ivy','Jay','Kim','Mae','Ray','Rex']):
        row(out,9,n,'adopted','Selected subject coordinates expand both linked ranks',rr(name))
    queries=[('Mae','Kim'),('Dot','Kim'),('Ivy','Ray'),('Jay','Mae'),('Mae','Ray'),('Ray','Rex'),('Jay','Hal')]
    for (a,b),n1,n2 in zip(queries,range(12,26,2),range(27,34)):
        for n in [n1,n2]:row(out,9,n,'adopted','Actual selected endpoint coordinates expose full ranks',rr(a)+rr(b))
    return review(out,jid,'All prior210 segments jointly read and verified identical; all26 added segments, newly public answer batch and current query read. K now55 facts, lacking only x Ivy-versus-Ray. Reapply enlarged K to prior coordinates and symbolic constraints; preserve every fully K-known selected subject rank, delete Ivy/Ray x-records and mixed two-axis numeric lines involving them. Earlier revised full selections stay adopted; explicitly rejected collision/cycle drafts remain candidates. Contradictory adopted triangle lines100/104 remain conservative ambiguity deletions. No current/future final response read.',ambiguous=['t3_l100','t3_l104'])


if __name__=='__main__':
    c=nan_tail();print(c['id'],'deleted',len(c['deleted_ids']))
