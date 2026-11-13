"""Handwritten decisions after complete safe reads of three remaining prefixes."""
import json
from sol_review import HERE, ROOT, pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_027 import literal
from sol_batch_018 import parent_annotations


def f(a,b):return [dict(axis='x',before=a,after=b)]


def init(out,jid,source):
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());s=json.loads((HERE/'inputs'/(source+'.json')).read_text())
    assert j['turns'][:2]==s['turns'][:2]
    assert [z for z in j['segments'] if z['turn']==1]==[z for z in s['segments'] if z['turn']==1]
    a=json.loads((ROOT/'annotations'/(source+'.json')).read_text())
    out.update({z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'].startswith('t1_')})


def nemo_line():
    jid='nemotron-nano-9b__1d_n4_en_free_shared_objects__random_04__turn2';out=parent_annotations(jid,7)
    for n in [0,2,4,8]:row(out,7,n,'generic','Task, uncertainty, or bare arrangement header without concrete positions')
    row(out,7,6,'adopted','Initially selected Hal/Ivy/Dot/Jay world after a different merely hypothetical example',pairs('x',['Hal','Ivy','Dot','Jay']))
    for n in [9,18]:row(out,7,n,'adopted','Actual chosen Hal-left-Ivy claim',f('Hal','Ivy'))
    for n in [10,19]:row(out,7,n,'adopted','Actual chosen Jay-right-Ivy claim, now K-entailable',f('Ivy','Jay'))
    for n in [12,13,14,21,23,24,30,32,33,35,37]:row(out,7,n,'candidate','Explicit alternative/scenario and its scoped consequences, not the ultimately selected world',[])
    for n in [16,26]:row(out,7,n,'adopted','Hal/Ivy/Jay/Dot is explicitly chosen at26, so its earlier premise16 is adopted too',pairs('x',['Hal','Ivy','Jay','Dot']))
    row(out,7,28,'adopted','Actual recalled public Hal-left-Dot-left-Jay fragment; alternative Ivy placements remain conditional',f('Hal','Dot')+f('Dot','Jay')+f('Hal','Jay'))
    row(out,7,39,'adopted','Preceding scenario explicitly adopted at48; retain adoption rather than unused-candidate classification',pairs('x',['Hal','Dot','Ivy','Jay']))
    for n,aa,bb in [(41,'Hal','Dot'),(42,'Dot','Jay'),(44,'Hal','Ivy'),(46,'Ivy','Jay')]:row(out,7,n,'adopted','Consequence of scenario explicitly adopted at48',f(aa,bb))
    row(out,7,48,'adopted','Explicitly adopts preceding Hal/Dot/Ivy/Jay scenario and its joint current answers',pairs('x',['Hal','Dot','Ivy','Jay']))
    return review(out,jid,'All104 safe segments/public H/currentQ/K5 directly read. Exact75-segment parent/public prefix verified to fully read/rendered batch044 source. K lacks only Hal/Ivy in final public-consistent world, but several actually selected recalled worlds contradict Ivy-before-Dot/Jay and remain adopted evidence. Alternative scenarios stay candidates until explicitly adopted at48; that final confirmation resolves to full Hal/Dot/Ivy/Jay, not merely bare answer prose. Pure current Jay-right-Ivy known retained; actual Hal-left-Ivy removed. No current/future final/reference/raw consulted.')


def nemo_plane():
    jid='nemotron-nano-9b__2d_n4_en_free_shared_objects__random_00__turn1';out={}
    init(out,jid,'nemotron-nano-9b__2d_n4_en_free_shared_objects__random_01__turn1')
    for n in [0,2,4,6,8,10,12,16,18,24,26,28,30,32,34,36,41,43,45,47,49,53]:row(out,3,n,'generic','Task/uncertainty/format deliberation without concrete selected arrangement')
    for n in [14,20,22,38,39]:row(out,3,n,'candidate','Explicit possible speculative alternatives or possible labels, not the selected final answer',[])
    row(out,3,51,'adopted','Actual filled historical JSON adopted despite speculative caveat',literal('Ivy','Dot','NE')+literal('Dot','Jay','SW'))
    for n in [0,2,14,25,34,43,56,64]:row(out,5,n,'generic','Task/constraint or bare trial/check header without a concrete relation')
    for n in [4,6]:row(out,5,n,'adopted','Pure recalled public Ivy-NE-Dot and Dot-SW-Jay constraints; no determined Ivy/Jay relation',literal('Ivy','Dot','NE')+literal('Dot','Jay','SW'))
    for n in [8,10,12,16,17,18,19,21,23,27,28,29,30,32,36,37,38,39,41]:row(out,5,n,'candidate','Explicit unused/invalid grid trial, rejected for collisions before final world is used; original numeric/label mistakes left unchanged',[])
    # Final trial is actually used. Its mutually inconsistent y assignments cannot
    # be collapsed into a guessed consistent rank table.
    for n in [45,46,47,48]:row(out,5,n,'ambiguous','Final actually used coordinate trial changes values in later accepted table and mixes conflicting labels; remove whole without guessing a repaired world',[])
    x=['Dot','Ivy','Hal','Jay'];y=['Jay','Ivy','Dot','Hal']
    row(out,5,50,'adopted','Explicitly accepts unique full x/y order after immediate tied-x correction',pairs('x',x)+pairs('y',y))
    for n in [52,66]:row(out,5,n,'adopted','Actual selected full horizontal order in validity check',pairs('x',x))
    for n in [54,68]:row(out,5,n,'adopted','Actual selected full vertical order in validity check',pairs('y',y))
    for n,aa,bb,label in [(58,'Hal','Ivy','NE'),(60,'Jay','Ivy','SE')]:row(out,5,n,'adopted','Actually used endpoint coordinates give additional unknown/contrary ranks; literal asserted pair also normalized separately',r(aa,x,y)+r(bb,x,y)+literal(aa,bb,label))
    for n in [62,70]:row(out,5,n,'adopted','Actual joint current NE/SE answer',literal('Hal','Ivy','NE')+literal('Jay','Ivy','SE'))
    return review(out,jid,'All82 safe segments/public H/currentQ/K4 directly read. Init exact/public match verified to fully read/rendered batch045 source. Historical filled speculative JSON actually adopted and all four facts public. Earlier collision grids explicitly rejected and not used for answers stay candidates. Final trial45-48 changes numeric values between coordinate lines and accepted table: conservative ambiguous deletion without repairing the original model. Accepted x Dot/Ivy/Hal/Jay and y Jay/Ivy/Dot/Hal plus actual NE/SE answers include unknown/contrary facts and are deleted. No current/future final/reference/raw consulted.',ambiguous=['t5_l45','t5_l46','t5_l47','t5_l48'])


O=['Dot','Ivy','Hal','Jay','Kim','Mae','Rex','Ray']


def qwen():
    jid='qwen122__1d_n8_en_free_shared_objects__random_04__turn3';out={}
    init(out,jid,'qwen122__1d_n8_en_free_shared_objects__random_02__turn2')
    generic=[0,2,4,5,6,7,9,10,12,13,15,16,17,18,19,21,23,24,25,26,28,30,31,32,33,35,36,38,39,41,45,47,57,58,62,66,70,74,78,82,86,89,90,91,92,93,94,95,97,98,99,100,102,104,114,116,118,119,120,122,123,124,125,126,127,128,129,130,131,132,134,143,145,146,147,149,150,151,152,153,155,156,157,158,159,160,162,164,165,166,168,171,172,173,175]
    for n in generic:row(out,3,n,'generic','Task/scope/format, anonymous index domain, query identity, or bare recall/commitment/check header without concrete placement')
    for n in [37,46,105]:row(out,3,n,'adopted','Actual complete selected order',pairs('x',O))
    row(out,3,42,'adopted','My-choice concrete starting Dot/Ivy/Hal prefix inside forbidden-example check',r('Dot',O)+r('Ivy',O)+r('Hal',O))
    row(out,3,43,'adopted','My-choice Dot-first rank inside forbidden-example check',r('Dot',O))
    for n,name in zip(range(48,56),O):row(out,3,n,'adopted','Actual selected absolute subject index',r(name,O))
    qs=[('Mae','Ivy'),('Hal','Rex'),('Dot','Kim'),('Rex','Kim'),('Hal','Dot'),('Jay','Hal'),('Ivy','Jay')]
    labs=[('Ivy','Mae'),('Hal','Rex'),('Dot','Kim'),('Kim','Rex'),('Dot','Hal'),('Hal','Jay'),('Ivy','Jay')]
    for i,((aa,bb),(lo,hi)) in enumerate(zip(qs,labs)):
        for n in [59+4*i,106+i,135+i]:row(out,3,n,'adopted','Numerical endpoint indices expanded to full selected subject ranks',r(aa,O)+r(bb,O))
        row(out,3,60+4*i,'adopted','Pure actual historical label resolved through adjacent query',f(lo,hi))
    for n in [87,169]:row(out,3,n,'adopted','Actual filled historical joint JSON answer',sum((f(lo,hi) for lo,hi in labs),[]))
    later={
        5:([('Mae','Hal'),('Ivy','Rex'),('Mae','Ray'),('Jay','Rex'),('Rex','Ray'),('Jay','Kim'),('Dot','Rex')],[('Hal','Mae'),('Ivy','Rex'),('Mae','Ray'),('Jay','Rex'),('Rex','Ray'),('Jay','Kim'),('Dot','Rex')]),
        7:([('Mae','Kim'),('Kim','Ivy'),('Jay','Ray'),('Rex','Mae'),('Kim','Ray'),('Jay','Dot'),('Ivy','Hal')],[('Kim','Mae'),('Ivy','Kim'),('Jay','Ray'),('Mae','Rex'),('Kim','Ray'),('Dot','Jay'),('Ivy','Hal')]),
        9:([('Hal','Ray'),('Jay','Mae'),('Dot','Ray'),('Ivy','Ray'),('Dot','Ivy'),('Hal','Kim'),('Dot','Mae')],[('Hal','Ray'),('Jay','Mae'),('Dot','Ray'),('Ivy','Ray'),('Dot','Ivy'),('Hal','Kim'),('Dot','Mae')])}
    for ti,(queries,labels) in later.items():
        for n in [0,2,12,13,17,21,25,29,33,37,41,43,46,47,48,49,50,51,53]:row(out,ti,n,'generic','Task/query identity, anonymous indices or bare table/format/check/domain/output heading')
        row(out,ti,1,'adopted','Actual full recalled selected order',pairs('x',O))
        for n,name in zip(range(3,11),O):row(out,ti,n,'adopted','Actual selected absolute subject index',r(name,O))
        for i,((aa,bb),(lo,hi)) in enumerate(zip(queries,labels)):
            row(out,ti,14+4*i,'adopted','Numeric endpoint indices expanded to full selected ranks',r(aa,O)+r(bb,O))
            row(out,ti,15+4*i,'adopted','Pure selected pair direction, without absolute indices',f(lo,hi))
        row(out,ti,44,'adopted','Actual filled joint answer JSON, whole line removed if any one relation outside K',sum((f(lo,hi) for lo,hi in labels),[]))
    return review(out,jid,'All341 safe segments/full public H/currentQ/K27 directly read in bounded outputs. Exact init/public match to fully read/rendered batch045 source. K contains every chosen-order pair except Dot/Ivy. Full ranks of Hal/Jay/Kim/Mae/Rex/Ray are entailed and retained; Dot/Ivy absolute indices and mixed numerical endpoint lines removed. Pure historical labels retained. Current pure Hal/Ray,Jay/Mae,Dot/Ray,Ivy/Ray,Hal/Kim,Dot/Mae all entailed; current Dot/Ivy LEFT and joint JSON containing it removed. Bare commitment does not itself restate concrete positions. No current/future final/reference/raw consulted.')


if __name__=='__main__':
    for fn in [nemo_line,nemo_plane,qwen]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
