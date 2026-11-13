"""Qwen122 branch03 line-N8: complete safe reads of two prefixes."""
from sol_review import pairs,HERE,ROOT
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_047 import init
import json
O=['Dot','Ivy','Hal','Jay','Kim','Mae','Rex','Ray']


def f(a,b):return [dict(axis='x',before=a,after=b)]


def later(out,ti,qs,labels):
    for n in [0,2,12,13,17,21,25,29,33,37,41,42,51,54,55,56,57,58,59,61]:row(out,ti,n,'generic','Task/query identity, anonymous index/format/list/verification headers, no concrete actual relation')
    row(out,ti,1,'adopted','Actual full chosen order',pairs('x',O))
    for n,name in zip(range(3,11),O):row(out,ti,n,'adopted','Actual full absolute subject rank',r(name,O))
    for i,((aa,bb),(lo,hi)) in enumerate(zip(qs,labels)):
        row(out,ti,14+4*i,'adopted','Actual numeric endpoint indices expose both complete ranks',r(aa,O)+r(bb,O))
        for n in [15+4*i,43+i]:row(out,ti,n,'adopted','Pure actual answer resolved via query ID or adjacent endpoints',f(lo,hi))
    row(out,ti,52,'adopted','Filled actual joint JSON answer',sum((f(*p) for p in labels),[]))


def first():
    jid='qwen122__1d_n8_en_free_shared_objects__random_03__turn1';out={};init(out,jid,'qwen122__1d_n8_en_free_shared_objects__random_02__turn2')
    generic=[0,2,3,4,6,7,9,10,12,*range(14,48),49,59,60,62,64,66,67,71,75,79,83,87,91,95,98,99,100,101,102,103,104,106,107,108,109,111,113,131,*range(133,138),139,140,141,143,*range(145,150),*range(151,156),157,*range(160,167),168,169,170,*range(172,183),184,193,*range(195,200),*range(201,212),*range(213,219),220,222,223,225,226,229,230,231,233,234,236,245,*range(247,251),*range(252,257),258,*range(261,266),267,*range(276,283),*range(284,289),290]
    for n in generic:row(out,3,n,'generic','Directly read task/scope/format deliberation, forbidden alphabetical example, anonymous index domain or bare header without actual chosen placement')
    for n in [48,112,142,224]:row(out,3,n,'adopted','Actual complete selected order repeated',pairs('x',O))
    row(out,3,61,'adopted','Actual chosen Dot/Ivy/Hal starting prefix plus Ivy-before-Hal in validity check',r('Dot',O)+f('Ivy','Hal'))
    row(out,3,63,'adopted','Actual Dot-first position in reverse-alphabetical check',r('Dot',O))
    for nums in [range(50,58),range(114,122)]:
        for n,name in zip(nums,O):row(out,3,n,'adopted','Actual selected absolute zero-based subject index',r(name,O))
    qs=[('Ivy','Hal'),('Rex','Jay'),('Mae','Kim'),('Dot','Ray'),('Jay','Ivy'),('Dot','Ivy'),('Rex','Kim')];labels=[('Ivy','Hal'),('Jay','Rex'),('Kim','Mae'),('Dot','Ray'),('Ivy','Jay'),('Dot','Ivy'),('Kim','Rex')]
    for i,((aa,bb),(lo,hi)) in enumerate(zip(qs,labels)):
        for n in [68+4*i,123+i,185+i,237+i,268+i]:row(out,3,n,'adopted','Actual numeric endpoint verification exposes full subject ranks',r(aa,O)+r(bb,O))
        row(out,3,69+4*i,'adopted','Pure actual historical label without absolute ordinal',f(lo,hi))
    for n in [96,158,259]:row(out,3,n,'adopted','Filled actual historical joint JSON answer',sum((f(*p) for p in labels),[]))
    row(out,3,227,'adopted','Chosen first object comparison Dot=Dot links to actual selected first rank',r('Dot',O))
    row(out,3,228,'adopted','Actual Ivy-second placement mixed with forbidden alphabetical example',r('Ivy',O))
    row(out,3,232,'adopted','Actual first Dot differs from reverse first Rex; chosen Dot rank',r('Dot',O))
    qs5=[('Mae','Dot'),('Ivy','Ray'),('Ray','Kim'),('Ivy','Kim'),('Ray','Mae'),('Rex','Ivy'),('Hal','Ray')];lab5=[('Dot','Mae'),('Ivy','Ray'),('Kim','Ray'),('Ivy','Kim'),('Mae','Ray'),('Ivy','Rex'),('Hal','Ray')]
    later(out,5,qs5,lab5)
    return review(out,jid,'All372 safe segments/system/public H/currentQ/K11 directly read. Init exact to earlier fully read/rendered batch045 source. Actual Dot/Ivy/Hal/Jay/Kim/Mae/Rex/Ray chosen repeatedly; object-aligned numbers, comparison checks Dot=Dot/Ivy-second and all endpoint ranks expanded beyond single pair. No complete subject rank K-entailable, remove all selected absolute indices/full order/numeric verifications. Historical pure labels all public and retained. Current only Rex-right-Ivy public; other pure current claims/joint array extra and removed. No current/future final/reference/raw consulted.')


def last():
    jid='qwen122__1d_n8_en_free_shared_objects__random_03__turn3';source='qwen122__1d_n8_en_free_shared_objects__random_03__turn1';j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());s=json.loads((HERE/'inputs'/(source+'.json')).read_text());assert j['segments'][:len(s['segments'])]==s['segments'] and j['turns'][:5]==s['turns'][:5];a=json.loads((ROOT/'annotations'/(source+'.json')).read_text());out={z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments']}
    later(out,7,[('Kim','Dot'),('Ray','Rex'),('Hal','Kim'),('Jay','Ray'),('Ivy','Mae'),('Rex','Mae'),('Jay','Hal')],[('Dot','Kim'),('Rex','Ray'),('Hal','Kim'),('Jay','Ray'),('Ivy','Mae'),('Mae','Rex'),('Hal','Jay')])
    later(out,9,[('Hal','Mae'),('Dot','Jay'),('Jay','Kim'),('Dot','Rex'),('Mae','Jay'),('Rex','Hal'),('Hal','Dot')],[('Hal','Mae'),('Dot','Jay'),('Jay','Kim'),('Dot','Rex'),('Jay','Mae'),('Hal','Rex'),('Dot','Hal')])
    return review(out,jid,'All474 safe segments/system/public H/currentQ/K26 read, including102 newly added CoT segments and both public history batches. Exact372-segment prior prefix verified to first directly read/rendered case. Reapply enlarged K to all original records: Dot/Ivy/Hal/Rex/Ray complete ranks now entailed; Jay/Kim/Mae ranks contain missing Jay-Kim or Jay-Mae comparisons, removed. Every historical pure label now public. Current Jay-left-Kim and Mae-right-Jay unknown; other pure current labels entailed. Mixed numeric records containing any Jay/Kim/Mae and joint current JSON removed whole. No current/future final/reference/raw consulted.')


if __name__=='__main__':
    for fn in [first,last]:
        c=fn();print(c['id'],'deleted',len(c['deleted_ids']))
