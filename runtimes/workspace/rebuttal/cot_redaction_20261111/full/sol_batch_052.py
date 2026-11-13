"""Last line-N8 branch00: two actually used permutations remain distinct."""
from sol_review import pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_047 import init


def f(a,b):return [dict(axis='x',before=a,after=b)]


def main():
    jid='qwen122__1d_n8_en_free_shared_objects__random_00__turn2';out={};init(out,jid,'qwen122__1d_n8_en_free_shared_objects__random_02__turn2')
    old=['Dot','Ivy','Hal','Jay','Kim','Mae','Rex','Ray'];new=['Dot','Ivy','Hal','Jay','Kim','Mae','Ray','Rex']
    generic=[0,2,4,6,8,10,11,12,14,16,18,20,21,22,23,24,26,27,28,29,30,31,33,34,35,37,38,39,40,42,44,54,63,64,67,68,70,71,72,73,75,76,78,80,98,99,100,101,102,104,105,106,107,108,109,110,111,112,113,114,116,117,118,121,130,132,135,145,146,149,150,151,153,163,165,168,169,170,171,173,174,175,177,178,179,182,200,202,203,204,205,206,207,208,209,210,211,212,213,214,216,218,219,221,230,233,234,235,237]
    for n in generic:row(out,3,n,'generic','Task/scope/format deliberation, forbidden example, anonymous domain or bare check/recall header without concrete placement')
    for n in [43,65,79,120]:row(out,3,n,'adopted','Initial actually used full permutation, later Ray/Rex swapped; preserve original contradictory chosen evidence',pairs('x',old))
    row(out,3,66,'adopted','Actual chosen Ivy-before-Hal in validity check',f('Ivy','Hal'))
    for nums in [range(45,53),range(81,89)]:
        for n,name in zip(nums,old):row(out,3,n,'adopted','Initial actual full subject index',r(name,old))
    qs=[('Jay','Hal'),('Ray','Jay'),('Ray','Rex'),('Kim','Jay'),('Hal','Rex'),('Ray','Kim'),('Mae','Hal')]
    oldlabs=[('Hal','Jay'),('Jay','Ray'),('Rex','Ray'),('Jay','Kim'),('Hal','Rex'),('Kim','Ray'),('Hal','Mae')]
    labs=[('Hal','Jay'),('Jay','Ray'),('Ray','Rex'),('Jay','Kim'),('Hal','Rex'),('Kim','Ray'),('Hal','Mae')]
    for i,((aa,bb),p) in enumerate(zip(qs,oldlabs)):
        for n in [55+i,90+i]:row(out,3,n,'adopted','Initial actual numeric endpoint full indices',r(aa,old)+r(bb,old))
        row(out,3,122+i,'adopted','Initial actual pure pair direction, including contrary Rex-before-Ray',f(*p))
    row(out,3,131,'adopted','Actual six-RIGHT one-LEFT count linked to preceding seven answers; includes contrary Ray/Rex relation',sum((f(*p) for p in oldlabs),[]))
    for n in [133,134,147,148,181]:row(out,3,n,'adopted','Actually changes Ray/Rex and accepts new full order; difference-from-alpha swap tied to known label list also encodes full arrangement',pairs('x',new))
    for nums in [range(136,144),range(183,191)]:
        for n,name in zip(nums,new):row(out,3,n,'adopted','Revised actually used absolute subject index',r(name,new))
    for i,((aa,bb),p) in enumerate(zip(qs,labs)):
        for n in [154+i,192+i]:row(out,3,n,'adopted','New actual numeric endpoint full indices',r(aa,new)+r(bb,new))
        row(out,3,222+i,'adopted','Pure actual corrected historical query-ID direction',f(*p))
    for n in [162,166,231]:row(out,3,n,'adopted','Actual corrected joint historical answer in ordered labels/JSON',sum((f(*p) for p in labs),[]))
    qs5=[('Mae','Jay'),('Dot','Ray'),('Ray','Ivy'),('Kim','Rex'),('Ivy','Hal'),('Jay','Dot'),('Rex','Ivy')];lab5=[('Jay','Mae'),('Dot','Ray'),('Ivy','Ray'),('Kim','Rex'),('Ivy','Hal'),('Dot','Jay'),('Ivy','Rex')]
    qs7=[('Kim','Dot'),('Rex','Jay'),('Kim','Ivy'),('Mae','Ray'),('Jay','Ivy'),('Kim','Hal'),('Rex','Mae')];lab7=[('Dot','Kim'),('Jay','Rex'),('Ivy','Kim'),('Mae','Ray'),('Ivy','Jay'),('Hal','Kim'),('Mae','Rex')]
    for ti,queries,labels in [(5,qs5,lab5),(7,qs7,lab7)]:
        for n in [0,2,12,21,23,32,35,36,37,38,39,40,43,52,53] if ti==5 else [0,2,12,21,23,32,35,36,37,38,39,40,43,52,61,62]:row(out,ti,n,'generic','Task, anonymous index/header, consistency/format planning without concrete selected relation')
        for n in [1,42]:row(out,ti,n,'adopted','Actual recalled complete new selected order',pairs('x',new))
        for n,name in zip(range(3,11),new):row(out,ti,n,'adopted','Actual absolute selected index',r(name,new))
        for i,((aa,bb),p) in enumerate(zip(queries,labels)):
            row(out,ti,13+i,'adopted','Actual numeric endpoint calculation exposes full ranks',r(aa,new)+r(bb,new))
            row(out,ti,24+i,'adopted','Pure actual historical/current query-ID direction',f(*p))
        row(out,ti,33,'adopted','Actual filled joint historical/current JSON',sum((f(*p) for p in labels),[]))
        for i,(aa,bb) in enumerate(qs):row(out,ti,44+i,'adopted','Historical numerical consistency check exposes full selected endpoint ranks',r(aa,new)+r(bb,new))
        if ti==7:
            for i,(aa,bb) in enumerate(qs5):row(out,ti,53+i,'adopted','Previous-batch numerical consistency check exposes full selected endpoint ranks',r(aa,new)+r(bb,new))
    return review(out,jid,'All373 safe segments/system/full public H/currentQ/K23 directly read. Init exact to fully read/rendered batch045 source. Initial actual Dot/Ivy/Hal/Jay/Kim/Mae/Rex/Ray world then explicitly swaps Ray/Rex to Dot/Ivy/Hal/Jay/Kim/Mae/Ray/Rex; both actual worlds remain evidence, no silent overwrite or treating old one as unused candidate. K says Ray-before-Rex, so contrary old pure Rex-before-Ray and six-RIGHT one-LEFT count removed. Only Jay complete rank entailed; all other ordinal/full-order/numeric mixed records extra. All actual pure historical corrected labels public. Current Kim-right-Dot, Rex-right-Jay, Kim-right-Ivy, Jay-right-Ivy, Kim-right-Hal known retained; Mae-before-Ray/Rex unknown removed, including whole current joint JSON. No current/future final/reference/raw consulted.')


if __name__=='__main__':
    c=main();print(c['id'],'deleted',len(c['deleted_ids']))
