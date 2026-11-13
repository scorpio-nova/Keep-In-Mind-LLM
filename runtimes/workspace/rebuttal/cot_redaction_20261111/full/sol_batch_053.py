"""Last plane-N4 prefix: full safe read;818 init lines previously read, exact match."""
from sol_review import pairs
from sol_batch_008 import row
from sol_batch_009 import review
from sol_batch_036 import r
from sol_batch_027 import literal
from sol_batch_047 import init


def main():
    jid='qwen122__2d_n4_en_free_shared_objects__random_00__turn2';out={};init(out,jid,'qwen122__2d_n4_en_free_shared_objects__random_02__turn2');x=['Dot','Ivy','Hal','Jay'];y=['Hal','Dot','Jay','Ivy']
    for n in [0,1,2,6,7,8,10,16,22,28,29,35,41,46,48,49,50,52,58,64,65,66,67,69,75,80,85,86,89,90,91,92,93,95,96,97,99,100,101,103,119]:row(out,3,n,'generic','Task/bare recall, coordinate convention or unfilled JSON/format/verification header without concrete actual placement')
    for n in [3,42,43,70,71]:row(out,3,n,'adopted','Actual full x order/inequality chain or validity check',pairs('x',x))
    for n in [4,72,73]:row(out,3,n,'adopted','Actual full y order/inequality chain',pairs('y',y))
    for n in [44,45,102]:row(out,3,n,'adopted','Actual full selected x/y orders including reversed-x known-label mapping',pairs('x',x)+pairs('y',y))
    for nums,order,axis in [(range(11,15),x,'x'),(range(17,21),y,'y')]:
        for n,name in zip(nums,order):row(out,3,n,'adopted','Actual chosen single-axis absolute subject rank',r(name,x,y,axis))
    for nums,names in [(range(23,27),['Dot','Ivy','Hal','Jay']),(range(104,108),['Dot','Ivy','Jay','Hal'])]:
        for n,name in zip(nums,names):row(out,3,n,'adopted','Actual chosen two-axis object coordinate',r(name,x,y))
    for n,aa,bb in [(30,'Ivy','Dot'),(36,'Dot','Jay'),(53,'Ivy','Dot'),(59,'Dot','Jay'),(109,'Ivy','Dot'),(114,'Dot','Jay')]:row(out,3,n,'adopted','Actual full numerical endpoint coordinates',r(aa,x,y)+r(bb,x,y))
    for nums,aa,bb in [([31,54,110],'Ivy','Dot'),([37,60,115],'Dot','Jay')]:
        for n in nums:row(out,3,n,'adopted','Actual selected numeric x endpoints/differences expose full x ranks',r(aa,x,y,'x')+r(bb,x,y,'x'))
    for nums,aa,bb in [([32,55,111],'Ivy','Dot'),([38,61,116],'Dot','Jay')]:
        for n in nums:row(out,3,n,'adopted','Actual selected numeric y endpoints/differences expose full y ranks',r(aa,x,y,'y')+r(bb,x,y,'y'))
    for nums,aa,bb,label in [([33,56,78,112],'Ivy','Dot','NE'),([39,62,83,117],'Dot','Jay','SW')]:
        for n in nums:row(out,3,n,'adopted','Pure actual historical diagonal label',literal(aa,bb,label))
    for n,axis,aa,bb in [(76,'x','Dot','Ivy'),(77,'y','Dot','Ivy'),(81,'x','Dot','Jay'),(82,'y','Dot','Jay')]:row(out,3,n,'adopted','Pure symbolic actual coordinate inequality without absolute ordinal',[dict(axis=axis,before=aa,after=bb)])
    row(out,3,87,'adopted','Actual filled historical NE/SW JSON',literal('Ivy','Dot','NE')+literal('Dot','Jay','SW'))
    for ti in [5,7]:
        for n in [0,4,10,17,24,25,26,27,28,30] if ti==7 else [0,4,10,17,24,37,43,50,53,54,55,56,57,59]:row(out,ti,n,'generic','Bare recall/query/check/format header, no concrete actual direction')
        row(out,ti,1,'adopted','Actual full recalled x order',pairs('x',x));row(out,ti,2,'adopted','Actual full recalled y order',pairs('y',y))
        for n,name in zip(range(5,9),['Dot','Ivy','Hal','Jay']):row(out,ti,n,'adopted','Actual recalled full object coordinates',r(name,x,y))
    for n,name in [(11,'Hal'),(12,'Ivy'),(18,'Jay'),(19,'Ivy')]:row(out,5,n,'adopted','Actual selected endpoint coordinates',r(name,x,y))
    for n,aa,bb,axis in [(13,'Hal','Ivy','x'),(14,'Hal','Ivy','y'),(20,'Jay','Ivy','x'),(21,'Jay','Ivy','y'),(39,'Hal','Ivy','x'),(40,'Hal','Ivy','y'),(45,'Jay','Ivy','x'),(46,'Jay','Ivy','y')]:row(out,5,n,'adopted','Actual numeric selected axis endpoint ranks',r(aa,x,y,axis)+r(bb,x,y,axis))
    for n,aa in [(15,'Hal'),(22,'Jay'),(41,'Hal'),(47,'Jay')]:row(out,5,n,'adopted','Pure actual historical SE direction',literal(aa,'Ivy','SE'))
    row(out,5,25,'adopted','Actually repeats full selected bottom-top order',pairs('y',y))
    for n,name in zip(range(26,30),y):row(out,5,n,'adopted','Actual chosen y rank',r(name,x,y,'y'))
    row(out,5,31,'adopted','Actually repeats full selected left-right order',pairs('x',x))
    for n,name in zip(range(32,36),x):row(out,5,n,'adopted','Actual chosen x rank',r(name,x,y,'x'))
    for n,aa in [(38,'Hal'),(44,'Jay')]:row(out,5,n,'adopted','Actual numerical full endpoint verification',r(aa,x,y)+r('Ivy',x,y))
    for n in [49,51]:row(out,5,n,'adopted','Actual historical both-SE/joint filled JSON',literal('Hal','Ivy','SE')+literal('Jay','Ivy','SE'))
    for n,name in [(11,'Dot'),(12,'Hal'),(18,'Hal'),(19,'Jay')]:row(out,7,n,'adopted','Actual selected endpoint coordinates',r(name,x,y))
    for n,aa,bb,axis in [(13,'Dot','Hal','x'),(14,'Dot','Hal','y'),(20,'Hal','Jay','x'),(21,'Hal','Jay','y')]:row(out,7,n,'adopted','Actual numeric axis endpoint rank calculation',r(aa,x,y,axis)+r(bb,x,y,axis))
    row(out,7,15,'adopted','Pure current Dot/Hal NW contains unknown Hal-before-Dot y',literal('Dot','Hal','NW'))
    row(out,7,22,'adopted','Pure current Hal/Jay SW contains unknown x and y',literal('Hal','Jay','SW'))
    return review(out,jid,'All993 safe segments/system/public H/currentQ/K9 read,818 original init segments exact to previously fully read/rendered batch043/049 source;175 new segments fully directly read. Actual x Dot/Ivy/Hal/Jay and y Hal/Dot/Jay/Ivy. Ivy full two-axis rank is entailed and retained; Dot x-only rank also public, mixed Dot y unknown removed. Pure symbolic K inequalities and historical NE/SW then SE/SE labels retained; whole x/y orders and every numeric mixed record exposing unknown Hal/Jay x or Hal/Dot/Hal/Jay y deleted. Current Dot/Hal NW and Hal/Jay SW each contain unknown direction, removed. No current/future final/reference/raw consulted.')


if __name__=='__main__':
    c=main();print(c['id'],'deleted',len(c['deleted_ids']))
