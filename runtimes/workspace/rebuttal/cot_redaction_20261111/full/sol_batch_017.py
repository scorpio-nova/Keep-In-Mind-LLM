"""Full semantic read of long Qwen4 two-dimensional N4 initial prefix."""
import json
from sol_review import HERE, pairs, subject_rank
from sol_batch_008 import row
from sol_batch_009 import review

X=['Dot','Ivy','Hal','Jay']
Y=['Ivy','Dot','Jay','Hal']


def r(name,axes='xy'):
    return sum((subject_rank(axis,name,X if axis=='x' else Y) for axis in axes),[])


def rel(a,b):
    out=[]
    for axis,order in [('x',X),('y',Y)]:
        lo,hi=(a,b) if order.index(a)<order.index(b) else (b,a)
        out.append(dict(axis=axis,before=lo,after=hi))
    return out


def build():
    jid='qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_02__turn0';job=json.loads((HERE/'inputs'/(jid+'.json')).read_text());assert job['closure']['facts']==[];out={}
    generic=[*range(0,60,2),*range(66,150,2),150,166,168,170,176,178,180,182,194,196,202,206,208,210,212,214,216,228,230,232,246,258,260,264,270,284,292,294,304,306,308,316,*range(318,534,2),536,538]
    for n in generic:row(out,1,n,'generic','Task, prohibited alphabetical example, anonymous coordinate inventory or format/header')
    for n in [60,62,64,152,154,156,158,160,162,164,172,174,184,186,188,190,192]:
        row(out,1,n,'candidate','Coordinate draft explicitly invalidated for diagonal/forbidden alphabetical x-order')
    for n in [198,200,204,218,220,222,224,226,266,280,282,286,310]:
        row(out,1,n,'adopted','Chosen x-order, its ordinal table, or actual selected-order reversal',pairs('x',X))
    for n in [242,244,248,250,268,288,290,312]:row(out,1,n,'adopted','Chosen y-order mixed with quoted prohibited alphabetic comparison',pairs('y',Y))
    for n in [252,254,256,296,298,300,302,314,534]:row(out,1,n,'adopted','Both chosen orders or their explicit reversals encode selected world',pairs('x',X)+pairs('y',Y))
    for n,name in [(234,'Dot'),(236,'Ivy'),(238,'Hal'),(240,'Jay')]:row(out,1,n,'adopted','Chosen numeric y-coordinate linked to full y table',r(name,'y'))
    row(out,1,262,'adopted','Chosen Ivy two-axis coordinate and linked ordinal',r('Ivy'))
    for n,name in [(272,'Dot'),(274,'Ivy'),(276,'Hal'),(278,'Jay')]:row(out,1,n,'adopted','Final chosen coordinates used throughout current query',r(name))
    for n in [0,2,9,11,15,22,31,33,37,39,41,42,45,47,49]:row(out,3,n,'generic','Bare recall/query/format transition or general Cartesian definition')
    for n,name in zip(range(4,8),X):row(out,3,n,'adopted','Actual remembered subject coordinates',r(name))
    for n,a,b in [(13,'Ivy','Hal'),(24,'Dot','Ivy'),(34,'Ivy','Hal'),(35,'Ivy','Dot')]:
        row(out,3,n,'adopted','Explicit selected endpoint coordinates plus calculation',r(a)+r(b))
    for n,a,b,axis in [(17,'Hal','Ivy','x'),(18,'Hal','Ivy','y'),(26,'Dot','Ivy','x'),(27,'Dot','Ivy','y')]:
        row(out,3,n,'adopted','Numeric single-axis comparison reveals linked absolute ranks',r(a,axis)+r(b,axis))
    for n,a,b in [(20,'Hal','Ivy'),(29,'Dot','Ivy'),(43,'Hal','Ivy'),(44,'Dot','Ivy')]:row(out,3,n,'adopted','Definite CoT answer pair, including JSON records',rel(a,b))
    return review(out,jid,'All270 init and31 current CoT segments plus complete public init/current query read. Explicitly invalidated diagonal/alpha-x coordinate drafts remain candidates. Actual adopted x Dot/Ivy/Hal/Jay and y Ivy/Dot/Jay/Hal selected later and repeatedly validated; remove all selected orders/ranks/coordinates and actual-order reversals/negative comparisons, including mixed alphabetic/selected comparisons. Pure forbidden alpha examples and long acknowledgment formatting stay. K empty; no adopted fact retained. No current/future final response consulted.')


if __name__=='__main__':
    c=build();print(c['id'],'deleted',len(c['deleted_ids']))
