"""Case-specific serialization after direct semantic reading of three prefixes."""
import json
from sol_review import HERE, record, pairs, subject_rank
from sol_batch_007 import init_decisions, decision, ORDER, qwen4


def rank(name):
    return subject_rank('x', name, ORDER)


def pair(a, b):
    lo, hi = (a, b) if ORDER.index(a) < ORDER.index(b) else (b, a)
    return [dict(axis='x', before=lo, after=hi)]


def row(out, turn, line, kind, reason, relations=None):
    key = f't{turn}_l{line}'
    assert key not in out
    out[key] = decision(kind, reason, relations) if relations is not None else decision(kind, reason)


def build(branch, batch):
    jid = f'qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_{branch:02d}__turn{batch}'
    job = json.loads((HERE / 'inputs' / (jid + '.json')).read_text())
    parent = json.loads((HERE / 'inputs/qwen3-4b-thinking__1d_n8_en_free_shared_objects__random_04__turn0.json').read_text())
    assert [s for s in job['segments'] if s['turn'] == 1] == [s for s in parent['segments'] if s['turn'] == 1]
    out = init_decisions()
    if branch == 4:
        # Historical query CoT is exactly the fully read prior Sol prefix.
        previous = json.loads((HERE / 'sol_review_20261112/annotations' / (parent['id'] + '.json')).read_text())
        old = {s['id']: s for s in parent['segments']}
        for seg in job['segments']:
            if seg['turn'] == 3:
                assert seg == old[seg['id']]
        out.update({s['id']: {k: v for k, v in s.items() if k != 'id'} for s in previous['segments'] if s['id'].startswith('t3_')})
        for n in [0,11,22,24,26,30,34,38,42,46,50,54,64,66,68,76]:
            row(out,5,n,'generic','Bare recall, query identifier, or answer-format deliberation without a selected relation')
        for numbers in [range(2,10),range(13,21)]:
            for n,name in zip(numbers,ORDER): row(out,5,n,'adopted','Actual chosen ordinal position linked to full order',rank(name))
        queries=[('Mae','Hal'),('Ivy','Rex'),('Mae','Ray'),('Jay','Rex'),('Rex','Ray'),('Jay','Kim'),('Dot','Rex')]
        for (a,b),n1,n2,n3 in zip(queries,[28,32,36,40,44,48,52],range(56,63),range(69,76)):
            for n in [n1,n2]: row(out,5,n,'adopted','Numeric justification exposes selected absolute ranks beyond the pair',rank(a)+rank(b))
            row(out,5,n3,'adopted','Definite CoT answer record; retain only if its pure pair fact is in historical K',pair(a,b))
    elif branch == 1:
        for n in [0,2,4,6,10,21,25,27,45,47,51,55,59,63,67,71,75,91,93,95,97,113,115,123,125,127,129,131,139,141]:
            row(out,3,n,'generic','Neutral recall/query/formatting or alphabetic forbidden example; line93 is an if-then label definition, not an asserted position')
        row(out,3,8,'adopted','Definite selected full permutation',pairs('x',ORDER))
        row(out,3,23,'adopted','Chosen Dot-first/Ivy-second prefix compared against forbidden examples',rank('Dot')+rank('Ivy'))
        for numbers in [range(12,20),range(29,45,2)]:
            for n,name in zip(numbers,ORDER): row(out,3,n,'adopted','Explicit selected ordinal table',rank(name))
        queries=[('Ray','Jay'),('Hal','Dot'),('Kim','Ivy'),('Rex','Ivy'),('Hal','Mae'),('Hal','Ray'),('Ray','Ivy')]
        for (a,b),n1,n2,n3,n4 in zip(queries,[49,53,57,61,65,69,73],range(77,91,2),range(99,113,2),range(116,123)):
            for n in [n1,n2,n3]: row(out,3,n,'adopted','Selected numeric ranks and resulting answer used as definite premises',rank(a)+rank(b))
            row(out,3,n4,'adopted','Definite CoT JSON answer record',pair(a,b))
        for n,a,b in [(133,'Hal','Mae'),(135,'Hal','Ray'),(137,'Ray','Ivy')]:
            row(out,3,n,'adopted','Repeated selected-rank justification',rank(a)+rank(b))
    else:
        assert branch==2 and batch==0
        for n in [0,2,4,6,8,10,21,25,27,29,33,35,53,55,59,63,67,71,75,79,83,99,115,117,119,127,129,131,133,141]:
            row(out,3,n,'generic','Task reasoning, query identity, nonselected alphabetical example, bare header or format instruction')
        row(out,3,23,'adopted','Full chosen permutation with explicit numeric positions',pairs('x',ORDER))
        row(out,3,31,'adopted','After Dot comes Ivy in chosen order; selected initial positions linked to the full table',rank('Dot')+rank('Ivy'))
        for numbers in [range(12,20),range(37,53,2)]:
            for n,name in zip(numbers,ORDER): row(out,3,n,'adopted','Selected position table, actually adopted despite earlier tentative recall wording',rank(name))
        queries=[('Jay','Ivy'),('Jay','Dot'),('Jay','Rex'),('Jay','Kim'),('Rex','Hal'),('Kim','Mae'),('Rex','Dot')]
        for (a,b),n1,n2,n3,n4 in zip(queries,[57,61,65,69,73,77,81],range(85,99,2),range(101,115,2),range(120,127)):
            for n in [n1,n3]: row(out,3,n,'adopted','Actual numeric rank reasoning',rank(a)+rank(b))
            for n in [n2,n4]: row(out,3,n,'adopted','Definite pair answer record, resolved through query ID',pair(a,b))
        for n,a,b in [(135,'Jay','Kim'),(137,'Kim','Mae'),(139,'Rex','Dot')]:
            row(out,3,n,'adopted','Repeated numeric position verification',rank(a)+rank(b))
    return record(jid,out,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=True,current_or_future_response_consulted=False,
        reason='Complete public history, K and all current/prior CoT read. Shared init was fully read and verified byte-equivalent at segment level. Only chosen Dot/Ivy/Hal/Jay/Kim/Ray/Mae/Rex world is adopted; alpha/reverse examples and unchosen swap/Mae-first plans retained. Numeric ranks expand all subject comparisons, mixed extra lines deleted whole. Turn1 historical JSON answers retain K facts, while numeric premises still expose additional unknown ranks. Branch01 line93 is a genuine conditional label explanation with no unconditional relationship assertion. Same assistant review, no independent checker.',
        evidence_notes=['Current/future final responses and reference/raw files not consulted.','Exact historical segment identities verified before reusing hand-written annotations; current K always re-applied.','Post-render reread is separately recorded after rendering.']))


if __name__=='__main__':
    for branch,batch in [(1,0),(4,1),(2,0)]:
        c=build(branch,batch)
        print(c['id'],'deleted',len(c['deleted_ids']))
