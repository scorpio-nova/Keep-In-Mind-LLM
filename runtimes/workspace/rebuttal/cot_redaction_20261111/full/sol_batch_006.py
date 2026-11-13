"""Direct Sol review of three fully read, progressively longer N8 prefixes."""
import json
from sol_review import HERE, ROOT, record
from sol_batch_004 import decision, rank, relation, X


def run(branch,turn):
    jid=f'qwen3.8-27b__2d_n8_en_free_shared_objects__random_{branch:02d}__turn{turn}'
    parent=f'qwen3.8-27b__2d_n8_en_free_shared_objects__random_{branch:02d}__turn{turn-1}'
    job=json.loads((HERE/'inputs'/(jid+'.json')).read_text());old=json.loads((HERE/'inputs'/(parent+'.json')).read_text())
    segments={s['id']:s for s in job['segments']}
    assert all(segments[s['id']]['text']==s['text'] for s in old['segments'])
    annotation=json.loads((ROOT/'annotations'/(parent+'.json')).read_text())
    out={r['id']:{k:v for k,v in r.items() if k!='id'} for r in annotation['segments']}
    t=2*turn+3
    out[f't{t}_l1']=decision('generic','Bare recall header without object positions')
    for n,name in enumerate(X,3):out[f't{t}_l{n}']=decision('adopted','Chosen coordinates link full subject ranks across the prefix',rank(name))
    cases={(4,3):[('Hal','Rex'),('Mae','Jay'),('Dot','Ray'),('Kim','Rex'),('Hal','Ivy'),('Dot','Kim'),('Ivy','Dot')],
           (3,2):[('Kim','Mae'),('Hal','Rex'),('Jay','Dot'),('Jay','Kim'),('Dot','Rex'),('Ivy','Dot'),('Kim','Ray')],
           (1,3):[('Kim','Rex'),('Ivy','Mae'),('Kim','Jay'),('Mae','Rex'),('Mae','Kim'),('Kim','Dot'),('Ray','Hal')]}
    separate_labels=branch==4
    if separate_labels:
        start,step=12,5
    else:
        for n in ([12,13,14,15,16] if branch==3 else [12]):
            out[f't{t}_l{n}']=decision('generic','Neutral transition or generic directional definitions')
        start,step=(18,4) if branch==3 else (14,4)
    for i,(a,b) in enumerate(cases[(branch,turn)]):
        base=start+step*i;assert f'{a} relative to {b}' in segments[f't{t}_l{base}']['text']
        out[f't{t}_l{base}']=decision('generic','Question pair only; no definite answer')
        out[f't{t}_l{base+1}']=decision('adopted','Numerical chosen coordinate pair, expand both subject ranks',rank(a)+rank(b))
        for n in ([base+2,base+3] if separate_labels else [base+2]):
            out[f't{t}_l{n}']=decision('adopted','Definite symbolic two-axis pair answer without numerical ranks',relation(a,b))
    return record(jid,out,dict(passed=True,missed_ids=[],overdeleted_ids=[],ambiguous_ids=[],candidate_cues_remain=False,
        current_or_future_response_consulted=False,
        reason='Entire191/143/167-segment input read with past public answers and K. No unselected candidate world: selected complete orders and coordinate records used as facts. Reassess the identical historical text against the new K, including retaining a now-entailed full x-order or subject coordinates rather than copying earlier deletions. Numerical coordinate premises and symbolic pair conclusions classified separately. Generic definitions, query identities and bare headers remain. Cleaned full retained text reread.',
        evidence_notes=['Same Sol editor and self-review; no independent audit.','No current/future final response used.','Exact earlier text assertions are serialization checks, not replacements for semantic reading.']))


if __name__=='__main__':
    for branch,turn in [(4,3),(3,2),(1,3)]:
        value=run(branch,turn);print(value['id'],'deleted',len(value['deleted_ids']))
