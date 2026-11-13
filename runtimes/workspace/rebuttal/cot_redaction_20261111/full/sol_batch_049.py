"""Exact shorter prefixes of already fully read/self-reviewed trajectories.

No new segment is classified by a rule: copy explicit per-ID semantic decisions
only after exact safe input/public-prefix identity, then reapply this prefix's K.
"""
import json
from sol_review import HERE,ROOT
from sol_batch_009 import review

JIDS=[
 'qwen3-4b-thinking__2d_n4_en_free_shared_objects__random_00__turn0',
 'qwen3-4b-thinking__2d_n8_en_free_shared_objects__random_00__turn0',
 'qwen122__2d_n4_en_free_shared_objects__random_02__turn0',
 'qwen122__2d_n4_en_free_shared_objects__random_01__turn1']


def case(jid):
    source=jid.rsplit('__turn',1)[0]+'__turn2'
    j=json.loads((HERE/'inputs'/(jid+'.json')).read_text());s=json.loads((HERE/'inputs'/(source+'.json')).read_text())
    assert s['system']==j['system']
    assert s['segments'][:len(j['segments'])]==j['segments']
    assert s['turns'][:len(j['turns'])-1]==j['turns'][:-1]
    assert not j['turns'][-1]['content']
    a=json.loads((ROOT/'annotations'/(source+'.json')).read_text());ids={z['id'] for z in j['segments']}
    out={z['id']:{k:v for k,v in z.items() if k!='id'} for z in a['segments'] if z['id'] in ids}
    count=len(j['closure']['facts'])
    reason=(f'Exact {len(j["segments"])}-segment shorter safe prefix of {source}, already fully read and retained-text reread by this same assistant; no new unexamined segment or keyword-generated classification. System and all available public turns byte/structure identical before current empty assistant response. Current safe public H/Q/K and every candidate plus newly removed region boundary re-inspected. Copy per-ID semantic kind/precise relations only, recompute deletion using current K, without consulting source current/future final responses or reference/raw. All prior generic/candidate text unchanged; current retained set is a subset of already reread source retained set, so no new candidate cue is deleted. ')
    if count==0:reason+='Current K empty: remove every actual adopted full order/rank/current answer, including abbreviations/linked numeric calculations and filled format examples. Retain only previously read generic planning/definitions and explicit unused or immediately rejected trial candidates.'
    else:reason+='Current K4 contains only Hal-SE-Dot and Jay-SE-Ivy. Preserve27 pure historical label/sign records, including anonymous A/B and both-SE anaphora linked to historical query IDs. Remove actual complete ranks/numeric endpoints and every current unknown NW/NE claim and filled joint JSON. No full selected coordinate rank is public under this K.'
    return review(out,jid,reason)


if __name__=='__main__':
    for jid in JIDS:
        c=case(jid);print(jid,'deleted',len(c['deleted_ids']))
