"""One explicit verifier-key schema normalization, followed by independent audit."""
from pathlib import Path
import json
import sys
import time
import semantic_global_v2 as semantic
from core import apply_annotations, write
HERE=Path(__file__).resolve().parent
jid=sys.argv[1]
ledger=HERE/'checker_key_recovery'/(jid+'.json')
if ledger.exists():
    raise RuntimeError('Recovery already claimed; never reset attempts')
write(ledger,dict(phase='started',at=time.time(),id=jid))
try:
    job=json.loads((HERE/'inputs'/(jid+'.json')).read_text())
    original=json.loads((HERE/'semantic_responses/checker'/(jid+'.json')).read_text())['parsed']
    expected={'passed','missed_ids','overdeleted_ids','candidate_cues_remain','ambiguous_ids','reason'}
    assert set(original)==(expected-{'overdeleted_ids'})|{'overdeletion_ids'}
    normalized=dict(original)
    normalized['overdeleted_ids']=normalized.pop('overdeletion_ids')
    semantic.validate_check(normalized,job)
    write(HERE/'checker_key_source'/(jid+'.json'),dict(original=original,normalized=normalized,rule='Rename sole overdeletion_ids field to overdeleted_ids; all values unchanged'))
    annotation=json.loads((HERE/'semantic_responses/editor'/(jid+'.json')).read_text())['parsed']
    cleaned=apply_annotations(job,annotation)
    assert not (HERE/'requests/rechecker'/jid).exists(), 'Existing semantic correction must not be repeated'
    if not normalized['passed'] and (normalized['missed_ids'] or normalized['overdeleted_ids']):
        cleaned=semantic.repair_once(job,cleaned,normalized)
    payload=semantic.context(job)
    payload['cleaned_cots']=[dict(turn=i,text=t.get('thinking')) for i,t in enumerate(cleaned['turns']) if t['role']=='assistant']
    verdict=semantic.call(jid,'checker_key_confirmation',(HERE/'checker_prompt.txt').read_text(),payload)
    passed=semantic.validate_check(verdict,job)
    cleaned.update(id=jid,model=job['model'],status='passed' if passed else 'audit_failed',semantic_check=verdict,checker_key_schema_recovery=True,temperature='provider_default_omitted',output_length='provider_default_omitted')
    target=HERE/'cleaned'/(jid+'.json')
    prior=json.loads(target.read_text())
    assert prior['status']=='annotation_error'
    write(HERE/'pre_checker_key_repair'/target.name,prior)
    write(target,cleaned)
    write(ledger,dict(phase='settled',status=cleaned['status'],at=time.time(),id=jid,sync='Active driver_v5 content hash synchronization'))
except Exception as exc:
    write(ledger,dict(phase='failed',error=repr(exc),at=time.time(),id=jid))
    raise
