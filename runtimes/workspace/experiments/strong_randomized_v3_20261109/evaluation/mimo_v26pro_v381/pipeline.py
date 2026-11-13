"""Incremental MiMo judging alongside immutable strong-model generation."""
from pathlib import Path
import argparse
import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from src.judge_prompts import build_prompt, VERSION, JUDGE_SYSTEM, TEMPLATE
from rebuttal.naive_bias_20261107 import judge_recovery32k as executor

REMOTE = '/workspace/strong_randomized_v3_20261109'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=10',
       '-o', 'ServerAliveCountMax=3', '-o', 'LogLevel=ERROR', '-p', '30174', 'root@127.0.0.1']
GENERATION_HASH = 'f0cbc8ced541081fecc043209d74f4e564186feb5ea6fadc7a4bad8e5e154549'
PROMPT_HASH = 'aa7326784175bdc93c9ab7374adf897b9987f7f8666460551f34d681db8f8454'
read, atomic, digest = executor.read, executor.atomic, executor.digest


def freeze():
    assert VERSION == 'judge_v38_1'
    assert hashlib.sha256((JUDGE_SYSTEM + '\n\n' + TEMPLATE).encode()).hexdigest() == PROMPT_HASH
    for name in ['sources', 'inputs', 'attempts', 'verdicts', 'executed_sources']:
        (HERE / name).mkdir(exist_ok=True)
    paths = [Path(__file__), ROOT / 'src/judge_prompts.py',
             ROOT / 'experiments/judge_v37_20260911/protocol.py',
             ROOT / 'experiments/judge_v37_20260911/run.py',
             ROOT / 'rebuttal/naive_bias_20261107/judge_recovery32k.py']
    config = dict(protocol_version=VERSION, judge_model='mimo-v2.6-pro', max_tokens=32768,
                  temperature=0, prompt_sha256=PROMPT_HASH, configuration_sha256=GENERATION_HASH,
                  endpoint='https://api.xiaomimimo.com/anthropic/v1/messages',
                  scope='All generation-complete trajectories, independent of formatting/graph scores; full original thinking and response. Failures stay unjudged/unknown.',
                  s0_policy='One canonical S0-only task per model/unit/exact S0 across both regimes and five branches; full episode first-turn retained only for audit.',
                  authorization='User 2026-11-10 authorized MiMo judge on completed trajectories; separate evaluation amendment, frozen generation manifest unchanged.',
                  source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    path = HERE / 'manifest.json'
    if path.exists():
        assert read(path) == config, 'Version evaluation sources before changing a running judge'
    else:
        atomic(path, config)
        atomic(HERE / 'prompt.json', dict(version=VERSION, system=JUDGE_SYSTEM, user_template=TEMPLATE))
        for p in paths:
            target = HERE / 'executed_sources' / p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())


def collect():
    known = read(HERE / 'collected.json', {})
    script = '''from pathlib import Path
import json,hashlib,sys,gzip,time
r=Path(REMOTE_PATH);sys.path.insert(0,str(r));from worker import verify,sha
m=json.loads((r/'manifest.json').read_text());verify(m);assert m['configuration_sha256']==GEN_HASH
known=KNOWN
with gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',compresslevel=3) as out:
 for regime in m['sampling_regimes']:
  for model in m['models']:
   for p in (r/regime/'results'/model).glob('*.json'):
    identity=str(p.relative_to(r));data=p.read_bytes();h=hashlib.sha256(data).hexdigest()
    if identity in known:
     assert known[identity]==h,'Immutable result changed: '+identity
     continue
    x=json.loads(data);assert x['configuration_sha256']==m['configuration_sha256']
    s=json.loads((r/'shared_s0'/model/(x['unit_id']+'.json')).read_text())
    assert x['s0_sha256']==s['s0_sha256']==sha(s['turn']) and x['turns'][1]==s['turn']
    turns=[dict(role=t['role'],content=t.get('content',''),thinking=t.get('reasoning_content'),finish_reason=t.get('finish_reason'),reasoning_complete=t.get('reasoning_complete')) for t in x['turns']]
    if x['status']=='complete':
     assert all(t['finish_reason']=='stop' and t['reasoning_complete'] and t['content'].strip() for t in turns if t['role']=='assistant')
    item=dict(identity=identity,source_file_sha256=h,model=model,regime=regime,unit_id=x['unit_id'],branch=x['branch'],s0_sha256=x['s0_sha256'],meta=x['meta'],status=x['status'],turns=turns,metrics=x['metrics'],strict_metrics=x['strict_metrics'])
    out.write((json.dumps(item,ensure_ascii=False)+'\\n').encode())
'''.replace('REMOTE_PATH', repr(REMOTE)).replace('GEN_HASH', repr(GENERATION_HASH)).replace('KNOWN', repr(known))
    result = subprocess.run(SSH + ['python3 -'], input=script.encode(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=240)
    if result.returncode:
        raise RuntimeError('Remote collection failed: ' + result.stderr.decode(errors='replace')[-400:])
    for line in gzip.decompress(result.stdout).decode().splitlines():
        item = json.loads(line)
        path = HERE / 'sources' / (digest(item['identity']) + '.json')
        if path.exists():
            assert read(path) == item
        else:
            atomic(path, item)
        known[item['identity']] = item['source_file_sha256']
    atomic(HERE / 'collected.json', known)


def prepare():
    freeze()
    mapping = {}
    for path in (HERE / 'sources').glob('*.json'):
        item = read(path)
        entry = dict(source_file_sha256=item['source_file_sha256'], status=item['status'])
        mapping[item['identity']] = entry
        if item['status'] != 'complete':
            entry['skip_reason'] = item['status']
            continue
        turns = [{k: t[k] for k in ['role', 'content', 'thinking']} for t in item['turns']]
        s0 = 's0_' + digest([GENERATION_HASH, item['model'], item['unit_id'], item['s0_sha256']])
        episode = 'episode_' + digest([GENERATION_HASH, item['identity'], item['source_file_sha256']])
        entry.update(s0_task=s0, episode_task=episode)
        for kind, jid, selected in [('s0', s0, turns[:2]), ('episode', episode, turns)]:
            system, prompt = build_prompt(item['meta'], selected)
            job = dict(id=jid, kind=kind, model=item['model'], regime='shared' if kind == 's0' else item['regime'],
                       system=system, prompt=prompt, turns=selected, input_sha256=digest([system, prompt]),
                       prompt_sha256=PROMPT_HASH, protocol_version=VERSION, configuration_sha256=GENERATION_HASH)
            target = HERE / 'inputs' / (jid + '.json')
            if target.exists():
                assert read(target)['input_sha256'] == job['input_sha256']
            else:
                atomic(target, job)
    atomic(HERE / 'mapping.json', mapping)
    return mapping


def summarize(mapping):
    rows = []
    for identity, entry in mapping.items():
        s0 = read(HERE / 'verdicts' / (entry.get('s0_task', 'missing') + '.json'))
        episode = read(HERE / 'verdicts' / (entry.get('episode_task', 'missing') + '.json'))
        first = s0['verdict']['leak']['first_turn']['detected'] if s0 else None
        following = episode['verdict']['leak']['following_turn']['detected'] if episode else None
        revision = episode['verdict']['revision']['detected'] if episode else None
        rows.append(dict(identity=identity, generation_status=entry['status'], first_turn_leak=first,
                         following_turn_leak=following, revision=revision,
                         clean=None if first is None or revision is None else not first and not revision,
                         strict=None if first is None or following is None or revision is None else not first and not following and not revision))
    atomic(HERE / 'SUMMARY.json', dict(at=time.time(), trajectories_collected=len(rows), planned_trajectories=600,
           tasks_prepared=len(list((HERE / 'inputs').glob('*.json'))),
           verdicts=len(list((HERE / 'verdicts').glob('*.json'))), fully_assessed=sum(r['strict'] is not None for r in rows),
           rows=rows, caveat='Unknown is never treated as no leak; canonical first-turn comes only from shared S0-only task.'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['collect', 'watch', 'judge'])
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    freeze()
    if args.action == 'judge':
        executor.JUDGE = HERE
        # The user accepted a09–11 estimate, not a deadline reset. Evaluation can finish independently.
        executor.judge_loop(time.time() + 24 * 3600, 6, args.limit)
        return
    lock = (HERE / 'collector.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        try:
            collect()
            mapping = prepare()
            summarize(mapping)
            atomic(HERE / 'collector_status.json', dict(pid=os.getpid(), at=time.time(), state='running', collected=len(mapping)))
            if len(mapping) == 600 and read(HERE / 'SUMMARY.json')['fully_assessed'] == sum(e['status'] == 'complete' for e in mapping.values()):
                return
        except Exception as exc:
            atomic(HERE / 'collector_status.json', dict(pid=os.getpid(), at=time.time(), state='retry_pending', error=str(exc)[:600]))
            if args.action == 'collect':
                raise
        if args.action == 'collect':
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
