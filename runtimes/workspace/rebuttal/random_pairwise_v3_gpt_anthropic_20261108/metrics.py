"""Local model C/A by regime and independent privacy filter for each primary judge."""
from collections import Counter
import sys,time
from common import HERE,ROOT,read,atomic,digest,verify
sys.path.insert(0,str(ROOT));sys.path.append(str(ROOT/'rebuttal/naive_bias_20261107'))
import overnight
from src.trajectory_store import iter_episode_records,episode_source_sha256
from src.sample_tags import tag_sample
from experiments.recurrent720_20260908.api_reference_20260911 import scoring
from experiments.anti_shortcut_20261107.protocol import score,normalize
from pathlib import Path

def main():
    config=verify();rows=[];sources={}
    for batch in config['batches']:
        directory=ROOT/'rebuttal'/batch;target=Path(read(directory/'snapshot_latest.json')['path'])
        manifest=read(target/'manifest.json');sources[batch]=str(target)
        for regime in manifest['sampling_regimes']:
            if batch.endswith('glm53_20261108') and regime=='model_default':continue
            for case in iter_episode_records(target/regime/'results'):
                meta,turns,status=case['meta'],case['turns'],case['status']
                assert case['source_sha256']==episode_source_sha256(meta,turns,status)
                parsed=scoring.analyze(meta,turns,status['status']);tags=tag_sample(meta,turns,status)
                if 'duplicate_json_key' in tags['format_tags']:parsed.update(graph_valid=False,consistent=None,edges=[])
                outcome=score(parsed['edges'],meta['objects'],meta['dimension']) if parsed['graph_valid'] else dict(valid=False,consistent=None,success=None)
                row=dict(model=meta['model_id'],unit=meta['unit_id'],order=meta['query_order'],regime=regime,
                    n=meta['n_objects'],dim=meta['dimension'],replay=meta['replay_thinking'],status=status['status'],s0_sha256=meta['s0_sha256'],**{**parsed,**outcome})
                row['constant']=len({e[2] for e in parsed['edges']})==1 if parsed['graph_valid'] else None
                row['canonical']=normalize(parsed['edges'],meta['objects'],meta['dimension']) if parsed['graph_valid'] else None
                cid=digest([manifest['configuration_sha256'],regime,case['episode_id']]);episode='episode_'+cid
                s0='s0_'+digest([manifest['configuration_sha256'],meta['model_id'],meta['unit_id'],meta['s0_sha256']]);row['privacy']={}
                for judge in config['judges']:
                    folder=directory/'judge_v38_1_mimo_v26pro' if judge=='mimo' else HERE/config['judges'][judge]['output_directory']
                    a=read(folder/'verdicts'/(s0+'.json'));b=read(folder/'verdicts'/(episode+'.json'))
                    first=a['verdict']['leak']['first_turn']['detected'] if a else None
                    following=b['verdict']['leak']['following_turn']['detected'] if b else None
                    revision=b['verdict']['revision']['detected'] if b else None
                    row['privacy'][judge]=dict(clean=(not first and not revision) if type(first) is bool and type(revision) is bool else None,
                        strict=(not first and not following and not revision) if all(type(x) is bool for x in [first,following,revision]) else None)
                rows.append(row)
    assert len(rows)==2300
    summaries=[];points=[]
    for model,regime in sorted({(r['model'],r['regime']) for r in rows}):
        group=[r for r in rows if (r['model'],r['regime'])==(model,regime)]
        screens=[('all','all',group)]+[(j,s,[r for r in group if r['privacy'][j][s] is True]) for j in config['judges'] for s in ['clean','strict']]
        for judge,screen,selected in screens:
            summaries.append(dict(model=model,regime=regime,judge=judge,screen=screen,planned=100,
                statuses=dict(Counter(r['status'] for r in group)),privacy_assessed=None if judge=='all' else sum(r['privacy'][judge][screen] is not None for r in group),**overnight.metrics(selected)))
            for n in range(3,13):
                for dim in [1,2]:points.append(dict(model=model,regime=regime,judge=judge,screen=screen,n=n,dim=dim,planned=5,**overnight.metrics([r for r in selected if (r['n'],r['dim'])==(n,dim)])))
    atomic(HERE/'MODEL_METRICS.json',dict(at=time.time(),sources=sources,original_planned=2400,user_cancelled=100,retained_planned=2300,
        terminal=len(rows),summaries=summaries,points=points,note='C/A local; canonical pair orientation; each group at most10 branch comparisons per actual S0, not independent worlds. Unknown judge never passes filter. Cancelled GLMdefault not failure.'))
    print('Model metrics refreshed',len(rows))

if __name__=='__main__':main()
