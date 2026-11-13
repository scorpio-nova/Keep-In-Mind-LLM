"""Read fixed relation heads at later answer windows; no fitting/backbone inference."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

@dataclass
class Question:
    index: int  # Original zero-based question order, never compressed after exclusions.
    qid: str
    call: str
    a: int
    b: int
    name_a: str
    name_b: str
    label: str | None
    signs: tuple[int, ...] | None
    slots: np.ndarray | None  # axes x roster slots, at this question's answer-pre W4.

@dataclass
class Trajectory:
    dimension: str
    trajectory_id: str
    unit_id: str
    replay: int
    n_objects: int
    questions: list[Question]


def predictions(slots, a, b):
    score = np.asarray(slots[:, a] - slots[:, b], dtype=np.float64)
    if not np.isfinite(score).all():
        raise ValueError('Non-finite relation scores; refusing to convert NaN/Inf into a class')
    return score, np.where(score >= 0, 1, -1)


def iter_observations(traj):
    questions = sorted(traj.questions, key=lambda q: q.index)
    assert len({q.index for q in questions}) == len(questions)
    for src in questions:
        if src.signs is None:
            continue
        source_pred = None
        if src.slots is not None:
            _, source_pred = predictions(src.slots, src.a, src.b)
        for tgt in questions:
            if tgt.index < src.index or tgt.slots is None:
                continue
            score, pred = predictions(tgt.slots, src.a, src.b)
            correct = pred == np.asarray(src.signs)
            same = pred == source_pred if source_pred is not None else None
            obs = dict(dimension=traj.dimension, trajectory_id=traj.trajectory_id,
                       unit_id=traj.unit_id, replay=traj.replay, n_objects=traj.n_objects,
                       lag=tgt.index-src.index, source_index=src.index+1, target_index=tgt.index+1,
                       source_query_id=src.qid, target_query_id=tgt.qid,
                       source_call=src.call, target_call=tgt.call,
                       same_call=int(src.call==tgt.call),
                       source_a=src.name_a, source_b=src.name_b,
                       source_label=src.label, target_current_label=tgt.label,
                       score_x=float(score[0]), score_y=float(score[1]) if len(score)>1 else None,
                       correct_x=int(correct[0]), correct_y=int(correct[1]) if len(score)>1 else None,
                       correct_joint=int(np.all(correct)),
                       source_initial_correct=int(np.all(source_pred == src.signs)) if source_pred is not None else None,
                       self_consistent_joint=int(np.all(same)) if same is not None else None)
            yield obs


def aggregate(observations):
    grouped=defaultdict(list)
    for o in observations:
        for group in ['all',f'replay{o["replay"]}']:
            grouped[(o['dimension'],group,o['lag'])].append(o)
    records=[]
    for (dimension,group,lag),rows in sorted(grouped.items()):
        for subset in ['all_valid_sources','source_initially_correct']:
            selected=rows if subset=='all_valid_sources' else [r for r in rows if r['source_initial_correct']==1]
            if not selected:continue
            result=dict(dimension=dimension,group=group,lag=lag,subset=subset,
                        n_comparisons=len(selected),n_units=len({r['unit_id'] for r in selected}),
                        n_trajectories=len({r['trajectory_id'] for r in selected}),
                        n_same_call=sum(r['same_call'] for r in selected),
                        n_cross_call=sum(not r['same_call'] for r in selected))
            for metric in ['correct_x','correct_y','correct_joint','self_consistent_joint']:
                valid=[r for r in selected if r[metric] is not None]
                if not valid:continue
                unit_traj=defaultdict(lambda:defaultdict(list))
                for r in valid:unit_traj[r['unit_id']][r['trajectory_id']].append(r[metric])
                traj_means=[float(np.mean(v)) for ts in unit_traj.values() for v in ts.values()]
                unit_means=[float(np.mean([np.mean(v) for v in ts.values()])) for ts in unit_traj.values()]
                prefix=metric.removeprefix('correct_')
                result[prefix+'_correct']=sum(r[metric] for r in valid)
                result[prefix+'_n']=len(valid)
                result[prefix+'_micro']=float(np.mean([r[metric] for r in valid]))
                result[prefix+'_trajectory_macro']=float(np.mean(traj_means))
                result[prefix+'_unit_macro']=float(np.mean(unit_means))
            records.append(result)
    return records


def write_csv(path, rows, compressed=False):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    opener=gzip.open if compressed else open
    with opener(path,'wt',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def plot_results(out, records):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/prism_relation_matplotlib")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    colors={'all':'#1f2937','replay0':'#1976d2','replay1':'#e67e22'}
    selected=[r for r in records if r['subset']=='all_valid_sources']
    for metric in ['micro','unit_macro']:
        fig,axes=plt.subplots(3,2,figsize=(13.5,11),sharex='col',gridspec_kw={'height_ratios':[2.3,1.4,1]})
        for col,dim in enumerate(['1D','2D']):
            for group in colors:
                rows=sorted([r for r in selected if r['dimension']==dim and r['group']==group],key=lambda r:r['lag'])
                xs=[r['lag'] for r in rows]
                axes[0,col].plot(xs,[100*r['joint_'+metric] for r in rows],label=group,color=colors[group],lw=1.8)
                axes[1,col].plot(xs,[100*r.get('self_consistent_joint_'+metric,float('nan')) for r in rows],color=colors[group],lw=1.4)
                axes[2,col].plot(xs,[r['n_comparisons'] for r in rows],color=colors[group],lw=1.4)
            axes[0,col].set_title(f'{dim}: '+('LEFT / RIGHT' if dim=='1D' else 'joint X and Y'))
            axes[0,col].set_ylim(0,103);axes[1,col].set_ylim(0,103)
            axes[2,col].set_xlabel('Question lag d = target question - source question')
            axes[0,col].legend(frameon=False,ncol=3)
            axes[2,col].set_yscale('log')
            for ax in axes[:,col]:ax.grid(alpha=.2);ax.set_xlim(left=0)
        axes[0,0].set_ylabel('Accuracy vs source JSON (%)')
        axes[1,0].set_ylabel('Agreement with source readout (%)')
        axes[2,0].set_ylabel('Valid source-target comparisons')
        fig.suptitle(f'Cross-question readout retention | {metric} | fixed answer-pre W4',fontsize=14)
        fig.text(.5,.013,'Later windows can see earlier answers. Long lags contain fewer, larger-object topics.\nQuestion order includes multiple relation answers within one JSON response.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.045,1,.96])
        fig.savefig(out/f'cross_question_{metric}.png',dpi=180)
        fig.savefig(out/f'cross_question_{metric}.pdf')
        plt.close(fig)

def load_1d(root):
    source=root/'outputs/gradient_position_window_20260921'
    boundary=root/'outputs/relation_boundary_w4_20260922'
    requests=json.loads((source/'requests_test.json').read_text())
    trajectories=json.loads((source/'trajectories_test.json').read_text())
    by_key={(r['trajectory_id'],r['query_id']):r for r in requests}
    assert len(by_key)==len(requests)==3120
    with (boundary/'answer_pre_reproduction.csv').open(encoding='utf-8-sig') as f:
        anchors=list(csv.DictReader(f))
    grouped=defaultdict(list)
    for r in anchors:
        if r['available'].lower()=='true':grouped[int(r['capture_index'])].append(r)
    slot_rows={};max_score_error=0.0;used_capture_paths=[]
    for capture,rows in sorted(grouped.items()):
        folder=boundary/'calls'/f'{capture:05d}'
        meta=json.loads((folder/'metadata.json').read_text())
        slots=np.load(folder/'slots_w4.npy',mmap_mode='r')
        assert slots.shape==(meta['n_full_tokens'],12)
        for r in rows:
            key=(r['trajectory_id'],r['query_id']);request=by_key[key]
            assert meta['episode_id']==r['trajectory_id']
            assert meta['assistant_turn_index']==int(r['assistant_turn_index'])==request['assistant_turn_index']
            t=int(r['source_position'])
            assert t==request['answer_position']-1 and t>=3
            assert request['label']==int(r['label'])
            assert meta['objects'][request['a_slot']]==request['object_a']
            assert meta['objects'][request['b_slot']]==request['object_b']
            v=np.asarray(slots[t:t+1,:],dtype=np.float64).copy()
            assert np.isfinite(v).all()
            sc=float(v[0,request['a_slot']]-v[0,request['b_slot']])
            max_score_error=max(max_score_error,abs(sc-float(r['score'])))
            assert key not in slot_rows;slot_rows[key]=v
        used_capture_paths.append(str(folder.relative_to(root)))
        del slots
    result=[]
    for traj in trajectories:
        tid=traj['trajectory_id'];meta=traj['meta'];objects=meta['objects'];qs=[]
        for index,q in enumerate(meta['queries']):
            key=(tid,q['query_id']);request=by_key[key]
            a=objects.index(q['object_a']);b=objects.index(q['object_b'])
            assert request['object_a']==q['object_a'] and request['object_b']==q['object_b']
            assert request['a_slot']==a and request['b_slot']==b
            y=request['label'];assert y in [-1,1,None]
            qs.append(Question(index,q['query_id'],str(request['assistant_turn_index']),a,b,
                               q['object_a'],q['object_b'],('RIGHT' if y==1 else 'LEFT') if y is not None else None,
                               (int(y),) if y is not None else None,slot_rows.get(key)))
        result.append(Trajectory('1D',tid,traj['unit_id'],int(request['replay']),len(objects),qs))
    assert len(result)==144 and len(slot_rows)==3104
    assert max_score_error<1e-10
    protocol=json.loads((boundary/'protocol.json').read_text())
    audit={'source':str(source),'slots_source':str(boundary),'model_id':protocol['model_id'],
           'source_sha256':protocol['source_sha256'],'n_trajectories':144,'n_original_queries':3120,
           'n_valid_labels':sum(q.signs is not None for t in result for q in t.questions),
           'n_available_windows':len(slot_rows),'n_invalid_labels':16,
           'invalid_reason':'missing_query_id in original JSON',
           'n_captures_read':len(grouped),'score_reproduction_max_abs_error':max_score_error,
           'sequence':'original trajectories_test.meta.queries; not compressed',
           'capture_paths':used_capture_paths}
    return result,audit


def load_2d(root):
    source=root/'outputs/relation_2d_g512_h200x8_20260923'
    tuned=root/'outputs/relation_2d_tuning_20260924'
    rows=json.loads((source/'answer_pre_rows.json').read_text())
    test_rows=[r for r in rows if r['split']=='test']
    trajectories=[t for t in json.loads((source/'trajectories.json').read_text()) if t['split']=='test']
    model_path=tuned/'models/gradient512__answer_pre_w4__lambda0.0001.npz'
    with np.load(model_path) as f:wx=f['Wx'];wy=f['Wy']
    u=np.load(tuned/'basis.npy');assert u.shape==(5120,512)
    assert wx.shape==wy.shape==(512,12)
    h=np.load(source/'answer_pre_hidden.npy',mmap_mode='r')
    saved=np.load(tuned/'scores_gradient512__answer_pre_w4__lambda0.0001.npy',mmap_mode='r')
    score_rows={};max_score_error=0.0
    for start in range(0,len(test_rows),128):
        batch=test_rows[start:start+128];indices=[r['feature_row'] for r in batch]
        z=np.asarray(h[indices],dtype=np.float64)@u
        xs=z@wx;ys=z@wy
        for k,r in enumerate(batch):
            key=(r['trajectory_id'],r['query_id']);assert key not in score_rows
            values=np.stack([xs[k],ys[k]])
            assert np.isfinite(values).all()
            assert np.isfinite(saved[r['feature_row']]).all()
            a,b=r['object_a_slot'],r['object_b_slot']
            sc=values[:,a]-values[:,b]
            max_score_error=max(max_score_error,float(np.max(np.abs(sc-saved[r['feature_row']]))))
            score_rows[key]=(r,values)
    result=[];mapping={'NE':(1,1),'NW':(-1,1),'SE':(1,-1),'SW':(-1,-1)}
    for traj in trajectories:
        tid=traj['trajectory_id'];meta=traj['meta'];objects=meta['objects'];qs=[]
        ordered=[]
        for index,q in enumerate(meta['queries']):
            r,values=score_rows[(tid,q['query_id'])]
            a=objects.index(q['object_a']);b=objects.index(q['object_b'])
            assert r['object_a_slot']==a and r['object_b_slot']==b
            assert r['object_a']==q['object_a'] and r['object_b']==q['object_b']
            assert r['trajectory_complete'] and r['label'] in mapping
            assert r['window_stop']==r['answer_position'] and r['window_stop']-r['window_start']==4
            ordered.append((r['assistant_turn_index'],r['answer_position']))
            qs.append(Question(index,q['query_id'],str(r['assistant_turn_index']),a,b,
                               q['object_a'],q['object_b'],r['label'],mapping[r['label']],values))
        assert ordered==sorted(ordered)
        assert len(qs)==len(objects)*(len(objects)-1)//2
        result.append(Trajectory('2D',tid,traj['unit_id'],int(r['replay_thinking']),len(objects),qs))
    assert len(result)==143 and len(score_rows)==3054 and max_score_error<1e-10
    audit={'source':str(source),'model':str(model_path),'n_trajectories':143,'n_original_queries':3054,
           'n_valid_labels':3054,'n_available_windows':3054,'n_invalid_labels':0,
           'n_previously_excluded_test_trajectories':1,'sequence':'original trajectories.meta.queries; exactly matches turn/answer positions',
           'score_reproduction_max_abs_error':max_score_error,
           'source_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [model_path,tuned/'basis.npy',source/'answer_pre_rows.json']}}
    return result,audit



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    all_trajectories=[];audits={}
    for dim,loader in [('1D',load_1d),('2D',load_2d)]:
        print('Loading',dim,flush=True)
        trajectories,audit=loader(args.root)
        all_trajectories.extend(trajectories);audits[dim]=audit
    observations=[]
    for trajectory in all_trajectories:observations.extend(iter_observations(trajectory))
    print('Comparisons',len(observations),flush=True)
    records=aggregate(observations)
    baselines={}
    for dim,n,k in [('1D',3104,2590),('2D',3054,2598)]:
        row=next(r for r in records if r['dimension']==dim and r['lag']==0 and r['group']=='all' and r['subset']=='all_valid_sources')
        assert row['n_comparisons']==n,(dim,row)
        assert row['joint_correct']==k,(dim,row)
        assert row['self_consistent_joint_micro']==1.0
        baselines[dim]=row
    write_csv(args.output/'lag_metrics.csv',records)
    write_csv(args.output/'comparisons.csv.gz',observations,compressed=True)
    write_csv(args.output/'trajectory_inventory.csv',[
        dict(dimension=t.dimension,trajectory_id=t.trajectory_id,unit_id=t.unit_id,replay=t.replay,
             n_objects=t.n_objects,n_original_questions=len(t.questions),
             n_valid_labels=sum(q.signs is not None for q in t.questions),
             n_available_windows=sum(q.slots is not None for q in t.questions)) for t in all_trajectories])
    result={'created_at':datetime.now(timezone.utc).isoformat(),'status':'complete',
            'protocol':{'positions':'target question answer-pre [p-4,p), layer35',
                        'labels':'source question original model JSON; never future target answer',
                        'lag_unit':'original object-pair question order; missing indices not compressed',
                        'dimensions':['1D','2D'],'training':False,'gpu':False,
                        'comparison':'fixed source pair decoded at later question window',
                        'subset_primary':'all_valid_sources','subset_secondary':'source_initially_correct',
                        'self_consistency':'compare later prediction to own source-window prediction',
                        'macro':'mean query comparisons within trajectory, then trajectories within unit, then units',
                        'split':'test only; whole trajectories, existing split'},
            'audits':audits,'lag0_reproduction':baselines,'metrics':records,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    plot_results(args.output,records)
    (args.output/'complete.json').write_text(json.dumps({'status':'complete','n_comparisons':len(observations),'n_metrics':len(records)},indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'baselines':baselines},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
