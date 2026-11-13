"""Selective native-length continuation; old samples are immutable inputs."""
from pathlib import Path
import argparse
import json
import os
import time
import traceback

from qwen_prepare import save, sha

ROOT = Path(__file__).resolve().parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['base8', 'base32', 'qwen27'], required=True)
    ap.add_argument('--stage', choices=['primary', 'diagnostics'], required=True)
    args = ap.parse_args()
    import torch, transformers
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from PIL import Image
    p = json.loads((ROOT/'protocol.json').read_text())
    spec = p['models'][args.model]
    expected = '5.20.2' if args.model == 'qwen27' else '4.57.6'
    assert transformers.__version__ == expected
    torch.manual_seed(p['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(spec['path'], local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(spec['path'], dtype=torch.float32,
        attn_implementation='eager', device_map='balanced' if args.stage=='diagnostics' else 'auto', local_files_only=True,
        max_memory={i:'66GiB' for i in range(torch.cuda.device_count())}).eval()
    assert not any(str(d) in ['cpu', 'disk'] for d in model.hf_device_map.values())
    save(ROOT/f'{args.model}_{args.stage}_ENVIRONMENT.json', dict(
        torch=torch.__version__, transformers=transformers.__version__, dtype='float32',
        checkpoint=spec, native_context=model.config.text_config.max_position_embeddings,
        generation_config=model.generation_config.to_dict(), decoding='greedy',
        no_experimental_generation_limit=True, CUDA_VISIBLE_DEVICES=os.getenv('CUDA_VISIBLE_DEVICES'),
        device_map={k:str(v) for k,v in model.hf_device_map.items()}))
    data = Path(p['data_root'])
    assert sha(data/'manifest.json') == p['data_manifest_sha256']
    plan = p['retry_plan'][args.model]
    primary = set(plan['descriptions'])
    selected = primary if args.stage == 'primary' else primary | set(plan['truncated_answer_arms'])
    cases = [c for c in json.loads((data/'manifest.json').read_text())['cases'] if c['case_id'] in selected]
    out = ROOT/'results'/args.model
    out.mkdir(parents=True, exist_ok=True)
    source = Path(p['source_roots'][args.model])
    started = time.time()
    for i,case in enumerate(cases):
        cid=case['case_id']
        common=dict(case_id=cid, kind=args.model, model=args.model, n_objects=case['n_objects'],
                    image_sha256=case['image_sha256'], protocol_sha256=sha(ROOT/'protocol.json'))
        prep_path=out/(cid+'_preparation.json')
        previous=prep_path if prep_path.exists() else source/(cid+'_preparation.json')
        replay=json.loads(previous.read_text())
        assert sha(data/case['image']) == case['image_sha256']
        try:
            with torch.inference_mode():
                image=Image.open(data/case['image']).convert('RGB')
                if args.model == 'qwen27':
                    import hybrid_prepare as impl
                    state=impl.prepare(model,processor,image,p,replay)
                    if not prep_path.exists():
                        save(prep_path,{**common,**state['record'], 'source_record_sha256':sha(previous), 'status':'generated'})
                    impl.evaluate(model,processor,state,p,out,common)
                else:
                    import qwen_prepare as impl
                    import qwen_cache as helper
                    state=impl.prepare(model,processor,image,p,'cuda:0',replay)
                    state['record']['kind']=args.model
                    if not prep_path.exists():
                        save(prep_path,{**common,**state['record'], 'source_record_sha256':sha(previous), 'status':'generated'})
                    requested = p['arms'][:4] if args.stage=='primary' else p['arms'][4:]
                    if cid not in primary:
                        requested=plan['truncated_answer_arms'][cid]
                    def keep(arm,result):
                        path=out/(cid+'_'+arm+'.json')
                        assert not path.exists(), 'Refuse overwriting output'
                        save(path,{**common,**result})
                    _,audit=impl.evaluate_state(model,processor,state,p,helper,keep,
                                               requested_arms=set(requested), existing_dir=out,
                                               source_dir=source,case_id=cid)
                    save(out/(cid+'_'+args.stage+'_audit.json'),{**common,**audit,'status':'audit_passed'})
                del state
            torch.cuda.empty_cache()
        except Exception as error:
            error_path=out/(cid+'_'+args.stage+'_error.json')
            if error_path.exists():
                save(out/'error_history'/(cid+'_'+args.stage+'_'+str(time.time_ns())+'.json'),json.loads(error_path.read_text()))
            save(error_path,{**common,'status':'resource_failure' if isinstance(error,torch.OutOfMemoryError) else 'execution_error',
                 'error':str(error),'traceback':traceback.format_exc()})
            raise
        save(ROOT/f'{args.model}_{args.stage}_PROGRESS.json',dict(status='running', completed=i+1,
             total=len(cases), elapsed_seconds=time.time()-started,last_case=cid))
    save(ROOT/f'{args.model}_{args.stage}_PROGRESS.json',dict(status='completed',completed=len(cases),
         total=len(cases),elapsed_seconds=time.time()-started))

if __name__ == '__main__':
    main()
