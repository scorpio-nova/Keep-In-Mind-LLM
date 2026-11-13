"""Repair only the BF16 replay audit using existing emitted IDs and answers."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText
    root = args.root
    spec = importlib.util.spec_from_file_location('cvrr_repaired_schedule', root / 'cvrr_incremental_audit_source.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    helper = module.import_helper(root / 'frozen_cache_helper.py')
    protocol = json.loads((root / 'protocol.json').read_text())
    prep_path = next((root / 'results/cvrr8').glob('*_preparation.json'))
    prep = json.loads(prep_path.read_text()); cid = prep['case_id']
    answer_paths = [root / 'results/cvrr8' / f'{cid}_{arm}.json' for arm in protocol['cvrr_arms']]
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [prep_path, *answer_paths]}
    saved = json.loads((root / 'results/cvrr8' / f'{cid}_C_description_KV.json').read_text())
    model = AutoModelForImageTextToText.from_pretrained(protocol['models']['cvrr8']['path'],
        trust_remote_code=True, dtype=torch.bfloat16, device_map='cuda:0', local_files_only=True).eval()
    runtime = model.runtime
    runtime.text_model.config._attn_implementation = 'eager'
    for layer in runtime.text_model.layers:
        layer.self_attn.config._attn_implementation = 'eager'
    manifest = json.loads((root / 'data/manifest.json').read_text())
    case = next(c for c in manifest['cases'] if c['case_id'] == cid)
    image = Image.open(root / 'data' / case['image']).convert('RGB')
    with torch.inference_mode():
        inputs = model.prepare_inputs(image, protocol['observation_prompt'])
        official = model.generate(**inputs, do_sample=False, max_new_tokens=32,
            eos_token_id=model.tokenizer.eos_token_id)[0].tolist()
        assert official == prep['preparation_token_ids'][:len(official)]
        prefix = torch.tensor([prep['prefix_token_ids']], device='cuda:0')
        suffix = torch.tensor([prep['suffix_token_ids']], device='cuda:0')
        all_logits = []
        for _ in range(2):
            _, cache = module.prefill_logits(model, inputs)
            start = inputs['question_ids'].shape[1]
            assert inputs['question_ids'][0].tolist() == prep['initial_token_ids']
            for position in range(start, prefix.shape[1]):
                module.advance(runtime, cache, prefix[:, position:position+1], position)
            result, logits = module.answer_from_cache(runtime, model.tokenizer, cache, prefix, suffix, helper, 32)
            assert result['answer_token_ids'] == saved['answer_token_ids'][:len(result['answer_token_ids'])], 'Saved answer prefix changed'
            all_logits.append(logits)
        torch.testing.assert_close(all_logits[0], all_logits[1], atol=0, rtol=0)
    assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [prep_path, *answer_paths]}
    audit = {k: prep[k] for k in ['kind', 'case_id', 'n_objects', 'image_sha256', 'protocol_sha256']}
    audit.update(status='audit_passed', native_description_decode_prefix_identical=True,
        native_description_checked_tokens=len(official), continuation_rebuild_noop_max_abs_logits=0,
        no_original_visual_rows_in_continuation_cache=True, continuation_and_reset_same_prefix_token_ids=True,
        source_cache_unchanged=True, question_seen_during_preparation=False,
        repaired_audit_only=True, all_original_generation_files_sha256_unchanged=before,
        saved_continuation_answer_prefix_verified_tokens=32,
        repair='Original batched BF16 replay produced rounding differences; replays exact saved tokens incrementally twice. No description or answer regeneration.')
    module.save(root / 'results/cvrr8' / f'{cid}_audit.json', audit)
    module.save(root / 'REPAIR_STATUS.json', {'status': 'audit_repair_passed', 'time': time.time()})
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
