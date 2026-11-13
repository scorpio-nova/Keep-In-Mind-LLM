"""Real-weight check: per-iteration cached decoding matches uncached Ouro."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import argparse
import torch
from transformers.cache_utils import DynamicCache
from src.config import MODELS
from src.native_inference import load_runtime

p = argparse.ArgumentParser()
p.add_argument('--device', default='cpu')
p.add_argument('--output', default='model_adaptation/evidence')
args = p.parse_args()
spec = next(m for m in MODELS if m.id == 'ouro-1.4b')
with torch.inference_mode():
    model, tokenizer, _ = load_runtime(spec.model_path, 'ouro', args.device, 4, None, spec.id)
    ids = tokenizer('The sum of 2 and 3 is', return_tensors='pt', add_special_tokens=False).input_ids.to(args.device)
    cache = DynamicCache()
    first = model(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True)
    cached = model(input_ids=ids[:, -1:], past_key_values=first.past_key_values, use_cache=True).logits[:, -1]
    full = model(input_ids=ids, use_cache=False).logits[:, -1]
    diff = float((cached - full).abs().max())
    # BF16 cache/prefill kernels can round differently. On GPU check the cache
    # layout and greedy next token; record, but do not claim, logit equivalence.
    if args.device == 'cpu':
        torch.testing.assert_close(cached, full, atol=2e-4, rtol=2e-4)
    assert int(cached.argmax()) == int(full.argmax())
    expected = model.config.num_hidden_layers * 4
    lengths = [cache.get_seq_length(i) for i in range(expected)]
    assert len(cache.layers) == expected and set(lengths) == {ids.shape[-1]}
    result = {'status':'pass', 'model_revision':spec.model_revision, 'max_abs_logit_difference':diff,
              'cached_argmax':int(cached.argmax()), 'uncached_argmax':int(full.argmax()),
              'cache_layers':len(cache.layers), 'expected_cache_layers':expected,
              'all_layer_sequence_lengths': sorted(set(lengths)),
              'device': args.device, 'dtype': str(next(model.parameters()).dtype),
              'logits_assert_close_checked': args.device == 'cpu'}
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    (output / 'ouro_cache_parity.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
