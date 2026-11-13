"""Compare Coconut adapter tokens with the pinned authors' actual generate()."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib.util
import argparse
import json
from dataclasses import replace
from types import SimpleNamespace
import torch
from src.config import MODELS
from src.native_inference import load_runtime, latent_generate

p = argparse.ArgumentParser()
p.add_argument('--device', default='cpu')
p.add_argument('--output', default='model_adaptation/evidence')
args = p.parse_args()
spec = replace(next(m for m in MODELS if m.id == "sim-cot-gpt2-coconut"), device=args.device, max_tokens=16)
path = Path('.runtime/upstream/SIM-CoT/Coconut/coconut.py')
module_spec = importlib.util.spec_from_file_location('upstream_coconut', path)
module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
with torch.inference_mode():
    model, tok, extra = load_runtime(spec.model_path, 'coconut', spec.device, spec.recurrent_steps, None, spec.id)
    upstream = module.CoconutGPT_Same_Word_Embedding(model, None, tok, extra['start']+2,
        extra['start'], extra['end'], tok.eos_token_id, None, 2,
        SimpleNamespace(training_method='full', explain_mode='v1_aug', visualize=False))
    rows = []
    for prompt in ['There are 2 apples. I buy 3 more apples. How many apples do I have?', 'What is 7 minus 2?']:
        _, actual, _, _ = latent_generate(model, tok, prompt, spec, extra)
        ids = tok.encode(prompt + '\n', add_special_tokens=True) + [extra['start']] + [extra['start']+2]*spec.recurrent_steps + [extra['end']]
        ids = torch.tensor([ids], device=spec.device)
        output = upstream.generate(ids, torch.ones_like(ids), max_new_tokens=16)
        expected = output[0, ids.shape[1]:].tolist()
        # Upstream omits EOS in its loop return, while our token audit keeps it.
        normalized = actual[:-1] if actual and actual[-1] == tok.eos_token_id else actual
        rows.append({'prompt': prompt, 'adapter_tokens': normalized, 'official_tokens': expected, 'match': normalized == expected})
    result = {'upstream_revision': 'd1d56afbe705cfcbf5911b588da6c3083825598d', 'comparisons': rows,
              'device': spec.device, 'dtype': str(next(model.parameters()).dtype),
              'model_revision': spec.model_revision}
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    (output / 'coconut_reference_parity.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    assert all(r['match'] for r in rows)
