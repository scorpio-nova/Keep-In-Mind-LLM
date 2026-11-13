"""Freeze a new local-only generation manifest using the original task units."""
from pathlib import Path
from dataclasses import asdict,replace
import json,hashlib,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.config import MODELS
from scripts.run_inventory_grid import digest
HERE=Path(__file__).resolve().parent
base=json.loads((ROOT/'experiments/recurrent720_20260908/manifest.json').read_text())
HUB='/workspace/hf_cache/hub'
extra={'qwen3-4b-thinking':('Qwen/Qwen3-4B-Thinking-2507','768f209d9ea81521153ed38c47d515654e938aea'), 'qwen3-4b-instruct':('Qwen/Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554'), 'mimo-7b':('XiaomiMiMo/MiMo-7B-RL-0530','323400599af3903adc2a536d6340a23fee88d2e0'),'nemotron-nano-9b':('nvidia/NVIDIA-Nemotron-Nano-9B-v2','6533e8de2c68e4536bf7c411d7a3ce5734111476'),'phi4-mini-reasoning':('microsoft/Phi-4-mini-reasoning','0e3b1e2d02ee478a3743abe3f629e9c0cb722e0a')}
contexts={'qwen3.8-27b':262144,'qwen3-4b-thinking':32768,'qwen3-4b-instruct':32768,'ouro-1.4b':65536,'ouro-2.6b':65536,'ouro-1.4b-thinking':65536,'ouro-2.6b-thinking':65536,'huginn-3.5b':4096,'mimo-7b':65536,'nemotron-nano-9b':131072,'phi4-mini-reasoning':131072}
specs={}
for model in MODELS:
 if model.id not in contexts:continue
 spec=replace(model,temperature=0,seed=2026,device='cuda',backend='native' if model.id in ['qwen3.8-27b','huginn-3.5b','ouro-2.6b'] else 'vllm')
 if model.id in extra:
  repo,revision=extra[model.id];spec=replace(spec,hf_repo=repo,model_revision=revision,model_path=HUB+'/models--'+repo.replace('/','--')+'/snapshots/'+revision)
 specs[model.id]=asdict(spec)
assert len(specs)==11
arms={id:[True,False] if id in ['qwen3.8-27b','qwen3-4b-thinking','ouro-1.4b-thinking','ouro-2.6b-thinking'] else [True] if id in ['mimo-7b','nemotron-nano-9b','phi4-mini-reasoning'] else [None] for id in specs}
paths=[*sorted((ROOT/'src').glob('*.py')),ROOT/'scripts/run_inventory_grid.py',ROOT/'experiments/recurrent720_20260908/operations/topup_20260911/topup_runner.py',HERE/'run.py']
m=dict(schema_version=1,run_id=HERE.name,created_at=time.time(),scope='local models only; GLM is managed in another session',units=base['units'],grid_sha256=base['grid_sha256'],models=specs,arms=arms,context_limits=contexts,budget_policies={id:'fixed_1024' if id=='ouro-2.6b' else 'context_limit_minus_prompt_tokens' for id in specs},total_sequences=sum(720*len(v) for v in arms.values()),master_seed=2026,request_seed=2026,engine_seed=2026,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},changes_from_history=['Fresh shared S0 across branches and replay arms','Latest evidenced budgets except Qwen4 unknown replaced with C-P and Ouro1.4Thinking 8192 replaced with C-P','Request and vLLM engine seed explicitly 2026','One max_num_seqs per server; tensor parallelism recorded in deployment.json','Full serialized prompts and per-turn token budgets saved'],result_policy='Preserve original attempts and planned denominator; infrastructure failures stop/retry without becoming model outcomes; no selective resampling of model failures')
m['configuration_sha256']=digest({k:v for k,v in m.items() if k not in ['created_at']})
p=HERE/'manifest.json'
if p.exists():assert json.loads(p.read_text())['configuration_sha256']==m['configuration_sha256']
else:p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
print(m['total_sequences'],m['configuration_sha256'])
