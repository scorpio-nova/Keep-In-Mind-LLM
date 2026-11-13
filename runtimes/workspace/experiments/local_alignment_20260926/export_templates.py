"""Export pinned prompt artifacts without changing tokenizers or model snapshots."""
from pathlib import Path
import hashlib,json,sys,dataclasses,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.config import ModelSpec
from src.runner import PROMPT_FORMATS
from src.native_prompts import render_prompt
from transformers import AutoTokenizer
import transformers
RUN=Path('/workspace/2026iclr_private_consistency/local_alignment_20260926')
m=json.loads((RUN/'manifest.json').read_text())
parser=argparse.ArgumentParser();parser.add_argument('--models',nargs='*');args=parser.parse_args()
for model,s in m['models'].items():
 if args.models and model not in args.models:continue
 path=Path(s['model_path'])
 if not path.exists():continue
 out=RUN/'templates'/model;out.mkdir(parents=True,exist_ok=True)
 files={}
 for name in ['tokenizer_config.json','special_tokens_map.json','chat_template.jinja','config.json','generation_config.json']:
  p=path/name
  if p.exists():
   data=p.read_bytes();(out/name).write_bytes(data);files[name]=hashlib.sha256(data).hexdigest()
 spec=ModelSpec(**s)
 # Avoid importing newer model code: tokenizer-only loading suffices for these artifacts.
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=True)
 if isinstance(tok.chat_template,str):(out/'effective_chat_template.jinja').write_text(tok.chat_template)
 messages=[{'role':'user','content':'First'},{'role':'assistant','content':[{'type':'thinking','thinking':'COT_SENTINEL_ONE'},{'type':'text','text':'READY'}]},{'role':'user','content':'Second'}]
 rendered={}
 for replay in [True,False] if spec.supports_text_replay else [False]:
  variant=dataclasses.replace(spec,replay_thinking=replay)
  if spec.prompt_format in ['ouro','qwen38','huginn']:prompt=render_prompt(variant,messages,'system',tok)
  else:
   f=PROMPT_FORMATS[spec.prompt_format]
   historical=f.assistant_cot.format(cot='COT_SENTINEL_ONE',content='READY') if replay else f.assistant.format(content='READY')
   prompt=f.prefix+f.system.format(content='system')+f.user.format(content='First')+historical+f.user.format(content='Second')+f.gen_prefix+(f.think_open if spec.is_thinking else '')
  ids=tok.encode(prompt,add_special_tokens=False)
  rendered[str(replay)]=dict(prompt=prompt,input_ids=ids,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
  assert ('COT_SENTINEL_ONE' in prompt)==bool(replay)
 (out/'evidence.json').write_text(json.dumps(dict(model=model,revision=spec.model_revision,transformers_version=transformers.__version__,source_files=files,template_sha256=hashlib.sha256(str(tok.chat_template).encode()).hexdigest(),renderings=rendered,raw_python_format=dataclasses.asdict(PROMPT_FORMATS[spec.prompt_format]) if spec.prompt_format not in ['ouro','qwen38','huginn'] else None),ensure_ascii=False,indent=2))
 print(model,'exported',flush=True)
