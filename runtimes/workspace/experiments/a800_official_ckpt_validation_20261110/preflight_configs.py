"""Offline config/tokenizer validation; never load model weights or generate."""
import hashlib
import inspect
import json
from pathlib import Path
import time
import traceback

def main():
    import transformers,vllm
    from transformers import AutoConfig,AutoTokenizer
    from vllm.engine.arg_utils import EngineArgs
    from vllm.transformers_utils.config import get_config
    root=Path(__file__).resolve().parent
    result=dict(started=time.time(),transformers=transformers.__version__,vllm=vllm.__version__,
                scope='Offline config/tokenizer/engine-config checks only. No model weights loaded or inference tested.',models={})
    def save():
        p=root/'CONFIG_PREFLIGHT.json';tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(p)
    for repo in ['moonshotai/Kimi-K2.7-Code','zai-org/GLM-5.3-Flash','deepseek-ai/DeepSeek-V4.1-Flash-1017']:
        model=root/'models'/repo.replace('/','--');record=dict(config_sha256=hashlib.sha256((model/'config.json').read_bytes()).hexdigest())
        result['models'][repo]=record;save()
        try:
            cfg=get_config(str(model),trust_remote_code=True,local_files_only=True)
            record.update(config_class=type(cfg).__name__,architectures=cfg.architectures,config_status='passed')
            if repo.startswith('deepseek-ai/'):
                record['template_status']='not_tested_requires_deepseek_v41_renderer'
            else:
                tok=AutoTokenizer.from_pretrained(str(model),trust_remote_code=True,local_files_only=True)
                prompt=tok.apply_chat_template([dict(role='user',content='What is 17 times 23?')],tokenize=False,add_generation_prompt=True)
                record.update(tokenizer_class=type(tok).__name__,template_status='passed',template_probe_tokens=len(tok.encode(prompt)),
                              template_probe_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        except Exception as exc:
            record.update(config_or_tokenizer_error=repr(exc),traceback=traceback.format_exc());save()
        try:
            engine=EngineArgs(model=str(model),trust_remote_code=True,tensor_parallel_size=8,max_model_len=32768,
                              tokenizer_mode='deepseek_v41' if repo.startswith('deepseek-ai/') else 'auto',
                              enforce_eager=True,dtype='bfloat16',max_num_seqs=1).create_engine_config()
            record.update(engine_config_status='passed',quantization=engine.model_config.quantization)
        except Exception as exc:
            record.update(engine_config_status='failed',engine_config_error=repr(exc),engine_traceback=traceback.format_exc())
        save()
    result['finished']=time.time();save();print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
