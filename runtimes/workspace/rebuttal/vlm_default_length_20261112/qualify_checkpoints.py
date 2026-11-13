"""Tiny real Qwen decoder: checkpointing preserves output and saves OOM tails."""
from types import SimpleNamespace
from pathlib import Path
import itertools
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
import qwen_cache as qc
from qwen_prepare import save

def main():
    torch.manual_seed(20261112)
    config=Qwen3VLTextConfig(vocab_size=128,hidden_size=64,intermediate_size=128,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        head_dim=16,max_position_embeddings=20,rope_scaling={'rope_type':'default','mrope_section':[2,3,3]})
    config._attn_implementation='eager'
    language=Qwen3VLTextModel(config).cuda().eval()
    head=torch.nn.Linear(64,128,bias=False).cuda().eval()
    model=SimpleNamespace(model=SimpleNamespace(language_model=language),lm_head=head,
        config=SimpleNamespace(text_config=config),generation_config=SimpleNamespace(eos_token_id=[]))
    tokenizer=SimpleNamespace(decode=lambda ids,**kw:str(ids))
    full=torch.tensor([[3,4,5,6,7,8]],device='cuda')
    pos=torch.arange(6,device='cuda').view(1,1,-1).expand(3,1,-1)
    visual=torch.tensor([True,False,False,False],device='cuda')
    with torch.inference_mode():
        cache=language(input_ids=full[:,:4],position_ids=pos[:,:,:4],use_cache=True).past_key_values
        digest=qc.cache_digest(cache)
        args=dict(model=model,cache=cache,full_ids=full,full_positions=pos,prefix_length=4,
                  visual=visual,blocked=True,tokenizer=tokenizer)
        original,logits=qc.readout(**args)
        clock=itertools.count()
        import time
        qc.time=SimpleNamespace(monotonic=lambda:next(clock)*25,time=time.time)
        records=[]
        observed,first=qc.readout(**args,on_progress=records.append)
        assert observed['answer_token_ids']==original['answer_token_ids']
        assert torch.equal(first,logits)
        assert len(records)>2 and records[-1]['status']=='generation_finished'
        replay,_=qc.readout(**args,replay_token_ids=original['answer_token_ids'][:5])
        assert replay['answer_token_ids']==original['answer_token_ids']
        calls=itertools.count()
        def fail(module,inputs,kwargs):
            if next(calls)==4:raise torch.OutOfMemoryError('Synthetic checkpoint integrity test')
        handle=language.register_forward_pre_hook(fail,with_kwargs=True)
        failed=[]
        try:
            try:qc.readout(**args,on_progress=failed.append)
            except torch.OutOfMemoryError:pass
            else:raise AssertionError('Synthetic error was not raised')
        finally:handle.remove()
        assert failed[-1]['status']=='resource_failure' and len(failed[-1]['answer_token_ids'])>0
        assert original['answer_token_ids'][:len(failed[-1]['answer_token_ids'])]==failed[-1]['answer_token_ids']
        assert qc.cache_digest(cache)==digest
    result=dict(passed=True,checkpoint_does_not_change_tokens=True,replay_matches_original=True,
                error_preserves_partial_tokens=True,source_cache_unchanged=True,
                experiment_generation_limits_added=False,synthetic_native_context=config.max_position_embeddings)
    save(Path(__file__).resolve().parent/'CHECKPOINT_QUALIFICATION.json',result)
    print(result)

if __name__=='__main__':main()
