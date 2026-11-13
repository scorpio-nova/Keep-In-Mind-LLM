"""Tiny native decoders: sliding-key offsets, no-op, fresh reset and KV noise."""
from types import SimpleNamespace
import json
import torch
from transformers import Gemma4TextConfig, Gemma4ForCausalLM, Ministral3Config, Ministral3ForCausalLM
from cross_family import text_forward,readout,noise_visual,head,ROOT
from hybrid_state import digest,inventory
from qwen_prepare import save

def main():
    torch.manual_seed(20261112)
    reports=[]
    for kind in ['gemma4','ministral3']:
        common=dict(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=128,
                    pad_token_id=0,bos_token_id=1,eos_token_id=2)
        if kind=='gemma4':
            config=Gemma4TextConfig(**common,global_head_dim=16,layer_types=['sliding_attention','full_attention'],
                  sliding_window=4,hidden_size_per_layer_input=0,attention_k_eq_v=False,num_kv_shared_layers=0)
            decoder=Gemma4ForCausalLM(config)
        else:
            config=Ministral3Config(**common,sliding_window=None,
                    rope_parameters={'rope_type':'default','rope_theta':10000.,
                                     'original_max_position_embeddings':64,'llama_4_scaling_beta':.1})
            decoder=Ministral3ForCausalLM(config)
        decoder.set_attn_implementation('eager');decoder.to('cuda').eval()
        model=SimpleNamespace(model=SimpleNamespace(language_model=decoder.model),lm_head=decoder.lm_head,
                config=SimpleNamespace(text_config=config),generation_config=decoder.generation_config)
        tokenizer=SimpleNamespace(decode=lambda ids,**kwargs:str(ids))
        prefix=torch.tensor([[3,4,5,6,7,8,9,10,11]],device='cuda')
        suffix=torch.tensor([[12,13]],device='cuda')
        visual=torch.tensor([True,True,False,False,False,False,False,True,False],device='cuda')
        with torch.inference_mode():
            source=text_forward(model,prefix).past_key_values
            before=digest(source)
            _,v=readout(model,tokenizer,source,suffix,first_logits_only=True)
            full=torch.cat([prefix,suffix],dim=1)
            native=head(model,text_forward(model,full).last_hidden_state).cpu()
            torch.testing.assert_close(v,native,atol=3e-5,rtol=1e-5)
            _,h=readout(model,tokenizer,source,suffix,visual,first_logits_only=True)
            noisy=noise_visual(source,visual)
            _,n=readout(model,tokenizer,noisy,suffix,visual,first_logits_only=True)
            assert torch.equal(h,n)
            reset=text_forward(model,prefix,None,visual).past_key_values
            _,r=readout(model,tokenizer,reset,suffix,visual,first_logits_only=True)
            assert digest(source)==before
        reports.append(dict(kind=kind,passed=True,visible_noop_max_abs_logits=(v-native).abs().max().item(),
                  noise_invariant=True,source_unchanged=True,cache_inventory=inventory(source)))
        del decoder,model,source,reset,noisy
        torch.cuda.empty_cache()
    save(ROOT/'TINY_CROSS_FAMILY_QUALIFICATION.json',dict(passed=True,results=reports))
    print(json.dumps(dict(passed=True,models=[x['kind'] for x in reports])))

if __name__=='__main__':main()
