"""GPU contract checks on random dense and MoE hybrid architectures, not results."""
from pathlib import Path
import json
import torch
import transformers
from run_hybrid import save
import hybrid_state as hs

ROOT=Path(__file__).resolve().parent


def main():
    torch.manual_seed(20261111)
    torch.backends.cuda.matmul.allow_tf32=False
    protocol=json.loads((ROOT/'protocol.json').read_text());reports=[]
    for name,spec in protocol['models'].items():
        config=transformers.AutoConfig.from_pretrained(spec['path'],local_files_only=True)
        t=config.text_config
        t.hidden_size=64;t.intermediate_size=128;t.num_hidden_layers=4
        t.num_attention_heads=4;t.num_key_value_heads=2;t.head_dim=16
        t.linear_num_key_heads=2;t.linear_num_value_heads=2
        t.linear_key_head_dim=8;t.linear_value_head_dim=8;t.linear_conv_kernel_dim=4
        t.layer_types=['linear_attention']*3+['full_attention']
        t.rope_parameters['mrope_section']=[2,3,3]
        t.rope_parameters['partial_rotary_factor']=1.
        if hasattr(t,'num_experts'):
            t.num_experts=4;t.num_experts_per_tok=2;t.moe_intermediate_size=32;t.shared_expert_intermediate_size=32
        v=config.vision_config
        v.hidden_size=32;v.intermediate_size=64;v.depth=1;v.num_heads=4;v.out_hidden_size=64
        config._attn_implementation='eager';t._attn_implementation='eager';v._attn_implementation='eager'
        model=transformers.AutoModelForImageTextToText.from_config(config,dtype=torch.float32).cuda().eval()
        vid=config.vision_start_token_id;image_id=config.image_token_id;end=config.vision_end_token_id
        ids=torch.tensor([[100,vid,image_id,image_id,image_id,image_id,end,101,102]],device='cuda')
        types=torch.tensor([[0,0,1,1,1,1,0,0,0]],device='cuda')
        grid=torch.tensor([[1,4,4]],device='cuda')
        pixels=torch.randn((16,v.in_channels*v.temporal_patch_size*v.patch_size**2),device='cuda')
        positions,_=model.model.get_rope_index(ids,types,image_grid_thw=grid,attention_mask=torch.ones_like(ids))
        with torch.inference_mode():
            original=model.model(input_ids=ids,pixel_values=pixels,image_grid_thw=grid,
                mm_token_type_ids=types,position_ids=positions,use_cache=True,return_dict=True).past_key_values
            base_digest=hs.digest(original)
            body=torch.tensor([[103,104,105,106]],device='cuda')
            body_pos=positions[:,:,-1:]+torch.arange(1,5,device='cuda').view(1,1,-1)
            cached=hs.clone(original)
            for i in range(4):hs.forward_text(model,body[:,i:i+1],body_pos[:,:,i:i+1],cached)
            full=torch.cat([ids,body],dim=1);pos=torch.cat([positions,body_pos],dim=-1)
            alltypes=torch.cat([types,torch.zeros_like(body)],dim=1)
            native=model.model(input_ids=full,pixel_values=pixels,image_grid_thw=grid,
                mm_token_type_ids=alltypes,position_ids=pos,use_cache=True,return_dict=True)
            # Native full-prefix versus incrementally consumed prefix, all state types.
            native_tensors=dict(hs.state_tensors(native.past_key_values));maxima={}
            for key,tensor in hs.state_tensors(cached):
                ref=native_tensors[key];delta=(tensor-ref).abs().max().item()
                maxima[key]=delta
                torch.testing.assert_close(tensor,ref,atol=3e-4,rtol=3e-4)
            visual=torch.zeros(full.shape[1],dtype=torch.bool,device='cuda');visual[1:7]=True
            suffix=torch.tensor([[107,108,109]],device='cuda')
            suffix_pos=pos[:,:,-1:]+torch.arange(1,4,device='cuda').view(1,1,-1)
            # Minimal tokenizer for the synthetic contract test.
            class Tok:
                def decode(self,values,**kwargs):return str(values)
            tok=Tok()
            _,h=hs.readout(model,tok,cached,suffix,suffix_pos,visual,3)
            noisy=hs.noise_visual_kv(cached,visual)
            _,hn=hs.readout(model,tok,noisy,suffix,suffix_pos,visual,3)
            assert torch.equal(h,hn),'Masked visual keys affected H'
            reset=hs.forward_text(model,full,pos,None,visual).past_key_values
            reset_again=hs.forward_text(model,full,pos,None,visual).past_key_values
            assert hs.digest(reset)==hs.digest(reset_again)
            assert hs.digest(original)==base_digest,'Source cache mutated'
            # A different real image changes H, while a fresh R is identical.
            other=model.model(input_ids=ids,pixel_values=pixels+torch.randn_like(pixels),image_grid_thw=grid,
                mm_token_type_ids=types,position_ids=positions,use_cache=True,return_dict=True).past_key_values
            assert hs.digest(original)!=hs.digest(other),'Image did not enter hybrid state'
            assert all(a.data_ptr()!=b.data_ptr() for (_,a),(_,b) in zip(hs.state_tensors(cached),hs.state_tensors(reset)))
            inv=hs.inventory(cached)
            assert any('conv_states' in x['name'] for x in inv) and any('recurrent_states' in x['name'] for x in inv)
            reports.append(dict(model=name,passed=True,architecture=config.model_type,
                native_chunk_vs_step_state_max_abs=max(maxima.values()),all_state_inventory=inv,
                masked_visual_noise_exact_invariance=True,independent_reset_exact=True,
                source_unchanged=True,image_changes_retained_state=True))
        del model,original,cached,native,other,reset,reset_again,noisy
        torch.cuda.empty_cache()
    save(ROOT/'TINY_QUALIFICATION.json',dict(passed=True,torch=torch.__version__,transformers=transformers.__version__,
        scope='Random tiny architectures; not a full-checkpoint generation or task-quality pass',reports=reports))
    print('BOTH_HYBRID_TINY_CONTRACTS_PASS',flush=True)


if __name__=='__main__':main()
