"""Generate one description per image, branch V/H/R from all hybrid states."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import traceback


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)


def prepare(model,processor,image,protocol,replay=None):
    import torch
    from hybrid_state import forward_text
    encoded=processor.apply_chat_template([{'role':'user','content':[
        {'type':'image','image':image},{'type':'text','text':protocol['observation_prompt']}]}],
        tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True,
        enable_thinking=False).to('cuda:0')
    ids=encoded['input_ids']
    positions,_=model.model.get_rope_index(ids,encoded['mm_token_type_ids'],
        image_grid_thw=encoded['image_grid_thw'],attention_mask=encoded['attention_mask'])
    output=model.model(**encoded,position_ids=positions,use_cache=True,return_dict=True)
    cache=output.past_key_values
    initial_length=ids.shape[1];initial_positions=positions.clone()
    logits=model.lm_head(output.last_hidden_state[:,-1]).float()
    tokens=[];closure=[];tokenizer=processor.tokenizer
    eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos or [])
    end=tokenizer.convert_tokens_to_ids('<|im_end|>')
    assert isinstance(end,int) and end!=tokenizer.unk_token_id
    def consume(token):
        nonlocal ids,positions,cache,logits
        t=torch.tensor([[token]],device=ids.device);pos=positions[:,:,-1:]+1
        out=forward_text(model,t,pos,cache)
        cache=out.past_key_values;logits=model.lm_head(out.last_hidden_state[:,-1]).float()
        ids=torch.cat([ids,t],dim=1);positions=torch.cat([positions,pos],dim=-1)
    if replay is not None:
        assert encoded['input_ids'][0].tolist()==replay['initial_token_ids'],'Preparation inputs changed'
        for token in replay['preparation_token_ids']:tokens.append(token);consume(token)
        stop=replay['stop_reason']
    if replay is None or replay['stop_reason']=='budget':
        import re
        stop='native_context_exhausted'
        while ids.shape[1] < model.config.text_config.max_position_embeddings:
            assert torch.isfinite(logits).all(),'Nonfinite preparation logits'
            token=int(logits.argmax(-1).item());tokens.append(token);consume(token)
            text=tokenizer.decode(tokens,skip_special_tokens=True)
            if re.search(r'\bREADY[ \t]*$',text.rstrip()):stop='ready';break
            if token in eos:stop='eos';break
    if tokens[-1]!=end:closure.append(end);consume(end)
    prefix_length=ids.shape[1]
    # Same question and chat turn as the previous Qwen3-VL experiment.
    # Use the model's disabled-thinking assistant header for this checkpoint.
    assistant_header=tokenizer.apply_chat_template([{'role':'user','content':protocol['question']}],
        tokenize=False,add_generation_prompt=True,enable_thinking=False).split('<|im_end|>')[-1]
    assert assistant_header.startswith('\n<|im_start|>assistant'),repr(assistant_header)
    suffix_text='\n<|im_start|>user\n'+protocol['question']+'<|im_end|>'+assistant_header
    suffix=torch.tensor([tokenizer.encode(suffix_text,add_special_tokens=False)],device=ids.device)
    suffix_positions=positions[:,:,-1:]+torch.arange(1,suffix.shape[1]+1,device=ids.device).view(1,1,-1)
    # Verify full native M-RoPE agrees with the consumed prefix and later question.
    full_ids=torch.cat([ids,suffix],dim=1)
    full_types=torch.cat([encoded['mm_token_type_ids'],torch.zeros((1,full_ids.shape[1]-initial_length),device=ids.device,dtype=encoded['mm_token_type_ids'].dtype)],dim=1)
    full_positions,_=model.model.get_rope_index(full_ids,full_types,image_grid_thw=encoded['image_grid_thw'],attention_mask=torch.ones_like(full_ids))
    assert torch.equal(full_positions[:,:,:prefix_length],positions),'M-RoPE prefix drift'
    assert torch.equal(full_positions[:,:,prefix_length:],suffix_positions),'M-RoPE suffix drift'
    visual=torch.zeros(prefix_length,device=ids.device,dtype=torch.bool)
    for key in ['image_token_id','video_token_id','vision_start_token_id','vision_end_token_id']:
        value=getattr(model.config,key,None)
        if value is not None:visual |= ids[0].eq(value)
    assert visual.any() and not visual[initial_length:].any()
    record=dict(initial_token_ids=encoded['input_ids'][0].tolist(),prefix_token_ids=ids[0].tolist(),
        preparation_token_ids=tokens,closure_token_ids=closure,stop_reason=stop,
        preparation=tokenizer.decode(tokens,skip_special_tokens=True),preparation_tokens=len(tokens),
        ready_observed=stop=='ready',initial_prefix_length=initial_length,prefix_length=prefix_length,
        visual_positions=visual.nonzero().flatten().tolist(),suffix_token_ids=suffix[0].tolist(),
        question_seen_during_preparation=False,all_emitted_tokens_consumed_into_cache=True,
        thinking_disabled=True)
    return dict(ids=ids,positions=positions,cache=cache,visual=visual,suffix=suffix,
        suffix_positions=suffix_positions,record=record,encoded=encoded,initial_positions=initial_positions)


def evaluate(model,processor,state,protocol,out,common):
    import torch
    import hybrid_state as hs
    before=hs.digest(state['cache']);inv=hs.inventory(state['cache'])
    assert any('conv_states' in x['name'] for x in inv)
    assert any('recurrent_states' in x['name'] for x in inv)
    # A fresh call with no cache/pixels reconstructs EVERY layer's state from text.
    reset=hs.forward_text(model,state['ids'],state['positions'],None,state['visual']).past_key_values
    reset_inv=hs.inventory(reset)
    assert [(x['name'],x['shape']) for x in inv]==[(x['name'],x['shape']) for x in reset_inv]
    assert all(a.data_ptr()!=b.data_ptr() for (_,a),(_,b) in zip(hs.state_tensors(state['cache']),hs.state_tensors(reset)))
    first={}
    for arm,cache,blocked in [('V',state['cache'],None),('H',state['cache'],state['visual']),('R',reset,state['visual'])]:
        path=out/(common['case_id']+'_'+arm+'.json')
        if path.exists():
            old=json.loads(path.read_text());assert old['protocol_sha256']==common['protocol_sha256']
            # Never regenerate an existing answer. Only recompute first logits for checks.
            _,first[arm]=hs.readout(model,processor.tokenizer,cache,state['suffix'],state['suffix_positions'],blocked,first_logits_only=True)
        else:
            result,first[arm]=hs.readout(model,processor.tokenizer,cache,state['suffix'],state['suffix_positions'],blocked)
            save(path,{**common,**result,'arm':arm,'status':'generated'})
    noisy=hs.noise_visual_kv(state['cache'],state['visual'])
    _,noisy_logits=hs.readout(model,processor.tokenizer,noisy,state['suffix'],state['suffix_positions'],state['visual'],first_logits_only=True)
    noise_delta=(noisy_logits-first['H']).abs().max().item()
    assert noise_delta==0.,noise_delta
    del noisy
    # Full multimodal re-forward tests cached V against the native complete prefix.
    # It includes exactly the same realized description/closure tokens, not a new sample.
    encoded=dict(state['encoded'])
    full=torch.cat([state['ids'],state['suffix']],dim=1)
    encoded.update(input_ids=full,attention_mask=torch.ones_like(full),
        position_ids=torch.cat([state['positions'],state['suffix_positions']],dim=-1))
    if 'mm_token_type_ids' in encoded:
        encoded['mm_token_type_ids']=torch.cat([encoded['mm_token_type_ids'],
            torch.zeros((1,full.shape[1]-encoded['mm_token_type_ids'].shape[1]),device=full.device,dtype=encoded['mm_token_type_ids'].dtype)],dim=1)
    native=model.model(**encoded,use_cache=False,return_dict=True)
    logits=model.lm_head(native.last_hidden_state[:,-1]).float().cpu()
    delta=(logits-first['V']).abs().max().item()
    torch.testing.assert_close(logits,first['V'],atol=3e-3,rtol=1e-4)
    assert logits.argmax().item()==first['V'].argmax().item()
    assert hs.digest(state['cache'])==before
    save(out/(common['case_id']+'_audit.json'),{**common,'status':'audit_passed',
        'cache_inventory':inv,'visible_native_noop_max_abs_logits':delta,
        'visual_KV_noise_max_abs_logits':noise_delta,'source_all_state_unchanged':True,
        'reset_all_layer_states_created_fresh':True,'reset_has_no_pixel_or_vision_encoder_path':True,
        'reset_exact_same_tokens_and_original_positions':True,'prefix_state_sha256':before})

