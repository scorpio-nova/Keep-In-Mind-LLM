"""Native Gemma4/Ministral3 V/H/R intervention with cache-offset audits.

Generation has no experiment-defined token limit. Model native context capacity,
EOS, and the preparation protocol's READY marker are the only length stops.
"""
from pathlib import Path
import argparse
import copy
import json
import re
import time
import traceback
import torch
from hybrid_state import digest, inventory, clone
from qwen_prepare import save, sha

ROOT=Path(__file__).resolve().parent

def head(model,hidden):
    logits=model.lm_head(hidden[:,-1])
    cap=getattr(model.config.text_config,'final_logit_softcapping',None)
    if cap is not None:logits=torch.tanh(logits/cap)*cap
    return logits.float()

def text_forward(model,ids,cache=None,blocked=None):
    start=cache.get_seq_length() if cache is not None else 0
    mask=torch.ones((1,start+ids.shape[1]),device=ids.device,dtype=torch.long)
    if blocked is not None:mask[:,:len(blocked)][:,blocked]=0
    positions=torch.arange(start,start+ids.shape[1],device=ids.device).unsqueeze(0)
    return model.model.language_model(input_ids=ids,attention_mask=mask,position_ids=positions,
              past_key_values=cache,use_cache=True,return_dict=True)

class Audit:
    def __init__(self,model,blocked):
        self.blocked=blocked;self.total=0;self.calls=0;self.maximum=0.
        self.handles=[l.self_attn.register_forward_hook(self.hook) for l in model.model.language_model.layers]
    def hook(self,module,args,result):
        weights=result[1]
        assert weights is not None,'Eager attention required for audits'
        # Sliding caches have evicted positions: map absolute visual positions to
        # the keys actually returned to this attention call.
        offset=self.total-weights.shape[-1]
        assert offset>=0
        idx=self.blocked.nonzero().flatten()-offset
        idx=idx[(idx>=0)&(idx<weights.shape[-1])].to(weights.device)
        maximum=weights.index_select(-1,idx).abs().max().item() if idx.numel() else 0.
        assert maximum==0.,maximum
        self.maximum=max(self.maximum,maximum);self.calls+=1
    def close(self):
        for handle in self.handles:handle.remove()

def readout(model,tokenizer,source,suffix,blocked=None,first_logits_only=False):
    cache=clone(source)
    audit=Audit(model,blocked) if blocked is not None else None
    try:
        if audit:audit.total=cache.get_seq_length()+suffix.shape[1]
        out=text_forward(model,suffix,cache,blocked);cache=out.past_key_values
        logits=head(model,out.last_hidden_state);first=logits.detach().cpu();tokens=[]
        eos=model.generation_config.eos_token_id
        eos={eos} if isinstance(eos,int) else set(eos or [])
        stop='native_context_exhausted'
        while cache.get_seq_length()<model.config.text_config.max_position_embeddings:
            assert torch.isfinite(logits).all()
            token=int(logits.argmax(-1).item());tokens.append(token)
            if token in eos:stop='eos';break
            if first_logits_only:stop='logit_audit';break
            t=torch.tensor([[token]],device=suffix.device)
            if audit:audit.total=cache.get_seq_length()+1
            out=text_forward(model,t,cache,blocked);cache=out.past_key_values
            logits=head(model,out.last_hidden_state)
        return dict(answer=tokenizer.decode(tokens,skip_special_tokens=True),answer_token_ids=tokens,
                    generated_tokens=len(tokens),stop_reason=stop,hit_token_budget=False,
                    visual_attention_max=audit.maximum if audit else None,
                    audited_attention_calls=audit.calls if audit else 0,
                    first_answer_computed_after_intervention=True),first
    finally:
        if audit:audit.close()

def prepare(model,processor,image,p,replay=None):
    messages=[{'role':'user','content':[{'type':'image','image':image},
               {'type':'text','text':p['observation_prompt']}]}]
    chat_kwargs={'enable_thinking':False} if model.config.model_type=='gemma4' else {}
    encoded=processor.apply_chat_template(messages,tokenize=True,return_dict=True,
                 return_tensors='pt',add_generation_prompt=True,**chat_kwargs).to('cuda:0')
    # Pixel tensors must match BF16 weights; integer token and patch positions stay integer.
    for k,v in encoded.items():
        if isinstance(v,torch.Tensor) and v.is_floating_point():encoded[k]=v.to(model.dtype)
    ids=encoded['input_ids'];initial=ids.shape[1]
    out=model.model(**encoded,use_cache=True,return_dict=True)
    cache=out.past_key_values;logits=head(model,out.last_hidden_state)
    tokenizer=processor.tokenizer;tokens=[];closure=[]
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos or [])
    def consume(token):
        nonlocal cache,ids,logits
        t=torch.tensor([[token]],device=ids.device)
        out=text_forward(model,t,cache);cache=out.past_key_values
        ids=torch.cat([ids,t],dim=1);logits=head(model,out.last_hidden_state)
    stop='native_context_exhausted'
    if replay:
        assert ids[0].tolist()==replay['initial_token_ids']
        for token in replay['preparation_token_ids']:tokens.append(token);consume(token)
        stop=replay['stop_reason']
    else:
        while ids.shape[1]<model.config.text_config.max_position_embeddings:
            assert torch.isfinite(logits).all()
            token=int(logits.argmax(-1).item());tokens.append(token);consume(token)
            text=tokenizer.decode(tokens,skip_special_tokens=True)
            if re.search(r'\bREADY[ \t]*$',text.rstrip()):stop='ready';break
            if token in eos:stop='eos';break
    # Derive turn closure and question suffix from this checkpoint's own template.
    # A unique sentinel avoids encoding/decoding any realized description token.
    sentinel='VLM_RECORD_BOUNDARY_70932'
    full_text=processor.apply_chat_template(messages+[
        {'role':'assistant','content':sentinel},{'role':'user','content':p['question']}],
        tokenize=False,add_generation_prompt=True,**chat_kwargs)
    assert full_text.count(sentinel)==1
    tail=full_text.split(sentinel)[1]
    tail_ids=tokenizer.encode(tail,add_special_tokens=False)
    # The native closing token may already have been emitted as EOS.
    if tokens and tail_ids and tokens[-1]==tail_ids[0]:tail_ids=tail_ids[1:]
    # Keep closing tokens in the shared prefix, before the question branch point.
    if model.config.model_type=='gemma4':boundary=tokenizer.convert_tokens_to_ids('<|turn>')
    else:boundary=tokenizer.convert_tokens_to_ids('[INST]')
    assert boundary in tail_ids,('Question boundary missing',tail_ids)
    split=tail_ids.index(boundary)
    for token in tail_ids[:split]:closure.append(token);consume(token)
    suffix=torch.tensor([tail_ids[split:]],device=ids.device)
    visual=torch.zeros(ids.shape[1],dtype=torch.bool,device=ids.device)
    for key in ['image_token_id','image_token_index','boi_token_id','eoi_token_id']:
        token_id=getattr(model.config,key,None)
        if token_id is not None:visual|=ids[0].eq(token_id)
    # Pixtral's image row/terminal delimiter tokens are visual placeholders too.
    if model.config.model_type=='mistral3':
        for spelling in ['[IMG_BREAK]','[IMG_END]']:
            token_id=tokenizer.convert_tokens_to_ids(spelling)
            if token_id is not None and token_id!=tokenizer.unk_token_id:visual|=ids[0].eq(token_id)
    assert visual.any() and not visual[initial:].any()
    record=dict(initial_token_ids=encoded['input_ids'][0].tolist(),prefix_token_ids=ids[0].tolist(),
       preparation_token_ids=tokens,preparation_tokens=len(tokens),preparation=tokenizer.decode(tokens,skip_special_tokens=True),
       closure_token_ids=closure,suffix_token_ids=suffix[0].tolist(),stop_reason=stop,ready_observed=stop=='ready',
       visual_positions=visual.nonzero().flatten().tolist(),thinking_disabled=True,
       question_seen_during_preparation=False,all_emitted_tokens_consumed_into_cache=True)
    return dict(ids=ids,cache=cache,visual=visual,suffix=suffix,encoded=encoded,record=record)

def noise_visual(source,visual):
    result=clone(source);total=source.get_seq_length();changed=0
    for layer in result.layers:
        for attr in ['keys','values']:
            tensor=getattr(layer,attr,None)
            if not isinstance(tensor,torch.Tensor) or not tensor.numel():continue
            offset=total-tensor.shape[-2]
            idx=visual.nonzero().flatten()-offset
            idx=idx[(idx>=0)&(idx<tensor.shape[-2])].to(tensor.device)
            if idx.numel():tensor[:,:,idx,:]=torch.randn_like(tensor[:,:,idx,:])*.1;changed+=1
    assert changed
    return result

def native_replay_first(model,state):
    """Native multimodal wrapper, preserving the actual incremental schedule.

    BF16 full-prefix batching changes reduction order. The causal no-op instead
    compares native and intervention paths with the SAME initial image forward,
    every realized token consumed separately, and the same question suffix.
    """
    encoded=dict(state['encoded'])
    output=model(**encoded,use_cache=True,logits_to_keep=1,return_dict=True)
    cache=output.past_key_values
    device=state['ids'].device
    for token in state['record']['preparation_token_ids']+state['record']['closure_token_ids']:
        length=cache.get_seq_length()
        output=model(input_ids=torch.tensor([[token]],device=device),
           attention_mask=torch.ones((1,length+1),dtype=torch.long,device=device),
           position_ids=torch.tensor([[length]],device=device),past_key_values=cache,
           use_cache=True,logits_to_keep=1,return_dict=True)
        cache=output.past_key_values
    length=cache.get_seq_length();suffix=state['suffix']
    output=model(input_ids=suffix,
       attention_mask=torch.ones((1,length+suffix.shape[1]),dtype=torch.long,device=device),
       position_ids=torch.arange(length,length+suffix.shape[1],device=device).unsqueeze(0),
       past_key_values=cache,use_cache=True,logits_to_keep=1,return_dict=True)
    return output.logits[:,-1].float().cpu()

def evaluate(model,processor,state,out,common):
    source=state['cache'];before=digest(source)
    # No inherited KV/state and no vision encoder inputs in this re-encoding call.
    reset=text_forward(model,state['ids'],None,state['visual']).past_key_values
    first={}
    for arm,cache,blocked in [('V',source,None),('H',source,state['visual']),('R',reset,state['visual'])]:
        path=out/(common['case_id']+'_'+arm+'.json')
        if path.exists():
            old=json.loads(path.read_text());assert old['protocol_sha256']==common['protocol_sha256']
            _,first[arm]=readout(model,processor.tokenizer,cache,state['suffix'],blocked,first_logits_only=True)
            assert first[arm].argmax().item()==old['answer_token_ids'][0], 'Replayed first token changed'
        else:
            result,first[arm]=readout(model,processor.tokenizer,cache,state['suffix'],blocked)
            save(path,{**common,**result,'arm':arm,'status':'generated'})
    noisy=noise_visual(source,state['visual'])
    _,noise=readout(model,processor.tokenizer,noisy,state['suffix'],state['visual'],first_logits_only=True)
    assert torch.equal(noise,first['H']),'Blocked visual KV noise changed logits'
    del noisy
    full=torch.cat([state['ids'],state['suffix']],dim=1)
    encoded=dict(state['encoded']);encoded.update(input_ids=full,attention_mask=torch.ones_like(full))
    if 'mm_token_type_ids' in encoded:
        types=encoded['mm_token_type_ids'];encoded['mm_token_type_ids']=torch.cat([types,
            torch.zeros((1,full.shape[1]-types.shape[1]),device=full.device,dtype=types.dtype)],dim=1)
    native=model(**encoded,use_cache=False,logits_to_keep=1,return_dict=True).logits[:,-1].float().cpu()
    delta=(native-first['V']).abs().max().item()
    assert native.argmax().item()==first['V'].argmax().item(),'Native visible readout greedy token changed'
    matched=native_replay_first(model,state)
    torch.testing.assert_close(matched,first['V'],atol=0.,rtol=0.)
    assert digest(source)==before
    prior=out/(common['case_id']+'_audit.json')
    if prior.exists():
        history=out/'audit_history'/(common['case_id']+'_original_batch_audit.json')
        if not history.exists():save(history,json.loads(prior.read_text()))
    save(out/(common['case_id']+'_audit.json'),{**common,'status':'audit_passed',
        'cache_inventory':inventory(source),'visible_native_noop_max_abs_logits':delta,
        'native_full_batch_comparison':'Numerical sensitivity diagnostic; native greedy first token must agree.',
        'native_matched_schedule_max_abs_logits':(matched-first['V']).abs().max().item(),
        'noop_atol':0.,'noop_rtol':0.,'noop_same_greedy_token':True,
        'noop_schedule':'Native multimodal prefill, every realized token incrementally, then question suffix; identical to retained-state construction.',
        'visual_KV_noise_max_abs_logits':0.,'source_all_state_unchanged':True,
        'reset_all_layer_states_created_fresh':True,'reset_exact_same_tokens_and_original_positions':True,
        'reset_has_no_pixel_or_vision_encoder_path':True})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['gemma31','ministral14'],required=True)
    args=ap.parse_args()
    from transformers import AutoProcessor,AutoModelForImageTextToText
    import transformers
    from PIL import Image
    p=json.loads((ROOT/'protocol.json').read_text())
    repo,revision=json.loads((ROOT/'MODEL_REVISIONS.json').read_text())[args.model]
    path=ROOT/'models'/repo.replace('/','--')
    tokenizer_options={'fix_mistral_regex':True} if args.model=='ministral14' else {}
    processor=AutoProcessor.from_pretrained(path,local_files_only=True,**tokenizer_options)
    torch.manual_seed(p['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,local_files_only=True,
           attn_implementation='eager',device_map='auto',max_memory={i:'66GiB' for i in range(torch.cuda.device_count())}).eval()
    devices={str(parameter.device) for parameter in model.parameters()}
    assert all(device.startswith('cuda') for device in devices), devices
    placement=getattr(model,'hf_device_map',None) or {'all_parameters':','.join(sorted(devices))}
    save(ROOT/(args.model+'_ENVIRONMENT.json'),dict(repo=repo,revision=revision,torch=torch.__version__,
         transformers=transformers.__version__,dtype='bfloat16',decode='greedy',thinking_enabled=False,
         native_context=model.config.text_config.max_position_embeddings,no_experimental_generation_limit=True,
         device_map={k:str(v) for k,v in placement.items()},generation_config=model.generation_config.to_dict()))
    data=Path(p['data_root']);assert sha(data/'manifest.json')==p['data_manifest_sha256']
    cases=json.loads((data/'manifest.json').read_text())['cases']
    out=ROOT/'results'/args.model;out.mkdir(parents=True,exist_ok=True);start=time.time()
    for i,case in enumerate(cases):
        cid=case['case_id'];common=dict(model=args.model,case_id=cid,n_objects=case['n_objects'],
           image_sha256=case['image_sha256'],protocol_sha256=sha(ROOT/'protocol.json'))
        existing_audit=out/(cid+'_audit.json')
        if existing_audit.exists() and 'native_matched_schedule_max_abs_logits' in json.loads(existing_audit.read_text()):continue
        assert sha(data/case['image'])==case['image_sha256']
        prep=out/(cid+'_preparation.json')
        replay=json.loads(prep.read_text()) if prep.exists() else None
        try:
            with torch.inference_mode():
                state=prepare(model,processor,Image.open(data/case['image']).convert('RGB'),p,replay)
                if replay is None:save(prep,{**common,**state['record'],'status':'generated'})
                evaluate(model,processor,state,out,common)
                del state
            torch.cuda.empty_cache()
        except Exception as error:
            save(out/(cid+'_error.json'),{**common,'error':str(error),'traceback':traceback.format_exc(), 'status':'execution_error'})
            raise
        save(ROOT/(args.model+'_PROGRESS.json'),dict(status='running',completed=i+1,total=len(cases),
            elapsed_seconds=time.time()-start,last_case=cid))
    save(ROOT/(args.model+'_PROGRESS.json'),dict(status='completed',completed=len(cases),elapsed_seconds=time.time()-start))

if __name__=='__main__':main()
