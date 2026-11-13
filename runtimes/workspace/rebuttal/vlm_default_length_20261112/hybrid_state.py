"""Native Transformers 5.20.2 hybrid cache intervention; no library patching."""
import copy
import hashlib
import torch


def state_tensors(cache):
    def walk(value, path):
        if isinstance(value, torch.Tensor):
            yield path, value
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                yield from walk(value[key], path+'.'+str(key))
        elif isinstance(value, (list, tuple)):
            for i,item in enumerate(value):
                yield from walk(item,path+'.'+str(i))
    for i,layer in enumerate(cache.layers):
        for attr in ['keys','values','conv_states','recurrent_states']:
            if hasattr(layer,attr):
                yield from walk(getattr(layer,attr),str(i)+'.'+attr)


def digest(cache):
    h=hashlib.sha256()
    for name,t in state_tensors(cache):
        h.update((name+str(tuple(t.shape))+str(t.dtype)).encode())
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def clone(cache):
    result=copy.deepcopy(cache)
    before=list(state_tensors(cache));after=list(state_tensors(result))
    assert len(before)==len(after)
    for (name,a),(other,b) in zip(before,after):
        assert name==other and a.shape==b.shape
        assert a.numel()==0 or a.data_ptr()!=b.data_ptr(),name
    return result


def inventory(cache):
    return [{'name':name,'shape':list(t.shape),'dtype':str(t.dtype),'device':str(t.device)}
            for name,t in state_tensors(cache)]


def masks(ids, start, blocked=None):
    """Separate full-attention key masking and current-token linear padding mask.

    Linear state is a retained aggregate in H; it has no per-image-token slots.
    In R a NEW cache is constructed, so no image-conditioned recurrent or conv
    state can survive. No pixels or multimodal encoder are accepted here.
    """
    q=ids.shape[1];length=start+q;device=ids.device
    keys=torch.arange(length,device=device)
    queries=torch.arange(start,length,device=device)
    allowed=keys[None,:]<=queries[:,None]
    linear=torch.ones((1,q),device=device,dtype=torch.bool)
    if blocked is not None:
        assert len(blocked)<=length
        blocked=blocked.to(device)
        allowed[:,:len(blocked)] &= ~blocked[None,:]
        n=max(0,min(len(blocked),length)-start)
        if n:linear[:,:n] &= ~blocked[start:start+n]
    attention=torch.zeros((1,1,q,length),device=device,dtype=torch.float32)
    attention.masked_fill_(~allowed[None,None],torch.finfo(torch.float32).min)
    return {'full_attention':attention,'linear_attention':linear}


def forward_text(model, ids, positions, cache=None, blocked=None):
    start=cache.get_seq_length() if cache is not None else 0
    return model.model.language_model(input_ids=ids,position_ids=positions,
        attention_mask=masks(ids,start,blocked),past_key_values=cache,use_cache=True,return_dict=True)


class AttentionAudit:
    def __init__(self,model,blocked):
        self.maximum=0.;self.calls=0;self.blocked=blocked
        self.handles=[layer.self_attn.register_forward_hook(self.hook)
            for layer in model.model.language_model.layers if hasattr(layer,'self_attn')]
        assert self.handles,'No full-attention layers audited'
    def hook(self,module,args,result):
        weights=result[1]
        assert weights is not None,'Use eager attention'
        idx=self.blocked.nonzero().flatten().to(weights.device)
        if idx.numel():
            maximum=weights.index_select(-1,idx).abs().max().item()
            assert maximum==0.,maximum
            self.maximum=max(self.maximum,maximum)
        self.calls+=1
    def close(self):
        for h in self.handles:h.remove()


def readout(model,tokenizer,source,suffix,suffix_positions,blocked,first_logits_only=False):
    cache=clone(source)
    audit=AttentionAudit(model,blocked) if blocked is not None else None
    try:
        output=forward_text(model,suffix,suffix_positions,cache,blocked)
        logits=model.lm_head(output.last_hidden_state[:,-1]).float()
        first=logits.detach().cpu();tokens=[]
        eos=model.generation_config.eos_token_id
        eos={eos} if isinstance(eos,int) else set(eos or [])
        last_position=suffix_positions[:,:,-1:]
        i=0
        stop='native_context_exhausted'
        while cache.get_seq_length() < model.config.text_config.max_position_embeddings:
            assert torch.isfinite(logits).all(),'Nonfinite answer logits'
            token=int(logits.argmax(-1).item());tokens.append(token)
            if token in eos:stop='eos';break
            if first_logits_only:stop='logit_audit';break
            ids=torch.tensor([[token]],device=suffix.device)
            output=forward_text(model,ids,last_position+i+1,cache,blocked)
            logits=model.lm_head(output.last_hidden_state[:,-1]).float()
            i+=1
        return dict(answer=tokenizer.decode(tokens,skip_special_tokens=True),answer_token_ids=tokens,
            generated_tokens=len(tokens),hit_token_budget=False,
            stop_reason=stop,
            visual_attention_max=audit.maximum if audit else None,
            audited_full_attention_calls=audit.calls if audit else 0,
            first_answer_computed_after_intervention=True),first
    finally:
        if audit:audit.close()


def noise_visual_kv(source,visual):
    cache=clone(source);count=0
    for layer in cache.layers:
        for attr in ['keys','values']:
            t=getattr(layer,attr,None)
            if isinstance(t,torch.Tensor) and t.numel():
                idx=visual.to(t.device)
                t[:,:,idx,:]=torch.randn_like(t[:,:,idx,:])*.1
                count+=1
    assert count>0
    return cache
