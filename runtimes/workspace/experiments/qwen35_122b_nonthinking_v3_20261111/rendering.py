"""Explicit full text replay with unchanged model role tokens and task prompts."""
import hashlib


def adapted_template(tokenizer, key):
    original=tokenizer.chat_template
    if key=='qwen122':
        old='{%- if loop.index0 > ns.last_query_index %}'
        new='{%- if (preserve_thinking is defined and preserve_thinking) or loop.index0 > ns.last_query_index %}'
        assert original.count(old)==1
        return original.replace(old,new)
    return original


def render(tokenizer, key, messages, thinking, preserve=True):
    packed=[];substitutions=[];audit=[]
    for i,msg in enumerate(messages):
        item={'role':msg['role'],'content':msg.get('content','')}
        if msg['role']=='assistant':
            # Template trim filters must not modify generated history bytes.
            seed=hashlib.sha256((str(i)+repr(msg)).encode()).hexdigest()
            final_marker='HISTORY_FINAL_'+seed
            item['content']=final_marker
            substitutions.append((final_marker,msg.get('content','')))
            reason=msg.get('reasoning_content')
            if thinking:
                if preserve and reason is not None:
                    marker='HISTORY_REASONING_'+seed
                    item['reasoning_content']=marker
                    substitutions.append((marker,reason))
                else:item['reasoning_content']=''
            audit.append(dict(message_index=i,reasoning_sha256=hashlib.sha256((reason or '').encode()).hexdigest(),
                reasoning_chars=len(reason or ''),final_sha256=hashlib.sha256(msg.get('content','').encode()).hexdigest(),
                expected_reasoning_occurrences=int(thinking and preserve and reason is not None)))
        packed.append(item)
    text=tokenizer.apply_chat_template(packed,chat_template=adapted_template(tokenizer,key) if thinking else tokenizer.chat_template,tokenize=False,
        add_generation_prompt=True,enable_thinking=thinking,preserve_thinking=preserve)
    if key=='qwen122' and not thinking:
        assert text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'), 'Nonthinking generation prefix mismatch'
    for marker,value in substitutions:
        assert text.count(marker)==1, 'History omitted or duplicated by template'
        text=text.replace(marker,value)
    assert 'HISTORY_REASONING_' not in text and 'HISTORY_FINAL_' not in text
    return text,audit


def probe(tokenizer,key,thinking):
    messages=[dict(role='system',content='SYSTEM'),dict(role='user',content='INIT')]
    reasons=['  REASONING_SENTINEL_ONE\n\n','\nREASONING_SENTINEL_TWO  ']
    for i,reason in enumerate(reasons):
        messages.extend([dict(role='assistant',content='FINAL_'+str(i),reasoning_content=reason if thinking else None),
                         dict(role='user',content='QUERY_'+str(i))])
    rows=[]
    for preserve in [False,True]:
        text,audit=render(tokenizer,key,messages,thinking,preserve)
        expected=int(thinking and preserve)
        assert all(text.count(reason)==expected for reason in reasons)
        assert text.count('FINAL_0')==text.count('FINAL_1')==1
        rows.append(dict(preserve=preserve,rendered_prompt=text,audit=audit,
            original_reasoning_occurrences=[text.count(x) for x in reasons]))
    return dict(key=key,passed=True,enable_thinking=thinking,original_template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        adapted_template_sha256=hashlib.sha256((adapted_template(tokenizer,key) if thinking else tokenizer.chat_template).encode()).hexdigest(),rows=rows)
