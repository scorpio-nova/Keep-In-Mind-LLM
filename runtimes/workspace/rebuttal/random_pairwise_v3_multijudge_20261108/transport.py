"""Preserve routed DeepSeek SSE bytes; urllib honors macOS system proxy routing."""
import json
import time
import urllib.request
import urllib.error


def deepseek_stream(endpoint,key,body,directory):
    request=urllib.request.Request(endpoint,data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    try:response=urllib.request.urlopen(request,timeout=1800)
    except urllib.error.HTTPError as exc:
        data=exc.read();(directory/'response.bin').write_bytes(data)
        return exc.code,None
    content=[];reasoning=[];usage={};model=None;finish=None;ident=None;updated=0;done=False
    with response,(directory/'response.bin').open('wb') as out:
        for line in response:
            out.write(line)
            if not line.startswith(b'data:'):continue
            raw=line[5:].strip()
            if raw==b'[DONE]':done=True;break
            if not raw:continue
            chunk=json.loads(raw)
            if chunk.get('error'):raise ValueError('DeepSeek streaming API returned error: '+str(chunk['error'])[:200])
            if chunk.get('model'):model=chunk['model']
            if chunk.get('id'):ident=chunk['id']
            if chunk.get('usage'):usage=chunk['usage']
            for choice in chunk.get('choices',[]):
                delta=choice.get('delta',{})
                if delta.get('content'):content.append(delta['content'])
                if delta.get('reasoning_content'):reasoning.append(delta['reasoning_content'])
                if choice.get('finish_reason'):finish=choice['finish_reason']
            if time.time()-updated>5:
                out.flush();(directory/'stream_progress.json').write_text(json.dumps(dict(at=time.time(),content_characters=sum(map(len,content)),reasoning_characters=sum(map(len,reasoning)),model=model)))
                updated=time.time()
    if not done:raise ValueError('DeepSeek stream lacks terminal DONE marker; preserve raw stream and mark unknown')
    if not usage:raise ValueError('DeepSeek stream lacks usage; preserve raw stream and mark unknown')
    return 200,dict(id=ident,model=model,choices=[dict(index=0,finish_reason=finish,message=dict(role='assistant',content=''.join(content),reasoning_content=''.join(reasoning)))],usage=usage,assembled_from_preserved_sse=True)
