import json,base64,requests,time,sys
from pathlib import Path
sys.path.insert(0,"rebuttal")
import complete_ir3d_pilot_20261110 as c
case=next(x for x in json.loads((c.DATA/"manifest.json").read_text())["cases"] if x["case_id"]=="4cefadb26c1a2c6a")
conf=json.loads((c.WORK/c.PROFILES[0]["config"]).read_text())
image="data:image/png;base64,"+base64.b64encode((c.DATA/case["image"]).read_bytes()).decode()
payload={"model":c.PROFILES[0]["model"],"messages":[{"role":"system","content":"Follow the task and output format precisely. Do not include reasoning."},{"role":"user","content":[{"type":"text","text":c.NOTE},{"type":"image_url","image_url":{"url":image}}]}],"max_tokens":8192,"temperature":0,"chat_template_kwargs":{"enable_thinking":True},"separate_reasoning":False}
started=time.monotonic()
r=requests.post(conf["base_url"]+"/chat/completions",headers={"Authorization":"Bearer "+conf["api_key"]},json=payload,timeout=(10,180))
d=r.json();c.write(c.OUT/"qwen_channel_diagnostic.json",{"case":case["case_id"],"setting":{"enable_thinking":True,"separate_reasoning":False},"http":r.status_code,"elapsed":time.monotonic()-started,"response":d})
m=(d.get("choices") or [{}])[0].get("message",{});print(json.dumps({"http":r.status_code,"content_chars":len(m.get("content") or ""),"reasoning_chars":len(m.get("reasoning_content") or ""),"content_start":(m.get("content") or "")[:150]}))
