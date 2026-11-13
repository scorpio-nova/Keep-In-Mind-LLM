import sys,json,base64,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,"rebuttal")
import complete_ir3d_pilot_20261110 as c
p=c.PROFILES[0]
case=json.loads((c.DATA/"manifest.json").read_text())["cases"][1]
image="data:image/png;base64,"+base64.b64encode((c.DATA/case["image"]).read_bytes()).decode()
def probe(mode):
 conf=json.loads((c.WORK/p["config"]).read_text())
 conf["qwen_template_kwargs"]=None if mode=="default" else {"enable_thinking":True}
 run=c.OUT/"qwen_template_diagnostics"/mode
 for d in ["requests","scenes","renders"]:(run/d).mkdir(parents=True,exist_ok=True)
 rec=c.call(dict(p,reuse_original=False),conf,case,"note",c.NOTE,image,run,threading.Event())
 print(json.dumps({"mode":mode,"case":case["case_id"],"chars":len(rec.get("content","")),"usage":rec.get("response",{}).get("usage")}),flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(probe,["default","thinking_true"]))
