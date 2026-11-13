import sys,json,time,shutil,threading
from pathlib import Path
sys.path.insert(0,"rebuttal")
import complete_ir3d_pilot_20261110 as c
started=time.monotonic()
while json.loads((c.OUT/"STATUS.json").read_text())["status"]!="complete_attempts_scored":
 if time.monotonic()-started>1800:raise TimeoutError("Main suite did not finalize")
 time.sleep(5)
p=c.PROFILES[1];run=c.DATA/"runs/beeapi_glm53_flash_development_completion_20261110"
case=next(x for x in json.loads((c.DATA/"manifest.json").read_text())["cases"] if x["case_id"]=="fee3faea079427dc")
f=run/"requests"/(case["case_id"]+"_G4_image_note.json")
old=json.loads(f.read_text());raw=run/old.get("raw_stream_file","does-not-exist")
# Only recover the unrecorded transport body, never a generated invalid answer.
events=[json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
upstream_error=any(e.get("error") for e in events)
substantive=any((x.get("delta",{}).get("content") or "").strip() or (x.get("delta",{}).get("reasoning_content") or "").strip() for e in events for x in e.get("choices",[]))
recover=not old.get("content") and upstream_error and not substantive
if recover:
 hist=run/"transport_implementation_history"/f.name;c.write(hist,old)
 c.write(run/"TRANSPORT_AMENDMENT.json",{"reason":"HTTP200 SSE contained only role/blank placeholders then upstream_error, with no generated text or reasoning. Preserve error event and restore this missing transport condition; corrected client SSE error detection.","old_record":str(hist),"old_sha256":c.sha(hist),"no_recovery_of_generated_invalid_outputs":True})
 f.unlink()
 conf=json.loads((c.WORK/p["config"]).read_text());conf["api_key"]=c.env_values()[p["credential"]]
 prompt=(c.DATA/"sources/prompts_vlm_estimate_params.txt").read_text().replace("provided image","available scene evidence").replace("based on the image analysis","based on the available scene evidence")
 row=c.one_case(p,conf,case,run,threading.Event(),prompt)
 report=json.loads((run/"results.json").read_text());report["results"]=[row if r["case_id"]==case["case_id"] else r for r in report["results"]];c.write(run/"results.json",report)
# Qwen's subsequent score refresh will incorporate this run after completion.
c.write(c.OUT/"GLM_TRANSPORT_STATUS.json",{"status":"complete_attempts_scored","recovery_requested":recover,"valid":json.loads(f.read_text()).get("valid_scene",False)})
