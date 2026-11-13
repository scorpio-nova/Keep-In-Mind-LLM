import sys,json,shutil,time
from pathlib import Path
sys.path.insert(0,"rebuttal")
import complete_ir3d_pilot_20261110 as c
p=dict(c.PROFILES[0],reuse_original=False,output_name="sqz_qwen36_27b_thinking_completion_20261110",run_id="sqz-qwen3-6-27b-thinking-completion-20261110",label="Qwen 27B · thinking开启（完整六图）",config_overrides={"qwen_template_kwargs":{"enable_thinking":True}},completion_kind="full_new_setting",scope="Six-scene development follow-up: explicit enable_thinking=True, budgets8192/16384, one generation per slot; includes one predeclared API-template diagnostic note reused without resampling.")
run=c.DATA/"runs"/p["output_name"]
run.mkdir(exist_ok=True)
(run/"EXCLUDE_FROM_DASHBOARD").write_text("Generating: temporarily excluded until all six cases have terminal states.")
(run/"requests").mkdir(exist_ok=True)
probe=c.OUT/"qwen_template_diagnostics/thinking_true/requests"
for f in probe.glob("*.json"):
 target=run/"requests"/f.name
 if not target.exists():
  row=json.loads(f.read_text());row["diagnostic_reuse"]={"source":str(f),"sha256":c.sha(f),"reason":"Reuse first generation from template diagnostic, do not regenerate."};c.write(target,row)
protocol={"setting":"enable_thinking=True (original False)","budget_note":8192,"budget_scene":16384,"reuse_original_successes":False,"reuse_first_diagnostic_note":True,"quality_resampling":False,"same_original_prompts":True}
c.write(run/"THINKING_FOLLOWUP_PROTOCOL.json",protocol)
result=c.run_profile(p,json.loads((c.DATA/"manifest.json").read_text()),c.env_values())
c.write(c.OUT/"QWEN_THINKING_STATUS.json",dict(status="generated_waiting_to_finalize",result=result))
# Avoid scoring concurrently with the original three-model completion supervisor.
started=time.monotonic()
while True:
 state=json.loads((c.OUT/"STATUS.json").read_text())["status"]
 if state=="complete_attempts_scored":break
 if time.monotonic()-started>2700:raise TimeoutError("Main suite has not finalized")
 time.sleep(5)
(run/"EXCLUDE_FROM_DASHBOARD").unlink()
c.refresh([str(run)])
c.write(c.OUT/"QWEN_THINKING_STATUS.json",dict(status="complete_attempts_scored",result=result))
