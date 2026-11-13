import json,sys,time
from pathlib import Path
sys.path.insert(0,"rebuttal")
import complete_ir3d_pilot_20261110 as c
started=time.monotonic()
while True:
 f=c.OUT/"QWEN_THINKING_STATUS.json"
 if f.exists() and json.loads(f.read_text())["status"]=="complete_attempts_scored":break
 if time.monotonic()-started>3000:raise TimeoutError("Thinking run did not finish")
 time.sleep(5)
source=c.DATA/"runs/sqz_qwen36_27b_thinking_completion_20261110"
run=c.DATA/"runs/sqz_qwen36_27b_channel_completion_20261110"
run.mkdir(exist_ok=True);(run/"requests").mkdir(exist_ok=True);(run/"scenes").mkdir(exist_ok=True)
(run/"EXCLUDE_FROM_DASHBOARD").write_text("Waiting for all six channel-adapter cases")
p=dict(c.PROFILES[0],reuse_original=False,output_name=run.name,run_id="sqz-qwen3-6-27b-channel-completion-20261110",label="Qwen 27B · 通道适配（复用原生成）",config_overrides={"qwen_template_kwargs":{"enable_thinking":True},"allow_reasoning_fallback":True,"request_overrides":{"stream":True,"stream_options":{"include_usage":True}},"total_timeout_seconds":900},completion_kind="channel_adapter",scope="Explicit output-channel adapter applied to all frozen thinking-run outputs. Prefer nonempty final content; otherwise use entire reasoning_content unchanged. No successful JSON search, no regeneration of existing outputs. Only previously blocked decodes are newly requested.")
protocol={"source":str(source),"rule":"Prefer nonempty content; if empty, use complete reasoning_content verbatim. Never search for a valid JSON substring or select best output.","no_resampling":True,"original_final_only_results_retained":True,"new_requests":"G2/G4 blocked by absent final-only scene note, plus transport failures with no recorded model output; stream recovery, 900-second total bound. Old network failures retained in transport_history.","thinking":True,"budgets":[8192,16384]}
c.write(run/"CHANNEL_ADAPTER_PROTOCOL.json",protocol)
changes=[]
for f in (source/"requests").glob("*.json"):
 target=run/"requests"/f.name
 if target.exists():continue
 row=json.loads(f.read_text());
 if not row.get("response") and any(a.get("error_type") for a in row.get("attempts",[])):
  c.write(run/"transport_history"/f.name,row);continue
 row["channel_adapter_source"]={"path":str(f),"sha256":c.sha(f)}
 raw=(row.get("response",{}).get("choices") or [{}])[0].get("message",{})
 if not row.get("content","").strip() and (raw.get("reasoning_content") or "").strip():
  row["content"]=raw["reasoning_content"].strip();row["output_channel"]="reasoning_content_fallback";changes.append(f.name)
 else:row["output_channel"]="final_content" if row.get("content","").strip() else "empty"
 c.parse_scene(row,run);c.write(target,row)
c.write(run/"CHANNEL_ADAPTER_CHANGES.json",changes)
result=c.run_profile(p,json.loads((c.DATA/"manifest.json").read_text()),c.env_values())
(run/"EXCLUDE_FROM_DASHBOARD").unlink()
c.refresh([str(run)])
c.write(c.OUT/"QWEN_CHANNEL_STATUS.json",dict(status="complete_attempts_scored",result=result,adapted_records=changes))
