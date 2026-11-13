"""Wait for both bounded follow-ups, verify originals, publish an honest report."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

WORK = Path(__file__).resolve().parents[3]
HERE = WORK / "rebuttal"
DATA = HERE / "ir3d_pilot"
OUT = DATA / "completion_20261110"
SCORE = DATA / "spatial_scoring_v1_20261108"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    while True:
        statuses = [OUT / "STATUS.json", OUT / "QWEN_THINKING_STATUS.json", OUT / "QWEN_CHANNEL_STATUS.json", OUT / "GLM_TRANSPORT_STATUS.json"]
        if all(p.exists() and json.loads(p.read_text()).get("status") == "complete_attempts_scored" for p in statuses):
            break
        if time.monotonic() - started > 3000:
            raise TimeoutError("Completion did not finish within fifty minutes; outputs retained")
        time.sleep(5)
    sys.path.insert(0,str(HERE))
    import complete_ir3d_pilot_20261110 as completion
    completion.refresh([str(DATA/"runs/beeapi_glm53_flash_development_completion_20261110")])
    scores = json.loads((SCORE/"scores.json").read_text())
    originals = json.loads((OUT/"ORIGINAL_SHA256.json").read_text())
    assert all(sha(WORK/p) == expected for p,expected in originals.items())
    arms = ["G2_note", "G3_image", "G4_image_note"]
    rows, counts = [], {}
    for run_id, result in scores["runs"].items():
        if "completion-20261110" not in run_id:
            continue
        run = DATA / "runs" / result["source_run"]
        report = json.loads((run/"results.json").read_text())
        assert report["completed"] == 6, (run_id,report["completed"])
        records = [json.loads(f.read_text()) for f in (run/"requests").glob("*.json")]
        new = [r for r in records if not r.get("completion_provenance", {}).get("reused_original")]
        for r in records:
            if r.get("raw_stream_file"):
                assert sha(run/r["raw_stream_file"]) == r["raw_stream_sha256"]
            if r.get("completion_provenance", {}).get("reused_original"):
                provenance = r["completion_provenance"]
                source = json.loads((WORK/provenance["source"]).read_text())
                assert source.get("content") == r.get("content")
                assert source.get("scene") == r.get("scene")
        counts[run_id] = dict(requests=len(records), reused=len(records)-len(new), new_or_diagnostic_requests=len(new),
                              empty_final=sum(not r.get("content", "").strip() for r in records),
                              budget_hits=sum(bool(r.get("usage_reaches_requested_budget")) for r in new),
                              valid_by_arm={a:result["summaries"][a]["valid_scenes"] for a in arms},
                              states_by_arm={a:result["summaries"][a]["states"] for a in arms})
        for arm in arms:
            s=result["summaries"][arm]
            rows.append(dict(run_id=run_id,label=result["label"],arm=arm,**s))
    summary = dict(status="verified_complete_attempts", original_files_unchanged=True,
                   original_files_verified=len(originals), counts=counts, rows=rows,
                   finished_utc=datetime.now(timezone.utc).isoformat(),
                   caveat="Completed attempt slots do not imply all valid outputs. Original and repaired views share data and successful outputs; not independent samples.")
    (OUT/"SUMMARY.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    lines=["# IR3D 六场景缺项补跑（2026-11-10）", "",
           "已保留全部原始结果，并将补跑设置单独列出。不是40场景扩展实验；Qwen35B原批次本来完整，没有重复调用。", "",
           "GLM和DeepSeek复用原有效结果，只对缺失/失败请求追加一次更高预算尝试：描述8192、重建16384 token；原为1024、6144。提示词不变，BeeAPI使用SSE接收。新旧预算混合且基于原失败选择补跑，不能当作一次独立等预算评测。", "",
           "Qwen27B原关闭thinking设置的四份描述在增加预算后仍立即EOS。另做显式enable_thinking=True的完整六图设置，所有新请求统一8192/16384；复用模板诊断的第一份同设置描述，没有重新生成。默认/开启/关闭模板诊断分别保留。开启后仍可能出现reasoning-only输出，不能解释为保证修复。", "",
           "Qwen另有明确标注的通道适配视图：对已冻结的开启thinking输出，优先使用非空最终content；最终content为空时，使用完整reasoning_content。只做字段选择和原有JSON围栏处理，不寻找合法JSON片段、不重新生成已有回答。原final-only视图保留；原先因描述为空而未发出的G2/G4、以及未取得任何模型输出的网络超时请求可恢复（改用SSE，900秒总时限），原错误保留在transport_history。这是替代接口定义，不是证明模型已给出final答案。", "",
           "GLM有一条HTTP200流只有空占位事件及upstream_error，旧接收器漏识别该错误事件。保存原记录和原SSE后补充错误检测，只恢复这条没有模型正文/推理的服务失败，见TRANSPORT_AMENDMENT.json；没有重新生成已记录的模型无效回答。", "",
           "每个缺失或失败请求只生成一次新结果；空正文、非JSON、预算耗尽和语义错误都保留，不采样到成功为止。只有尚无生成输出的HTTP/网络故障允许一次重试。", "",
           "| 设置 | 描述去图 G2 | 原图 G3 | 图＋描述 G4 | 合法重建数 G2/G3/G4 |", "|---|---:|---:|---:|---|"]
    for run_id,result in scores["runs"].items():
        if "completion-20261110" not in run_id:
            continue
        ss=[result["summaries"][a] for a in arms]
        nums=["—" if s["relation_f1"] is None else f'{s["relation_f1"]:.1f}' for s in ss]
        lines.append("| "+" | ".join([result["label"],*nums," / ".join(f'{s["valid_scenes"]}/6' for s in ss)])+" |")
    lines.extend(["", "分数采用冻结的ir3d-spatial-v1-20261108协议。非空无效输出按0纳入可评估均值；空最终正文、未发出请求单独列出，必须同时看覆盖率。不能只取合法结果排名。", "",
                  "## 原始结果与完整性", "",
                  f"原批次{len(originals)}个文件SHA256全部未变。复用内容/场景与原始文件一致，SSE原始事件另存并校验SHA256。原图与原描述均未改写，未向模型发送目标场景GT。", "",
                  "详细逐请求状态见SUMMARY.json，原始调用见各runs/*completion_20261110/requests，流式事件见raw_streams。", "",
                  "[完整案例 dashboard](http://127.0.0.1:8766/ir3d/)"])
    text="\n".join(lines)+"\n"
    (OUT/"REPORT.md").write_text(text)
    old_report=SCORE/"REPORT.md"
    archived=OUT/"ORIGINAL_SCORING_REPORT_20261108.md"
    if old_report.exists() and not archived.exists():
        shutil.copy2(old_report,archived)
    # Rebuild the all-settings report so its exported counts are current.
    all_lines=["# 全部 IR3D 六场景开发结果", "", f"更新于2026-11-10。当前状态：{json.dumps(scores['counts'],ensure_ascii=False)}。原始结果保留；新增补跑含复用项，不能将所有行相加当作独立样本。", "",
               "非空无效输出记0；空最终正文/未运行单独显示。评分规则未变。补跑的详细设置和限制见下方。", "",
               "| 设置 | G2 描述去图 | G3 原图 | G4 图＋描述 | 合法重建数 G2/G3/G4 |", "|---|---:|---:|---:|---|"]
    for result in scores["runs"].values():
        ss=[result["summaries"][a] for a in arms]
        nums=["—" if s["relation_f1"] is None else f'{s["relation_f1"]:.1f}' for s in ss]
        all_lines.append("| "+" | ".join([result["label"],*nums," / ".join(f'{s["valid_scenes"]}/6' for s in ss)])+" |")
    old_report.write_text("\n".join(all_lines)+"\n\n"+text)
    subprocess.run([sys.executable,str(HERE/"build_ir3d_dashboard.py")],cwd=WORK,check=True)
    export=HERE/"whatsup_pilot/dashboard/ir3d/completion"
    export.mkdir(exist_ok=True)
    for f in ["protocol.json","SUMMARY.json","REPORT.md","ORIGINAL_SHA256.json"]:
        shutil.copy2(OUT/f,export/f)
    print(json.dumps({"status":"verified_complete_attempts","counts":counts},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
