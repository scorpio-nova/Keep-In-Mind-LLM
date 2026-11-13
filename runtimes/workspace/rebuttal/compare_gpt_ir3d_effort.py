"""Summarize the saved GPT low/high configurations without claiming geometric scores."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"


def main():
    reports = {}
    for effort in ["low", "high"]:
        run = ROOT / "runs" / f"beeapi_gpt6_astra_{effort}_development_20261108"
        result = json.loads((run / "results.json").read_text())
        assert result["completed"] == result["expected"] == 6
        records = {p.stem: json.loads(p.read_text()) for p in (run / "requests").glob("*.json")}
        assert len(records) == 24
        assert all(r["settings"]["reasoning"]["effort"] == effort for r in records.values())
        assert all(r.get("response", {}).get("model") == "gpt-6-astra" for r in records.values())
        stats = {"requests": len(records), "empty": sum(not r.get("content") for r in records.values()),
                 "truncated": sum(any(c.get("finish_reason") == "length" for c in r.get("response", {}).get("choices", [])) for r in records.values()),
                 "retries": sum(len(r["attempts"]) > 1 for r in records.values()),
                 "reasoning_tokens": sum(r.get("response", {}).get("usage", {}).get("output_tokens_details", {}).get("reasoning_tokens", 0) for r in records.values()),
                 "total_output_tokens": sum(r.get("response", {}).get("usage", {}).get("completion_tokens", 0) for r in records.values()),
                 "notes_over400_words": sum(r["stage"] == "note" and len(r.get("content", "").split()) > 400 for r in records.values())}
        reports[effort] = {"result": result, "records": records, "statistics": stats}
    for c in reports["low"]["result"]["results"]:
        cid = c["case_id"]
        for stage in ["note", "G3_image"]:
            assert reports["low"]["records"][cid + "_" + stage]["messages"] == reports["high"]["records"][cid + "_" + stage]["messages"]
        for effort in ["low", "high"]:
            data = reports[effort]["records"]
            note = data[cid + "_note"].get("content", "")
            for stage in ["G2_note", "G4_image_note"]:
                assert data[cid + "_" + stage]["messages"][1]["content"].count(note) == 1
    lines = ["# GPT-6 Astra low / high：IR3D六场景开发对照", "", "2026-11-08。两档均已完成相同6场景、三臂；原始low数据保持。", "",
             "high按用户要求发送reasoning.effort=high，Responses接口回包model为gpt-6-astra。服务未在回包中回显effort字段，因此能确认请求配置和用量，不能独立审计供应商内部执行。", "",
             "low描述/解码上限1024/6144 tokens；high为避免推理截断提高至8192/16384。描述文字仍限400词。这是更高预算设置的比较，不称严格等预算的单参数因果对比。", "",
             "| 档位 | 合法scene JSON | 渲染 | G2数量正确 | G3数量正确 | G4数量正确 | reasoning tokens | 总输出tokens |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for effort, report in reports.items():
        result, records = report["result"], report["records"]
        valid = sum(r.get("valid_scene", False) for r in records.values())
        counts = {a: sum(c["arms"][a].get("valid_scene", False) and c["arms"][a].get("predicted_objects") == c["n_objects"] for c in result["results"]) for a in ["G2_note", "G3_image", "G4_image_note"]}
        renders = len(list((ROOT / "runs" / f"beeapi_gpt6_astra_{effort}_development_20261108" / "renders").glob("*.png")))
        stats = report["statistics"]
        summary[effort] = {"valid_scenes": valid, "renders": renders, "object_count_correct": counts, **stats}
        lines.append(f"| {effort} | {valid}/18 | {renders}/18 | {counts['G2_note']}/6 | {counts['G3_image']}/6 | {counts['G4_image_note']}/6 | {stats['reasoning_tokens']} | {stats['total_output_tokens']} |")
    lines += ["", "以上仅检查对象数、格式和可执行性，不代表对象身份或布局正确，也不据6张开发图排名。", "", "## 逐场景对象数量", "",
              "| Case | 真值数量 | low G2 / G3 / G4 | high G2 / G3 / G4 |", "|---|---:|---|---|"]
    for low in reports["low"]["result"]["results"]:
        high = next(c for c in reports["high"]["result"]["results"] if c["case_id"] == low["case_id"])
        values = [" / ".join(str(row["arms"][a].get("predicted_objects", "—")) for a in ["G2_note", "G3_image", "G4_image_note"]) for row in [low, high]]
        lines.append(f"| {low['case_id']} | {low['n_objects']} | {values[0]} | {values[1]} |")
    lines += ["", "接口/输入审计：两档note和G3完整提示完全相同；同原图hash；每档重新生成自身note，G2/G4共享该note；fresh上下文、不读reasoning文本作为答案。所有失败、截断和重试保留。", "",
              "若两档表现不同，包含新生成note和不同推理输出的共同变化；没有固定同一note做纯decoder-effort消融。场景参数对应关系、GT roundtrip及正式几何/关系评分仍待后续校验。", "",
              "Dashboard可选择GPT-6 Astra · low或high，并保持同一个case。"]
    (ROOT / "GPT_LOW_HIGH_REPORT_20261108.md").write_text("\n".join(lines) + "\n")
    (ROOT / "gpt_low_high_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
