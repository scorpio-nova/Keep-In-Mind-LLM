"""Offline original / reconstruction viewer for the six-scene IR3D feasibility run."""
import base64
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "ir3d_pilot"
ARMS = ["G2_note", "G3_image", "G4_image_note"]


def data_url(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--output", type=Path, default=ROOT / "whatsup_pilot/dashboard/ir3d/index.html")
    args = ap.parse_args()
    DATA = args.data_root.resolve()
    manifest = json.loads((DATA / "manifest.json").read_text())
    runs = {}
    diagnostic_path = DATA / "prompt_ablation_diagnostics.json"
    diagnostics = json.loads(diagnostic_path.read_text()) if diagnostic_path.exists() else {}
    score_root = DATA / "spatial_scoring_v1_20261108"
    score_path = score_root / "scores.json"
    scores = json.loads(score_path.read_text()) if score_path.exists() else None
    for result_path in sorted((DATA / "runs").glob("*/results.json")):
        run = result_path.parent
        if (run / "EXCLUDE_FROM_DASHBOARD").exists():
            continue
        report = json.loads(result_path.read_text())
        provider_status = run / "PROVIDER_STATUS.json"
        if provider_status.exists():
            report["provider_status"] = json.loads(provider_status.read_text())
        if manifest.get("cases"):
            # Surface saved partial requests even when a case did not finish all three stages.
            known = {r["case_id"] for r in report["results"]}
            manifest = json.loads((DATA / "manifest.json").read_text())
            for case in manifest["cases"]:
                if case["case_id"] in known:
                    continue
                note = run / "requests" / (case["case_id"] + "_note.json")
                row = {**case, "note": json.loads(note.read_text()).get("content", "") if note.exists() else "", "arms": {}}
                for stage in ARMS:
                    path = run / "requests" / (case["case_id"] + "_" + stage + ".json")
                    rec = json.loads(path.read_text()) if path.exists() else {}
                    row["arms"][stage] = {"valid_scene": rec.get("valid_scene", False),
                        "predicted_objects": len(rec.get("scene", {}).get("objects", [])) if path.exists() else None,
                        "reason": None if path.exists() else "transport_diagnostic_incomplete"}
                report["results"].append(row)
        cases = []
        for row in report["results"]:
            records = {}
            for stage in ["note", *ARMS]:
                path = run / "requests" / (row["case_id"] + "_" + stage + ".json")
                records[stage] = json.loads(path.read_text()) if path.exists() else {
                    "case_id": row["case_id"], "stage": stage, "skipped": True,
                    "reason": row["arms"].get(stage, {}).get("reason", "request_record_missing"),
                    "messages": [], "attempts": []}
            renders = {}
            for arm in ARMS:
                p = run / "renders" / (row["case_id"] + "_" + arm + ".png")
                renders[arm] = data_url(p) if p.exists() else None
            cases.append({**row, "original": data_url(DATA / row["image"]), "records": records,
                          "renders": renders, "ground_truth": json.loads((DATA / row["ground_truth"]).read_text())})
            variant = report.get("prompt_variant")
            if variant in diagnostics:
                cases[-1]["development_diagnostics"] = {
                    arm: next(v for v in diagnostics[variant]["per_case"][arm] if v["case_id"] == row["case_id"])
                    for arm in ARMS}
        run_id = report.get("run_id", report["model"])
        if scores and run_id in scores["runs"]:
            score_run = scores["runs"][run_id]
            report["spatial_summary"] = score_run["summaries"]
            for case in cases:
                case["spatial_scores"] = {
                    row["arm"]: row for row in score_run["results"] if row["case_id"] == case["case_id"]}
        if run_id in runs:
            raise ValueError(f"Duplicate dashboard run ID: {run_id}")
        runs[run_id] = {"report": {k: v for k, v in report.items() if k != "results"}, "cases": cases}
    availability = DATA / "model_availability.json"
    score_metadata = {"protocol": scores["protocol"], "counts": scores["counts"], "scope": scores["scope"]} if scores else None
    curve_manifest = DATA / "curves/manifest.json"
    curves = json.loads(curve_manifest.read_text()) if curve_manifest.exists() else None
    intersection_root = DATA / "intersection_analysis_20261110"
    intersection_path = intersection_root / "analysis.json"
    intersections = json.loads(intersection_path.read_text()) if intersection_path.exists() else None
    if intersections:
        assert intersections["source_scores_sha256"] == hashlib.sha256(score_path.read_bytes()).hexdigest(), "Intersection analysis is stale; rerun analyze_ir3d_intersections.py"
    payload = json.dumps({"runs": runs, "spatial_scoring": score_metadata, "dataset": {
                         "scope": manifest.get("scope"), "scene_count": len(manifest["cases"]),
                         "object_counts": sorted({c["n_objects"] for c in manifest["cases"]})}, "curves": curves,
                         "intersection_analysis": intersections,
                         "availability": json.loads(availability.read_text()) if availability.exists() else []},
                         ensure_ascii=False).replace("<", "\\u003c")
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    template = (ROOT / "ir3d_dashboard_template.html").read_text()
    template = template.replace("__SPATIAL_SCORING_JS__", (ROOT / "ir3d_spatial_dashboard.js").read_text())
    if scores is None:
        template = template.replace("所有已保存的有效重建均已离线评分：完整场景空间关系 F1、左右/前后分项、中心位置误差和物体匹配覆盖率。采用明确公开的适配协议 v1，不是官方榜单成绩；未计算像素 IoU 或精确 3D 误差。", "实验进行中，当前展示已保存请求与重建；统一评分和随 N 曲线将在本轮结果汇总后更新。没有结果的项目不会记为能力零分。")
    if len(manifest["cases"]) != 6:
        template = template.replace("同一批 3 / 6 / 9 个物体场景 · 2026-11-08 技术验证", "N=3–10 · 每档5个独立新场景 · 共40场景 · 2026-11-08")
        template = template.replace('<option value="3">3 个物体</option><option value="6">6 个物体</option><option value="9">9 个物体</option>', ''.join(f'<option value="{n}">{n} 个物体</option>' for n in sorted({c["n_objects"] for c in manifest["cases"]})))
        template = template.replace("全部六场景的输出计数", "全部40场景的输出计数")
        template = template.replace("6 个场景用于接通数据、接口与渲染，不代表 benchmark 总体水平。", "40个新场景，N=3–10每档5图；每档样本仍少，曲线包含场景抽样差异。")
    target.write_text(template.replace("__IR3D_DATA__", payload))
    if curves:
        shutil.copytree(DATA / "curves", target.parent / "curves", dirs_exist_ok=True)
    if intersections:
        shutil.copytree(intersection_root, target.parent / "intersections", dirs_exist_ok=True)
    if scores:
        export = target.parent / "metrics"
        export.mkdir(exist_ok=True)
        for name in ["protocol.json", "scores.json", "summary.csv", "per_case.csv", "paired_comparisons.json", "REPORT.md", "scorer_audit.json", "object_matches.csv", "relation_errors.csv", "by_object_count.csv"]:
            if (score_root / name).exists():
                shutil.copy2(score_root / name, export / name)
    print(json.dumps({"dashboard": str(target), "models": list(runs),
                      "cases": sum(len(r["cases"]) for r in runs.values()),
                      "renders": sum(bool(v) for r in runs.values() for c in r["cases"] for v in c["renders"].values())}))


if __name__ == "__main__":
    main()
