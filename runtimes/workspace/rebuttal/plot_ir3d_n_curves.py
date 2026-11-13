"""Standalone scientific plots and a dynamic report for the frozen N=3..10 study."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ["G2_note", "G3_image", "G4_image_note"]
NAMES = {"G2_note": "G2: note only", "G3_image": "G3: image", "G4_image_note": "G4: image + same note"}
COLORS = {"G2_note": "#d5792a", "G3_image": "#2c69b0", "G4_image_note": "#27865f"}
METRICS = [("relation_f1", "Full-scene relation F1 (%)", True),
           ("front_behind_f1", "Front / behind F1 (%)", True),
           ("left_right_f1", "Left / right F1 (%)", True),
           ("position_mean_pixels", "Matched-center error (pixels)", False),
           ("object_f1", "Color + shape object F1 (%)", True),
           ("valid_rate", "Valid scene outputs (%)", True)]


def interval(values):
    if not values:
        return None, None
    if min(values) == max(values):
        return values[0], values[0]
    rng = random.Random(20261108)
    means = sorted(sum(rng.choices(values, k=len(values)))/len(values) for _ in range(2000))
    return means[49], means[1949]


def safe(value):
    return "—" if value is None else f"{value:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.data_root
    scores = root / "spatial_scoring_v1_20261108"
    payload = json.loads((scores / "scores.json").read_text())
    dataset = json.loads((root / "manifest.json").read_text())
    counts = sorted({c["n_objects"] for c in dataset["cases"]})
    curves = root / "curves"
    curves.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    manifest = {"scope": dataset["scope"], "score_sha256": hashlib.sha256((scores / "scores.json").read_bytes()).hexdigest(), "runs": {}}
    point_rows = []
    report = ["# N=3–10 扩展实验结果", "", f"独立场景：{len(dataset['cases'])}，各N五图，排除之前六幅开发图。原始抽样名单与种子在 selection_frozen.json。",
              "", f"当前状态：{json.dumps(payload['counts'], ensure_ascii=False)}。本报告由保存结果自动生成；若仍在运行，曲线和均值是中间结果。",
              "", "## 全部设置汇总", "", "| 设置 | G2关系F1 | G3关系F1 | G4关系F1 | 有效场景（G2/G3/G4） |", "|---|---:|---:|---:|---|"]
    for rid, run in payload["runs"].items():
        ss = run["summaries"]
        report.append(f"| {run['label']} | {safe(ss['G2_note']['relation_f1'])} | {safe(ss['G3_image']['relation_f1'])} | {safe(ss['G4_image_note']['relation_f1'])} | "+" / ".join(f"{ss[a]['valid_scenes']}/{ss[a]['planned_scenes']}" for a in ARMS)+" |")
        fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.5))
        fig.suptitle(rid+" | 5 unseen scenes per object count", fontsize=13, y=.99)
        for ax, (metric, title, bounded) in zip(axes.flat, METRICS):
            for arm_index, arm in enumerate(ARMS):
                means, lows, highs = [], [], []
                for n in counts:
                    rows = [r for r in run["results"] if r["arm"] == arm and r["n_gt_objects"] == n]
                    good = [r for r in rows if r["state"] == "scored"]
                    evaluable = [r for r in rows if r["state"] in {"scored", "model_output_invalid"}]
                    if metric == "valid_rate":
                        values = [100.0 if r["state"] == "scored" else 0.0 for r in rows]
                    else:
                        values = [r[metric] for r in evaluable if r.get(metric) is not None]
                    mean = statistics.mean(values) if values else None
                    low, high = interval(values)
                    point_rows.append({"run_id": rid, "arm": arm, "N": n, "metric": metric, "mean": mean,
                                       "ci95_low": low, "ci95_high": high, "valid_scenes": len(good), "planned_scenes": len(rows)})
                    means.append(mean if mean is not None else float("nan"))
                    lows.append(low if low is not None else float("nan"))
                    highs.append(high if high is not None else float("nan"))
                    if metric != "valid_rate":
                        ax.scatter([n+(arm_index-1)*.075]*len(values), values, color=COLORS[arm], s=11, alpha=.22, linewidths=0)
                    if metric == "relation_f1" and mean is not None:
                        ax.annotate(str(len(good)), (n, mean), xytext=(0, 4+arm_index*7), textcoords="offset points", color=COLORS[arm], fontsize=6, ha="center")
                ax.plot(counts, means, marker="o", markersize=3.5, color=COLORS[arm], label=NAMES[arm], linewidth=1.6)
                ax.fill_between(counts, lows, highs, color=COLORS[arm], alpha=.09, linewidth=0)
            ax.set_title(title)
            ax.set_xlabel("Number of objects N")
            ax.set_xticks(counts)
            ax.grid(alpha=.18)
            if bounded:
                ax.set_ylim(-3, 112 if metric == "relation_f1" else 103)
        axes.flat[0].legend(fontsize=8, loc="lower left")
        fig.text(.5, .015, "Scene-macro means; dots = individual scenes; bands = scene bootstrap 95% intervals. Relation labels show valid n.\nPosition error is conditional on matched objects. Different N uses different scenes; not a causal count intervention.", ha="center", fontsize=8, color="#555555")
        fig.tight_layout(rect=[0, .06, 1, .96])
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", rid)
        paths = {extension: stem+"."+extension for extension in ["png", "pdf", "svg"]}
        for extension, filename in paths.items():
            fig.savefig(curves / filename, dpi=160 if extension == "png" else 100)
        plt.close(fig)
        manifest["runs"][rid] = paths
    report += ["", "## 分N结果", "", "关系F1包含完整GT和预测关系，漏物体、多出物体关系均影响分数。位置误差仅成功匹配对象，需连同覆盖率看。有效结果缺失时不补抽、不拿其它图顶替。", "", "| 设置 | N | 条件 | 有效/计划 | 关系F1 | 左右 | 前后 | 中心误差px | 对象匹配/GT | 流水线F1 |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    stratum_rows = []
    for rid, run in payload["runs"].items():
        for n in counts:
            for arm in ARMS:
                s = run["by_object_count"][str(n)][arm]
                report.append(f"| {run['label']} | {n} | {arm} | {s['valid_scenes']}/{s['planned_scenes']} | {safe(s['relation_f1'])} | {safe(s['left_right_f1'])} | {safe(s['front_behind_f1'])} | {safe(s['position_mean_pixels'])} | {s['matched_objects']}/{s['gt_objects_in_scored_scenes']} | {safe(s['pipeline_coverage_adjusted_f1'])} |")
                stratum_rows.append({"run_id": rid, "N": n, "arm": arm, **s})
    report += ["", "## 解释与边界", "", "- 每N只有5个独立场景；阴影仅描述场景抽样波动，没有重复生成方差。高N分数变化也混合了遮挡、颜色重复、空间布局等场景差异。",
               "- 所有模型/设置共享同一批40图，但各设置使用其历史prompt和输出预算；GPT low/high不是严格等预算干预。",
               "- 稳定规则v1按名称颜色+实际renderer形状匹配，重复实例按材质、大小和位置固定优先级对应。含混名称可能导致未匹配，分数不应解释为纯几何推理能力。",
               "- 左右/前后来自地面相机坐标，投影使用实际Blender相机。未拟合GT平移/缩放/旋转。没有计算渲染mask、遮挡、材质与光照分数。",
               "- 无效非空输出按语义失败记0；接口空回包、请求失败和未运行记未评分，表中报告有效数。完整运行后另报不可用按0的流水线F1，不把可用性等同于模型能力。",
               "- 开发集六图保留在旧目录，本批未混入。原空间指标研究与协议解释见 ../ir3d_pilot/SPATIAL_METRIC_RESEARCH_20261108.md。",
               "", "## 文件", "", "scores.json为每图分数、对象对应、完整错关系与源hash；summary.csv为模型汇总；per_case.csv含全部计划槽位状态；by_object_count.csv为按N汇总；curves/含每设置PNG/PDF/SVG及curve_points.csv。"]
    (scores / "REPORT.md").write_text("\n".join(report)+"\n")
    for target, rows, fields in [(scores / "by_object_count.csv", stratum_rows, ["run_id", "N", "arm", "valid_scenes", "planned_scenes", "relation_f1", "left_right_f1", "front_behind_f1", "object_f1", "position_mean_pixels", "matched_objects", "gt_objects_in_scored_scenes", "pipeline_coverage_adjusted_f1"]),
                                  (curves / "curve_points.csv", point_rows, list(point_rows[0]))]:
        with target.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    (curves / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"plotted_runs": len(manifest["runs"]), "N": counts, "point_rows": len(point_rows)}))


if __name__ == "__main__":
    main()
