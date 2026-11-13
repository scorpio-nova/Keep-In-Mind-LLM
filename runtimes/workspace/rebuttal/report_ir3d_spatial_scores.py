"""Produce human-readable score tables and full matching/error audit exports."""
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"
OUT = ROOT / "spatial_scoring_v1_20261108"
ARMS = ["G2_note", "G3_image", "G4_image_note"]
NAMES = {"G2_note": "G2 描述去图", "G3_image": "G3 原图", "G4_image_note": "G4 图＋描述"}


def fmt(value):
    return "—" if value is None else f"{value:.1f}"


def main():
    data = json.loads((OUT / "scores.json").read_text())
    lines = ["# 当前全部 IR3D 结果：空间关系离线评分", "", "日期：2026-11-08。协议 ir3d-spatial-v1-20261108。",
             "", f"覆盖 {len(data['runs'])} 个模型/设置 × 6 开发场景 × 3 输入条件，198 个计划槽位；167 份有效重建全部评分。其余按空回包、描述为空导致未调用、未运行分别标记。没有新增 VLM 调用，没有修改原始输出。",
             "", "## 读表方式", "",
             "关系 F1 为 0–100，越高越好；包含所有真值与预测关系，漏物体扣分，额外物体的错误关系扣分。左右和前后分别计算。位置误差为成功匹配对象中心的平均图像距离，越小越好；它不惩罚未匹配对象，必须连同覆盖率看。",
             "", "表中每场景先算分，再对有效可评估场景平均。接口空回包与未运行无语义分；完整运行另提供将不可用项记 0 的流水线分，不能把流水线可用性解释成模型能力。当前无非空但格式无效的输出。GLM/DeepSeek中途停止，不参与完整模型对比。",
             "", "## 所有设置的主分数", "", "| 模型 / 设置 | G2 描述去图 | G3 原图 | G4 图＋描述 | 各组有效场景 |", "|---|---:|---:|---:|---|"]
    for rid, run in data["runs"].items():
        ss = run["summaries"]
        label = run["label"]
        if run["provider_status"]:
            label += "（接口诊断未完成）"
        lines.append(f"| {label} | {fmt(ss['G2_note']['relation_f1'])} | {fmt(ss['G3_image']['relation_f1'])} | {fmt(ss['G4_image_note']['relation_f1'])} | "+" / ".join(str(ss[a]["valid_scenes"])+"/6" for a in ARMS)+" |")
    lines += ["", "## 完整指标表", "", "| 设置 | 输入 | 关系 F1 | 左右 | 前后 | 对象 F1 | 中心误差 px | 匹配 / GT | 关系 F1 95% CI |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for rid, run in data["runs"].items():
        for arm, summary in run["summaries"].items():
            ci = summary["relation_f1_ci95"]
            lines.append(f"| {run['label']} | {NAMES[arm]} | {fmt(summary['relation_f1'])} | {fmt(summary['left_right_f1'])} | {fmt(summary['front_behind_f1'])} | {fmt(summary['object_f1'])} | {fmt(summary['position_mean_pixels'])} | {summary['matched_objects']}/{summary['gt_objects_in_scored_scenes']} | "+("–".join(fmt(v) for v in ci) if ci else "—")+" |")
    lines += ["", "CI 为场景 bootstrap 的描述性区间，只有六张已见开发图、每条件一次生成，不作正式显著性或模型总体能力结论。对象 F1 指颜色＋形状实例恢复，不等于材质、大小、尺寸都正确。", "", "## 主要观察与解释", "",
              "1. **Gemini 在这六图上的关系和定位都较好。** G2/G3/G4 关系 F1 为 92.3/93.7/93.4，中心误差 40.6/25.9/21.8 px。描述去图后的中心误差较高，关系顺序下降较小；这提示精确布局与粗关系必须分开看，不能只凭关系分认定重建完全一致。",
              "2. **前后关系是 Qwen 当前重建的主要弱点。** Qwen35B G3 左右 94.6、前后 30.5；Qwen27B G3 左右 87.3、前后 0.0。应回查 Y 方向、坐标约定及同图输出，不能将弱基线的失败直接归因为文本表达能力。",
              "3. **GPT high 的计数改善没有变成完整关系分的全面提升。** low/high G3 完整关系分 86.1/79.5，但已匹配对象子集分 94.8/95.2。身份对应/颜色命名也影响总分，不能将这一差异简单解释为 high 推理变差。low/high 输出预算和各自 note 不同，详见原 high 报告。",
              "4. **更长的记录没有自动改善结果，几何说明对纯文本组有帮助。** Claude 等预算原提示→解除限制，G2 87.9→74.6；同 note 再追加几何说明，G2→90.0。G3/G4 未呈现一致方向变化。只有开发图与一次生成，不能把这个效果写成普适因果结论。",
              "5. **没有稳定的“原图一定优于文本记录”的模式。** 不同模型与 prompt 的方向不同。已有六图可用于发现问题，还不支持用这轮结果证明语言天然不能保存空间关系。后续更有价值的是冻结提示和评分后，用未见图分层测试，并增加结构化/oracle 记录对照。",
              "", "## 同图配对差值（G3 原图减 G2 描述去图）", "", "| 设置 | 配对场景数 | F1 差值 pp | 相对 G2 变化 | 95% CI |", "|---|---:|---:|---:|---|"]
    for run in data["runs"].values():
        c = run["paired_G3_minus_G2"]
        ci = c["delta_ci95"]
        lines.append(f"| {run['label']} | {c['n_paired_scenes']} | {fmt(c['delta_relation_f1_pp'])} | {fmt(c['relative_increase_percent'])}% | "+("–".join(fmt(v) for v in ci) if ci else "—")+" |")
    lines += ["", "仅在两组都有效的同图上配对；Qwen27B为2图，GLM为5图，不能直接与6图对比。完整运行含不可用项的补充均值在 scores.json 的 pipeline_coverage_adjusted_f1；不拿有效子集分冒充完整流水线表现。",
              "", "## 协议与匹配限制", "",
              "- 固定颜色词表及别名＋实际 renderer 形状确定候选身份，不允许跨颜色/形状用位置硬凑。重复对象按材质、名称大小、投影距离的固定优先级一一对应；同一份对应用于所有指标，不寻找最高关系分。",
              "- 多种颜色词同时出现（例如 yellow-green）、未知颜色（dark）按统一规则记身份未解析，并保留为未匹配。GPT 存在这些情况，完整关系分包含这些端到端身份损失；另报 conditional_matched_relation_f1 作诊断，不能用其替代完整分。其他模型命名颜色与实际 base_color 不一致时，本协议仍以名称颜色作为身份声明；因此 v1 不是感知颜色的完美裁判。",
              "- 颜色/形状清楚但判断错，也是身份恢复错误。名称 gold 固定归 yellow，bronze 归 brown，不根据 GT 或模型更改映射。边界颜色、大小与材质分类需要在后续新样本评估前抽查。",
              "- 关系来自实际相机地面方向，GT 使用原标注 eps=.2；不是屏幕上下。位置使用实际 Blender 投影，不拟合平移、缩放或旋转来追求低误差。",
              "- 分数描述 scene JSON 中的中心几何和对象对应，不衡量可见遮挡、尺寸、实例 mask、材质或光照。低质量渲染仍可能有高关系分。",
              "- 位置误差与之前 prompt 报告不同：现在使用所有可匹配对象，而之前仅使用三组共同的 31/36 唯一颜色＋形状子集；对应范围不同，不应混用。旧诊断保留。",
              "", "## 匹配与阈值敏感性", "", "主协议 eps=.2。另统一报告 .1/.3，并对 GT 和预测都重算关系，绝不按模型选择最好阈值。身份匹配还报告去除距离消歧的固定顺序版本，以显示重复实例对分数的影响。", "", "| 设置 | 输入 | 主 F1 (.2) | eps=.1 | eps=.3 | 不用位置消歧 F1 | 身份未解析对象数 |", "|---|---|---:|---:|---:|---:|---:|"]
    for run in data["runs"].values():
        for arm, s in run["summaries"].items():
            lines.append(f"| {run['label']} | {NAMES[arm]} | {fmt(s['relation_f1'])} | {fmt(s['threshold_sensitivity']['0.1'])} | {fmt(s['threshold_sensitivity']['0.3'])} | {fmt(s['matching_sensitivity_f1'])} | {s['unresolved_identity_objects']} |")
    lines += ["", "## 完整性核查与文件", "",
              "- 11 个模型/设置、198 槽位：167 已评分，14 因描述空回包未调用，4 接口空回包，13 未运行。未把未运行项捏造成实验结果。",
              "- 六图 GT 关系用原 CLEVR 函数重算完全一致；右/后方向坐标变换核查通过。",
              "- 167 份有效输出全部用 Blender 实际相机导出中心投影；与已验证的解析投影最大差异小于 0.00006 px。不是 GT 图像渲染 roundtrip 的验证。",
              "- 11 项语义检查覆盖复制、镜像、平移、漏物体、多物体、稀疏编号、重复实例与材质优先匹配，以及接口/语义失败区分。",
              "- source_hashes 保存所有输入结果与真值哈希，评分前后确认未改动。geometry_cache.json 含实际相机方向和投影；无密钥。",
              "- scores.json：每场景分数、TP/FP/FN、对象对应、全部错关系、分层统计与来源哈希。",
              "- summary.csv / per_case.csv：汇总与198个槽位状态；by_object_count.csv：3/6/9物体分层。",
              "- object_matches.csv / relation_errors.csv：全部对象对应、漏/多关系，方便抽查。",
              "- paired_comparisons.json：GPT high/low 和 prompt 条件的同图差值与区间。",
              "- protocol.json / scorer_audit.json：明确评分定义和验证范围。",
              "", "来源沿用 ../SPATIAL_METRIC_RESEARCH_20261108.md 的 CLEVR 关系规则与标准 F1；这是适配协议，不是 IR3D 官方实现的复现。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n")
    for filename, list_key in [("object_matches.csv", "matches"), ("relation_errors.csv", "relation_errors")]:
        rows = [{"run_id": rid, "case_id": r["case_id"], "arm": r["arm"], **item}
                for rid, run in data["runs"].items() for r in run["results"] if r["state"] == "scored" for item in r[list_key]]
        if rows:
            with (OUT / filename).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    strata = [{"run_id": rid, "n_objects": n, "arm": arm, **summary}
              for rid, run in data["runs"].items() for n, summaries in run["by_object_count"].items() for arm, summary in summaries.items()]
    with (OUT / "by_object_count.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run_id", "n_objects", "arm", "valid_scenes", "relation_f1", "left_right_f1", "front_behind_f1", "object_f1", "position_mean_pixels"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(strata)
    print(json.dumps({"report": str(OUT / "REPORT.md"), "score_counts": data["counts"], "source_hashes_unchanged": data["source_files_verified_unchanged"]}))


if __name__ == "__main__":
    main()
