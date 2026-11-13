"""Report saved development outputs without extrapolating to benchmark claims."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "eight_gpu_results"


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    summaries = {key: load(RESULTS / (key + "_native_tasks") / "summary.json") for key in ["base8", "cvrr8", "base32"]}
    lines = [
        "8 卡机已连通，独立环境已复用，8 张 A800 80GB 均通过实际 BF16 计算检查。当前只运行开发验证，未启动原 N=3–10 的 40 图正式对照。",
        "",
        "机器 `root@127.0.0.1:31266`。独立工作目录 `/workspace/rebuttal_hidden_memory_8gpu_20261109`；模型和六张开发图通过共享目录复用，单卡机结果保留原位。环境位于新机 `/data/rebuttal_hidden_memory_20261109/venv`，来自已验证的单卡环境，版本及八卡计算验证保存在 `eight_gpu_results/environment_eight_gpu.json`。",
        "",
        "开发图为原来的 N=3、6、9 各两张，不是新增独立测试集。原图任务适配始终保留图片：完整物体列表、物体数量、最左物体颜色。数量和最左颜色只作诊断，不替代多物体空间恢复。模型只在最后答题，没有生成前置场景描述。所有表中分母为已完成的六个场景，缺失不记能力零分。",
        "",
        "| 模型 | 完整列表及顺序 | 物体数量 | 最左颜色 |",
        "|---|---|---|---|",
    ]
    for key, name in [("base8", "Qwen3-VL-8B"), ("cvrr8", "CVRR-8B"), ("base32", "Qwen3-VL-32B")]:
        summary = summaries[key]
        cells = [f"{summary['tasks'][task]['correct']}/{summary['tasks'][task]['total']}" if summary else "待完成"
            for task in ["ordered_inventory", "object_count", "leftmost_color"]]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += [
        "",
        "完整列表采用整张图全对才计 1 的严格指标；这不是正确物体比例，两个模型同为 2/6 不代表局部错误相同。原图任务用模型原生 BF16/SDPA 路径。下述 KV 隔离用 FP32/eager：两种输入方式、精度和注意力后端不同，不能把两张图的 H 与六张图的原生表现直接相减。KV 路径自己的 V/H/R/swap 对照才是匹配实验；它在观察时尚不知道后续问题，也不等于额外无声思考。",
        "",
        "| 隔离检查 | 保存状态 | 实测显存／数值 |",
        "|---|---|---|",
    ]
    for name, folder in [("8B 两张开发图，文本位置 KV", "base8_mask_retry"), ("32B 两张开发图，双卡 FP32", "base32_mask_fp32")]:
        summary = load(RESULTS / folder / "summary.json")
        if summary:
            peaks = summary.get("peak_allocated_gib_by_device", {})
            lines.append(f"| {name} | {summary['status']} | 每个逻辑 GPU 峰值 GiB：{json.dumps({k:round(v,2) for k,v in peaks.items()})} |")
        else:
            lines.append(f"| {name} | 待完成 | 不推断通过 |")
    closed = load(RESULTS / "cvrr8_closed/closed_recurrence_smoke.json")
    if closed:
        lines.append(f"| CVRR 一张图，R1 后闭眼循环 | {closed['status']} | 无操作误差 {closed['native_noop_max_abs_logits']}，视觉行扰乱误差 {closed['closed_visual_noise_max_abs_logits']} |")
    tiny = load(RESULTS / "tiny_two_gpu_contract.json")
    if tiny:
        lines.append(f"| 小型随机权重跨卡实现检查 | {tiny['status']} | 无操作 logits 误差 {tiny['noop_max_abs_logits']:.3g}；不计模型能力 |")
    lines += [
        "",
        "8B 新机首跑已产生两张图的有效控制结果，但保存设备映射时发生 JSON 序列化错误。修复为设备名称字符串后，完整重跑通过，结果保存在 `base8_mask_retry`。原失败日志和原作业退出码保留；这次故障不计模型能力错误。",
        "",
        "CVRR 在同一批六张开发图上，完整物体列表 0/6 答对，JSON 格式本身均可解析；不是简单的解析器漏算。额外探索了较简短的全部颜色顺序，六张都没有完整恢复，部分输出扩展成通用颜色清单或重复颜色。原始输出保留在 `cvrr8_ordered_colors`。这项只用于选择可行任务，尚未作为跨模型比较或论文证据。",
        "",
        "当前决定：先不把 CVRR 的开放式整场景读出扩大为主要性能结果，也不因闭眼隔离检查通过就宣称循环有效。数量／颜色的短问答结果可以提示任务适配方向；CVRR T=1/2/4 的有效计算结论仍缺少合适的原图任务基线。普通模型的 H 若失败，只说明当前保留位置和读出方式未恢复正确场景，不能推出模型没有内部表征。",
        "",
        "八卡上的 GPU 分工：0 做 8B KV 验收；1 做 CVRR 闭眼验收；4、5 分别做两个 8B 原图任务适配；32B 检查点就绪后，2、3 做双卡 FP32 KV 验收，6 做原生任务适配。小型模型跨卡检查在 32B 加载前完成。八张卡并未全部同时装载模型。",
        "",
        "可查看 [本地 case dashboard](http://127.0.0.1:8767/)。每个场景包含原图、完整 prompt、GT 对照、未截断显示的原始输出、生成 token、遮挡位置和审计数据。模型自身达到 token 上限的输出保留截断状态。没有保存结果的条件明确显示尚未运行。桌面和手机布局、模型／场景切换、缺失状态均已用 Playwright 检查，无 JS 错误。",
        "",
        "`eight_gpu_results/PILOT_STATUS.json` 是原始作业状态，保留初次失败；`SUPPLEMENTARY_JOBS.json` 记录修复重跑和颜色顺序探索。`EIGHT_GPU_DEPLOYMENT.json` 保存模型 revision、路径及代码快照 hash；最终核验状态单独保存，避免改写原始失败。共享模型目录的下载清单冻结 32B revision `0cfaf48183f594c314753d30a4c4974bc75f3ccb`。",
    ]
    (ROOT / "EIGHT_GPU_REPORT.md").write_text("\n".join(lines) + "\n")
    print(ROOT / "EIGHT_GPU_REPORT.md")


if __name__ == "__main__":
    main()
