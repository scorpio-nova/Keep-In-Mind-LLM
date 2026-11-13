"""Audit saved information channels and report paired, group-aware pilot summaries."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random


def mean(xs):
    return sum(xs) / len(xs)


def interval(xs, rng):
    vals = sorted(mean([rng.choice(xs) for _ in xs]) for _ in range(10000))
    return [vals[249], vals[9749]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    data = json.loads((args.run / "results.json").read_text())
    if data["completed"] != data["expected"]:
        raise ValueError("Only analyze completed runs")
    rows = data["results"]
    rng = random.Random(20261107)
    audit = {"request_count": 0, "failed_requests": 0, "truncated_requests": 0,
             "retried_requests": 0, "description_over_60_words": 0,
             "total_prompt_tokens": 0, "total_completion_tokens": 0}
    for row in rows:
        records = {a: json.loads((args.run / "requests" / (row["case_id"] + "_" + a + ".json")).read_text())
                   for a in ["note", "G1", "G2", "G3", "G4"]}
        note = records["note"].get("content", "")
        note_hash = hashlib.sha256(note.encode()).hexdigest()
        assert records["G2"]["note_sha256"] == records["G4"]["note_sha256"] == note_hash
        audit["description_over_60_words"] += len(note.split()) > 60
        for arm, rec in records.items():
            audit["request_count"] += 1
            audit["failed_requests"] += rec.get("http_status") != 200
            audit["retried_requests"] += len(rec["attempts"]) > 1
            assert [m["role"] for m in rec["messages"]] == ["system", "user"]
            assert rec["settings"]["chat_template_kwargs"] == {"enable_thinking": False}
            content = rec["messages"][-1]["content"]
            has_image = isinstance(content, list) and any(x["type"] == "image_reference" for x in content)
            assert has_image == (arm in {"note", "G3", "G4"})
            if arm in {"G1", "G3"}:
                assert "Scene note from an earlier observation" not in str(content)
            for attempt in rec["attempts"]:
                raw = attempt.get("response", {})
                usage = raw.get("usage", {})
                audit["total_prompt_tokens"] += usage.get("prompt_tokens", 0)
                audit["total_completion_tokens"] += usage.get("completion_tokens", 0)
                audit["truncated_requests"] += any(c.get("finish_reason") == "length" for c in raw.get("choices", []))
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    assert all(len(g) == 4 for g in groups.values())
    opposite = [{"left_of", "right_of"}, {"on", "under"}, {"in-front_of", "behind"}]
    pair_scores = {}
    for arm in ["G1", "G2", "G3", "G4"]:
        pairs = []
        for group in groups.values():
            for labels in opposite:
                pair = [r for r in group if r["gold_relation"] in labels]
                if len(pair) == 2:
                    pairs.append(all(r["arms"][arm].get("correct", False) for r in pair))
        pair_scores[arm] = {"correct": sum(pairs), "n_pairs": len(pairs), "accuracy": mean(pairs)}
    comparisons = {}
    for a, b in [("G3", "G2"), ("G4", "G2"), ("G4", "G3")]:
        diffs = [mean([int(r["arms"][a].get("correct", False)) - int(r["arms"][b].get("correct", False))
                       for r in group]) for group in groups.values()]
        comparisons[a + "_minus_" + b] = {
            "accuracy_difference": mean(diffs), "paired_group_bootstrap_95_interval": interval(diffs, rng),
            "a_correct_b_wrong": sum(r["arms"][a].get("correct", False) and not r["arms"][b].get("correct", False) for r in rows),
            "a_wrong_b_correct": sum(not r["arms"][a].get("correct", False) and r["arms"][b].get("correct", False) for r in rows)}
    analysis = {"audit": audit, "opposite_pair_accuracy": pair_scores, "comparisons": comparisons,
                "limitations": ["One endpoint, one temperature-zero generation per case; no model ranking.",
                    "Only complete object groups are bootstrap units; n groups is small.",
                    "All-correct or constant group scores yield degenerate bootstrap intervals; these do not imply zero population uncertainty.",
                    "G1 has no observation state; it is a prior control, not private visual memory.",
                    "G2/G3 compare input channels and description generation plus use; they cannot prove language inherently insufficient."]}
    (args.run / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2))
    lines = [f"# WhatsUp {data['split']}结果（2026-11-07）", "",
             f"模型：`{data['model']}`。{len(rows)}张图、{len(groups)}个完整物体组；每组四种关系。", "",
             "| 条件 | 单图答对 | 单图准确率 | 反关系双图都对 | 四图整组都对 | 无效输出 |",
             "|---|---:|---:|---:|---:|---:|"]
    names = {"G1": "无图无记录（负控）", "G2": "自写描述→去图", "G3": "直接看图", "G4": "同一描述＋原图"}
    for arm, scores in data["summary"].items():
        pair = pair_scores[arm]
        lines.append(f"| {names[arm]} | {scores['correct']}/{len(rows)} | {scores['correct']/len(rows):.1%} | {pair['correct']}/{pair['n_pairs']} | {scores['four_image_set_correct']}/{len(groups)} | {scores['invalid']} |")
    lines += ["", "前后关系按数据集标注统一命名；不把图像上下坐标当成深度真值。双图/四图指标跨不同照片，不是同一隐含布局的跨顺序agreement。", "",
              f"运行审计：{audit['request_count']}个请求，失败{audit['failed_requests']}，重试{audit['retried_requests']}，截断{audit['truncated_requests']}，描述超过60词{audit['description_over_60_words']}。",
              "G2/G4笔记hash相同；G1/G2没有图像；G3/G4有图；所有回答均fresh两条消息，不携带历史。原始回包完整保留，最终答案仅解析content。", "",
              "配对差异及按物体组bootstrap区间见analysis.json。样本组数少；全对时bootstrap区间会退化为[1,1]，不代表总体错误率为零。本轮只作诊断，不用于模型排名或语言表达能力上限判断。", "", "## G2失败案例", ""]
    for row in rows:
        if not row["arms"]["G2"].get("correct", False):
            lines += [f"- `{row['case_id']}`：真值`{row['gold_relation']}`；G2=`{row['arms']['G2'].get('content')}`，G3=`{row['arms']['G3'].get('content')}`，G4=`{row['arms']['G4'].get('content')}`。",
                      "  描述：" + row["note"]]
    (args.run / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"audit": audit, "comparisons": comparisons}, ensure_ascii=False))


if __name__ == "__main__":
    main()
