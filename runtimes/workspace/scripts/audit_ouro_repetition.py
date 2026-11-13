"""Read-only text audit of the frozen Ouro trajectories used in paper figures.

Text heuristics identify candidates, not an estimate of an infinite-loop rate.
Shared initialization text is explicitly deduplicated in separate counts.
"""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/ouro_repetition_audit_20260926"
SOURCE = ROOT / "paper/figures/external_eval_20260912/observations.json"


def suffix_cycle(text):
    # Z algorithm on reversed text: exact periodic suffix, even with a partial
    # last word. Character units deliberately differ from the online token test.
    s = text[-24000:][::-1]
    z = [0] * len(s)
    left = right = 0
    for i in range(1, len(s)):
        if i <= right:
            z[i] = min(right - i + 1, z[i - left])
        while i + z[i] < len(s) and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] - 1 > right:
            left, right = i, i + z[i] - 1
    candidates = [(p + z[p], p, (p + z[p]) // p)
                  for p in range(1, min(3000, len(s) // 8) + 1)
                  if p + z[p] >= 1024 and (p + z[p]) // p >= 8]
    span, period, repeats = max(candidates, default=(0, 0, 0), key=lambda x: (x[0], -x[1]))
    return dict(cycle_chars=span, cycle_period_chars=period, cycle_repeats=repeats,
                cycle_pattern=text[-period:][:500] if period else "")


def text_stats(text):
    normalized = re.sub(r"\s+", " ", text).strip()
    cycle = suffix_cycle(normalized) if len(normalized) >= 1024 else dict(
        cycle_chars=0, cycle_period_chars=0, cycle_repeats=0, cycle_pattern="")
    tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[\u3400-\u9fff]|[^\w\s]", normalized[-40000:].lower())[-4096:]
    counts = Counter(tuple(tokens[i:i + 12]) for i in range(max(0, len(tokens) - 11)))
    total = sum(counts.values())
    ratio = sum(c - 1 for c in counts.values()) / total if total else 0
    top = counts.most_common(1)
    phrases = Counter(s.strip() for s in re.split(r"[.!?。！？\n]+", text) if 30 <= len(s.strip()) <= 500)
    phrase = phrases.most_common(1)
    return {**cycle, "chars": len(text), "repeat_12gram_fraction": ratio,
            "max_12gram_count": top[0][1] if top else 0,
            "top_phrase": phrase[0][0] if phrase else "", "top_phrase_count": phrase[0][1] if phrase else 0,
            "high_repetition_candidate": len(normalized) >= 2000 and len(tokens) >= 400 and ratio >= .60 and bool(top) and top[0][1] >= 10}


def save_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    payload = json.loads(SOURCE.read_text())
    rows = [r for r in payload["trajectories"] if r["series"].startswith("ouro-")]
    cache, turns, episodes, recorded_evidence = {}, [], [], []
    for r in rows:
        path = ROOT / "visualization/cases/data/cases" / (r["id"] + ".json")
        d = json.loads(path.read_text())
        assistants = [t for t in d["turns"] if t["role"] == "assistant"]
        first_index = len(turns)
        for i, t in enumerate(assistants, 1):
            gen = t.get("generation") or t.get("raw_payload") or {}
            for field in ("thinking", "content"):
                text = t.get(field) or ""
                if not text:
                    continue
                sha = hashlib.sha256(text.encode()).hexdigest()
                if sha not in cache:
                    cache[sha] = text_stats(text)
                turns.append(dict(id=r["id"], model=r["series"], replay=r["replay"], dim=r["dim"], n=r["n"],
                    branch=r["branch"], status=r["status"], assistant_turn=i, field=field,
                    finish_reason=gen.get("finish_reason"), output_tokens=(t.get("token_usage") or {}).get("output_tokens"),
                    final_content_chars=len(t.get("content") or ""), text_sha256=sha, **cache[sha]))
        tt = turns[first_index:]
        last = assistants[-1] if assistants else {}
        gen = last.get("generation") or last.get("raw_payload") or {}
        state = d["status"]
        loop_signal = (r["status"] == "output_dead_loop" or gen.get("finish_reason") == "dead_loop"
                       or state.get("reason") == "output_dead_loop" or state.get("s0_failure") == "output_dead_loop")
        if r["status"] == "output_dead_loop":
            source = ROOT / d["source"]["prefix"] / "turns.json"
            raw_turns = json.loads(source.read_text()) if source.exists() else d["turns"]
            for i, t in enumerate([t for t in raw_turns if t["role"] == "assistant"], 1):
                raw = t.get("raw_payload") or t.get("generation") or {}
                if raw.get("finish_reason") == "dead_loop":
                    recorded_evidence.append(dict(id=r["id"], model=r["series"], replay=r["replay"],
                        dim=r["dim"], n=r["n"], branch=r["branch"], assistant_turn=i,
                        phase="initialization" if i == 1 else r["branch"],
                        event_key=str((r["dim"], r["n"], r["lang"], r["condition"], r["rep"],
                                       i, r["order"] if i > 1 else None)),
                        reason=raw.get("dead_loop_reason"), output_tokens=(t.get("token_usage") or {}).get("output_tokens"),
                        final_content_chars=len(t.get("content") or ""), source=str(source.relative_to(ROOT))))
        episodes.append(dict(id=r["id"], model=r["series"], replay=r["replay"], dim=r["dim"], n=r["n"],
            branch=r["branch"], status=r["status"], last_finish_reason=gen.get("finish_reason"),
            recorded_loop_signal=loop_signal,
            last_output_tokens=(last.get("token_usage") or {}).get("output_tokens"),
            exact_suffix_cycle=any(t["cycle_repeats"] >= 8 for t in tt),
            high_repetition_candidate=any(t["high_repetition_candidate"] for t in tt),
            candidate_fields=";".join(sorted({t["field"] for t in tt if t["cycle_repeats"] or t["high_repetition_candidate"]})),
            final_content_chars=len(last.get("content") or "")))
    save_csv("turn_text_audit.csv", turns)
    save_csv("trajectory_audit.csv", episodes)
    summaries = []
    for model, arm in dict.fromkeys((r["model"], r["replay"]) for r in episodes):
        rr = [r for r in episodes if (r["model"], r["replay"]) == (model, arm)]
        tt = [r for r in turns if (r["model"], r["replay"]) == (model, arm)]
        summaries.append(dict(model=model, replay=arm, trajectories=len(rr),
            recorded_dead_loop=sum(r["status"] == "output_dead_loop" for r in rr),
            recorded_loop_signal=sum(r["recorded_loop_signal"] for r in rr),
            length_terminated=sum(r["last_finish_reason"] == "length" for r in rr),
            exact_suffix_cycle_trajectories=sum(r["exact_suffix_cycle"] for r in rr),
            high_repetition_candidates=sum(r["high_repetition_candidate"] for r in rr),
            length_with_exact_cycle=sum(r["last_finish_reason"] == "length" and r["exact_suffix_cycle"] for r in rr),
            length_with_high_repetition=sum(r["last_finish_reason"] == "length" and r["high_repetition_candidate"] for r in rr),
            unique_exact_cycle_texts=len({t["text_sha256"] for t in tt if t["cycle_repeats"]}),
            unique_candidate_texts=len({t["text_sha256"] for t in tt if t["high_repetition_candidate"]})))
    save_csv("model_summary.csv", summaries)
    output = dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  trajectories=len(episodes), nonempty_turn_fields=len(turns), unique_texts=len(cache), summaries=summaries,
                  definition="Exact suffix: >=8 repeats, >=1024 whitespace-normalized characters. Candidate: >=60% duplicate 12-grams and one 12-gram >=10 occurrences, >=400 text tokens and >=2000 chars. Counts include shared initialization copies.")
    (OUT / "audit.json").write_text(json.dumps(output, indent=2) + "\n")
    (OUT / "recorded_loop_evidence.json").write_text(json.dumps(recorded_evidence, indent=2) + "\n")
    write_report(episodes, turns, summaries, recorded_evidence)
    print(json.dumps(output, indent=2), flush=True)


def write_report(episodes, turns, summaries, evidence):
    off = [r for r in episodes if r["model"] == "ouro-2.6b-thinking" and r["replay"] == "off" and r["branch"] == "pairwise"]
    truncated = [r for r in off if r["last_finish_reason"] == "length"]
    exact = sum(r["exact_suffix_cycle"] for r in truncated)
    candidates = sum(r["high_repetition_candidate"] for r in truncated)
    confirmed = [r for r in evidence if r["model"] == "ouro-2.6b-thinking"]
    lines = ["# Ouro 轨迹重复审计", "", "结论：存在明确的长段周期重复，主要发生在 Thinking 模型的思考过程中。",
        f"Ouro-2.6B-Thinking 的 OFF pairwise 轨迹中，{len(truncated)} 条以长度截断终止，其中 {exact} 条检测到长段完全周期重复（{exact/len(truncated):.1%}）。因此此前的“触及 token 上限”描述的是终止机制，不能排除重复循环这一内容原因。",
        f"较宽松的文本重复筛查标出 {candidates} 条截断轨迹；这只是候选数，不等于已逐条人工确认的死循环数。", "",
        "## 关键大 N：2D / Replay OFF / pairwise", "",
        "| N | 长度截断轨迹 | 含完全周期重复 | 高重复候选 |", "|---|---:|---:|---:|"]
    for n in (8, 10, 12):
        rr = [r for r in truncated if r["dim"] == 2 and r["n"] == n]
        lines.append(f'| {n} | {len(rr)} | {sum(r["exact_suffix_cycle"] for r in rr)} | {sum(r["high_repetition_candidate"] for r in rr)} |')
    lines += ["", "## 已记录的循环停止", "",
        f'Ouro-2.6B-Thinking ON 的 {len(confirmed)} 个 output_dead_loop 轨迹槽位均能追溯到原始生成记录。共享初始化去重后是 {len({r["event_key"] for r in confirmed})} 个生成事件。',
        "其中 15 个槽位来自 3 次共享初始化失败，另有 26 次 pairwise 查询和 7 次 reveal 查询。原始 dead_loop_reason 记录了具体的 token 周期重复；这些回答的最终 content 为空。",
        "线上检测器要求精确 token 周期重复至少 12 次、覆盖至少 768 token；只在启用该检测的推理路径上生效。旧记录中 length 与 output_dead_loop 的标签差异不能当作循环发生率的直接比较。", "",
        "## 所有 Ouro 模型筛查", "",
        "以下按轨迹槽位计数，包含 pairwise 和 reveal 分支。共享首轮在多个槽位中出现，不能视为独立生成次数。",
        "| 模型 | Replay | 轨迹 | 任一原记录循环信号 | 完全周期重复轨迹 | 长度截断 |", "|---|---|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f'| {s["model"]} | {s["replay"]} | {s["trajectories"]} | {s["recorded_loop_signal"]} | {s["exact_suffix_cycle_trajectories"]} | {s["length_terminated"]} |')
    lines += ["", "未检出表示没有达到本次保守文本规则，不代表不存在其他形式的重复。原记录循环信号同时检查 status、finish_reason 和共享初始化失败原因，避免漏掉 status=initialization_failed 的循环。", "",
        "## 原文例子", ""]
    ids = ["f462830735aeb11e409b", "b7d6f9560aa8eb9f6688", "7d1ac436d7581f0c2f84", "903bb967436207d4b928"]
    for id_ in ids:
        selected = [t for t in turns if t["id"] == id_ and (t["cycle_repeats"] or t["high_repetition_candidate"])]
        if not selected:
            continue
        t = max(selected, key=lambda t: t["chars"])
        raw_path = ROOT / "visualization/cases/data/cases" / (id_ + ".json")
        d = json.loads(raw_path.read_text())
        raw = [a for a in d["turns"] if a["role"] == "assistant"][t["assistant_turn"] - 1]
        lines += [f'### {t["dim"]}D / N={t["n"]} / {t["replay"].upper()} / {t["branch"]}', "",
            f'第 {t["assistant_turn"]} 个 assistant 回答，字段 {t["field"]}；输出 {t["output_tokens"]} token，finish_reason={t["finish_reason"]}，最终 content 长度 {t["final_content_chars"]}。',
            f'最常重复句段出现 {t["top_phrase_count"]} 次：', "", "> " + t["top_phrase"], "",
            "尾部节选（原样）：", "", "```text", (raw.get(t["field"]) or "")[-800:], "```", "",
            f'[原始轨迹]({raw_path})', ""]
    lines += ["## 方法与限制", "",
        "完全周期重复：仅折叠空白后，检查尾部最多 24,000 字符，周期最长 3,000 字符，至少连续 8 次且覆盖至少 1,024 字符。采用反向 Z 算法，允许终止时最后一句只生成了一部分。该规则是离线字符级证据，不等同于线上 token 检测器。",
        "高重复候选：长文本尾部的重复 12-gram 比例至少 60%，某个 12-gram 至少出现 10 次；至少有 400 个诊断分词及 2,000 字符。只用于筛查，不单凭该分数断言循环。",
        "缓存用文本 SHA-256 去重计算；轨迹数与去重文本数分别保存在 CSV。没有重跑生成、修改评分或改动论文图。有限日志不能证明数学意义上的无限循环，但足以确认停止前的大量重复。", "",
        "[逐轨迹审计](trajectory_audit.csv) · [逐回答字段审计](turn_text_audit.csv) · [模型汇总](model_summary.csv) · [在线停止证据](recorded_loop_evidence.json)", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
