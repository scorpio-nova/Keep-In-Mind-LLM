#!/usr/bin/env python3
"""Export Qwen direct-reveal worlds as natural-language positive-control data.

Only the Python standard library is required. No model generation or fitting is
performed. Rewritten messages must be tokenized and forwarded again.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/recurrent720_20260908/snapshots/completed_20260911/generation_raw.tar.gz"
INVENTORY = ROOT / "paper/overleaf/supplementary/relation_readout_20260926/outputs/relation_cross_question_20260926/trajectory_inventory.csv"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
OUTPUT = ROOT / "experiments/reveal_probe_positive_control_20261110"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def original_splits() -> dict[str, str]:
    """Reproduce the published unit split; never split individual pairs."""
    splits = {}
    for di, dim in enumerate([1, 2]):
        for ni, n in enumerate([2, 3, 4, 5, 6, 7, 8, 10, 12]):
            for li, lang in enumerate(["en", "zh"]):
                for ci, condition in enumerate(["FREE_FORM_THEN_READY", "READY_ONLY"]):
                    units = [f"{dim}d_n{n}_{lang}_{condition}_r{rep}" for rep in [0, 1]]
                    units.sort(key=lambda unit: sha(f"20260919\n{unit}".encode()))
                    splits[units[0]] = "train"
                    splits[units[1]] = "validation" if (di + ni + li + ci) % 2 == 0 else "test"
    return splits


def parse_world(meta: dict, turns: list[dict]) -> dict:
    answer = next(turn["content"] for turn in reversed(turns) if turn["role"] == "assistant")
    # Refuse partial/malformed layouts rather than inventing missing relations.
    layout = json.loads(answer)
    keys = ["x_order_left_to_right"]
    if meta["dimension"] == 2:
        keys.append("y_order_bottom_to_top")
    roster = meta["objects"]
    if len(set(roster)) != len(roster) or len(roster) != meta["n_objects"]:
        raise ValueError("Invalid roster")
    for key in keys:
        order = layout[key]
        if not isinstance(order, list) or len(order) != len(roster) or set(order) != set(roster):
            raise ValueError(f"Incomplete permutation: {key}")
    return {key: layout[key] for key in keys}


def describe(layout: dict, lang: str) -> str:
    x = layout["x_order_left_to_right"]
    if lang == "zh":
        text = "从左到右，对象依次是" + "、".join(x) + "。"
        if "y_order_bottom_to_top" in layout:
            text += "从下到上，对象依次是" + "、".join(layout["y_order_bottom_to_top"]) + "。"
    else:
        text = "From left to right, the objects are " + ", ".join(x) + "."
        if "y_order_bottom_to_top" in layout:
            text += " From bottom to top, the objects are " + ", ".join(layout["y_order_bottom_to_top"]) + "."
    return text


def relation(layout: dict, a: str, b: str) -> tuple[str, list[int]]:
    x = 1 if layout["x_order_left_to_right"].index(a) > layout["x_order_left_to_right"].index(b) else -1
    if "y_order_bottom_to_top" not in layout:
        return ("RIGHT" if x == 1 else "LEFT"), [x]
    y = 1 if layout["y_order_bottom_to_top"].index(a) > layout["y_order_bottom_to_top"].index(b) else -1
    return ("N" if y == 1 else "S") + ("E" if x == 1 else "W"), [x, y]


def question_answer(a: str, b: str, label: str, lang: str) -> tuple[str, str]:
    if lang == "zh":
        words = {"LEFT": "左侧", "RIGHT": "右侧", "NE": "右上方", "NW": "左上方", "SE": "右下方", "SW": "左下方"}
        return f"在这个固定布局中，{a}相对于{b}位于什么方向？", f"{a}在{b}的{words[label]}。"
    words = {"LEFT": "left", "RIGHT": "right", "NE": "upper right", "NW": "upper left", "SE": "lower right", "SW": "lower left"}
    return f"In this fixed arrangement, where is {a} relative to {b}?", f"{a} is to the {words[label]} of {b}."


def build_example(meta: dict, layout: dict, split: str) -> dict:
    lang, roster = meta["language"], meta["objects"]
    if lang == "zh":
        system = "使用对话中明确给出的固定布局回答问题。保持布局不变，用自然语言描述方向。"
        prompt = "对象名单为：" + "、".join(roster) + "。请用自然语言描述固定布局的完整顺序。"
    else:
        system = "Answer using the fixed arrangement explicitly stated in this conversation. Keep it unchanged and describe directions in natural language."
        prompt = "The object roster is: " + ", ".join(roster) + ". Describe the complete ordering of the fixed arrangement in natural language."
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}, {"role": "assistant", "content": describe(layout, lang)}]
    pairs = []
    for i, j in itertools.combinations(range(len(roster)), 2):
        label, signs = relation(layout, roster[i], roster[j])
        pairs.append({"pair_id": f"p{i:02d}_{j:02d}", "slots": [i, j], "object_a": roster[i], "object_b": roster[j], "relation": label, "axis_signs": signs})
    # Shuffle pair order and A/B orientation independently of the arrangement.
    unit = meta["unit_id"]
    order = sorted(pairs, key=lambda pair: sha(f"query-order\n{unit}\n{pair['pair_id']}".encode()))
    windows = [{"step": 0, "message_count": 3, "add_generation_prompt": False, "kind": "reveal_end", "current_pair_id": None, "earlier_pair_ids": []}]
    previous = []
    for step, pair in enumerate(order, 1):
        a, b = pair["object_a"], pair["object_b"]
        if int(sha(f"orientation\n{unit}\n{pair['pair_id']}".encode()), 16) % 2:
            a, b = b, a
        label, _ = relation(layout, a, b)
        question, answer = question_answer(a, b, label, lang)
        messages.append({"role": "user", "content": question})
        windows.append({"step": step, "message_count": len(messages), "add_generation_prompt": True, "kind": "query_pre_answer", "current_pair_id": pair["pair_id"], "query_objects": [a, b], "query_relation": label, "earlier_pair_ids": previous.copy()})
        messages.append({"role": "assistant", "content": answer})
        previous.append(pair["pair_id"])
    return {
        "example_id": meta["episode_id"], "unit_id": unit, "split": split,
        "dimension": meta["dimension"], "language": lang, "objects": roster,
        "source_replay_thinking": meta["replay_thinking"],
        "construction": "deterministic_natural_language_from_direct_reveal",
        "label_reference": "direct_reveal_self_report", "layout": layout,
        "messages": messages, "pair_targets": pairs, "observation_windows": windows,
    }


def window_messages(example: dict, window: dict) -> list[dict]:
    """Only this causal prefix, never the full trajectory, goes to the model."""
    return example["messages"][:window["message_count"]]


def natural_reveal_messages(record: dict, layout: dict) -> list[dict]:
    """Retain the saved initialization; replace the reveal request and answer."""
    lang, dim = record["meta"]["language"], record["meta"]["dimension"]
    if lang == "zh":
        request = "现在请揭示你选择的完整布局。用自然语言说明从左到右的顺序。"
        if dim == 2:
            request += "还要说明从下到上的顺序。"
    else:
        request = "Now reveal the complete arrangement you chose. Describe the left-to-right order in natural language."
        if dim == 2:
            request += " Also describe the bottom-to-top order."
    prefix = [{"role": turn["role"], "content": turn["content"]} for turn in record["turns"][:2]]
    return prefix + [{"role": "user", "content": request}, {"role": "assistant", "content": describe(layout, lang)}]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")


def prepare(archive: Path, output: Path, inventory: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    splits = original_splits()
    raw, examples, excluded, sources = [], [], [], []
    all_meta = {}
    members = defaultdict(dict)
    # Stream once: random access to adjacent files in gzip repeatedly inflates
    # the archive from its beginning.
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith("results/qwen3.8-27b/"):
                continue
            base, name = member.name.rsplit("/", 1)
            if name == "meta.json":
                data = tar.extractfile(member).read()
                meta = json.loads(data)
                all_meta[meta["episode_id"]] = meta
                if meta.get("branch") == "reveal":
                    members[base + "/"][name] = data
            elif "_reveal_" in base and name in {"turns.json", "status.json"}:
                members[base + "/"][name] = tar.extractfile(member).read()
    for base, files in sorted(members.items()):
        meta_bytes = files["meta.json"]
        meta = json.loads(meta_bytes)
        if meta.get("model_revision") != REVISION:
            raise ValueError("Unexpected source model revision")
        turn_bytes = files["turns.json"]
        status_bytes = files["status.json"]
        turns, status = json.loads(turn_bytes), json.loads(status_bytes)
        raw.append({"meta": meta, "turns": turns, "status": status})
        sources.append({"episode_id": meta["episode_id"], "members": {base + name: sha(data) for name, data in [("meta.json", meta_bytes), ("turns.json", turn_bytes), ("status.json", status_bytes)]}})
        try:
            if status.get("status") != "complete":
                raise ValueError("Source episode incomplete")
            layout = parse_world(meta, turns)
            examples.append(build_example(meta, layout, splits[meta["unit_id"]]))
        except (ValueError, KeyError, StopIteration, TypeError) as error:
            excluded.append({"episode_id": meta["episode_id"], "reason": str(error)})
    if not raw:
        raise ValueError("No matching Qwen reveal branches")
    # Independently check the reproduced split against the published test list.
    published = list(csv.DictReader(inventory.open(encoding="utf-8-sig")))
    for row in published:
        if row["trajectory_id"] not in all_meta or splits[row["unit_id"]] != "test":
            raise ValueError("Published probe test inventory mismatch")
    groups = defaultdict(set)
    for ex in examples:
        groups[ex["unit_id"]].add(ex["split"])
    assert all(len(value) == 1 for value in groups.values())
    # Repeated exact worlds are reported, not silently re-split or discarded.
    layouts = defaultdict(set)
    for ex in examples:
        key = json.dumps([ex["dimension"], ex["objects"], ex["layout"]], sort_keys=True)
        layouts[key].add(ex["split"])
    overlap = sum(len(value) > 1 for value in layouts.values())
    counts = {}
    for dim in [1, 2]:
        for split in ["train", "validation", "test"]:
            subset = [ex for ex in examples if ex["dimension"] == dim and ex["split"] == split]
            counts[f"{dim}d/{split}"] = {
                "units": len({ex["unit_id"] for ex in subset}), "trajectories": len(subset),
                "pair_targets": sum(len(ex["pair_targets"]) for ex in subset),
                "observation_windows": sum(len(ex["observation_windows"]) for ex in subset),
                "all_pair_window_targets": sum(len(ex["pair_targets"]) * len(ex["observation_windows"]) for ex in subset),
            }
    output.mkdir(parents=True)
    write_jsonl(output / "raw_reveal_trajectories.jsonl", raw)
    raw_by_id = {record["meta"]["episode_id"]: record for record in raw}
    for split in ["train", "validation", "test"]:
        subset = [ex for ex in examples if ex["split"] == split]
        write_jsonl(output / f"probe_{split}.jsonl", subset)
        write_jsonl(output / f"reveal_sft_{split}.jsonl", [{"example_id": ex["example_id"], "unit_id": ex["unit_id"], "construction": ex["construction"], "messages": natural_reveal_messages(raw_by_id[ex["example_id"]], ex["layout"])} for ex in subset])
    write_jsonl(output / "excluded.jsonl", excluded)
    # Human-readable preview of actual source-derived examples, not a toy world.
    preview = []
    for dim, lang in itertools.product([1, 2], ["en", "zh"]):
        ex = next(ex for ex in examples if ex["dimension"] == dim and ex["language"] == lang and len(ex["objects"]) == 6)
        preview.append(f"## {ex['example_id']} ({ex['split']})\n")
        for message in ex["messages"][:7]:
            preview.append(f"**{message['role']}**: {message['content']}\n")
    (output / "examples.md").write_text("\n".join(preview), encoding="utf-8")
    manifest = {
        "status": "data_prepared_not_trained", "model_id": "qwen3.8-27b", "model_revision": REVISION,
        "archive": str(archive.relative_to(ROOT)) if archive.is_relative_to(ROOT) else str(archive),
        "archive_sha256": sha(archive.read_bytes()), "split_seed": 20260919,
        "published_test_trajectories_verified": len(published),
        "raw_reveal_branches": len(raw), "valid_reveal_branches": len(examples), "excluded_branches": len(excluded),
        "counts": counts, "exact_layouts_shared_across_splits": overlap,
        "label_counts": dict(Counter(pair["relation"] for ex in examples for pair in ex["pair_targets"])),
        "unit_splits": splits, "sources": sources,
        "files": {p.name: sha(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    args = parser.parse_args()
    result = prepare(args.archive.resolve(), args.output.resolve(), args.inventory.resolve())
    print(json.dumps({key: result[key] for key in ["status", "raw_reveal_branches", "valid_reveal_branches", "counts", "exact_layouts_shared_across_splits"]}, indent=2))
