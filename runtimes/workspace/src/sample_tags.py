"""Deterministic format/length tags. No semantic judge or inference calls.

Can also run directly on the GPU host; only aggregate tags are exported.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import time

if __package__:
    from .response_json import extract_pairwise_records
    from .trajectory_store import iter_episode_records, read_episode_record
else:  # Preserve direct execution on experiment hosts.
    from response_json import extract_pairwise_records
    from trajectory_store import iter_episode_records, read_episode_record

TAG_VERSION = "format-length-v3-json-lines"
ACK_RULE_VERSION = "ready-terminal-punctuation-v1"


def acknowledgement_format(meta, text):
    """Validate READY with optional terminal full stops, exclamation marks and whitespace."""
    ready = "READY" if meta.get("language", "en") == "en" else "准备好了"
    clean = (text or "").strip()
    candidate = clean if meta.get("initial_condition") == "READY_ONLY" else (clean.splitlines()[-1] if clean else "")
    normalized = candidate.rstrip(".。!！ \t\r\n")
    accepted = normalized == ready
    return {"rule_version": ACK_RULE_VERSION, "valid": accepted}


def retag_acknowledgement(meta, turns, saved_tags):
    """Apply the revised acknowledgement rule to archived tags, preserving other checks."""
    result = deepcopy(saved_tags)
    assistants = [t for t in turns if t.get("role") == "assistant"]
    result["archived_tag_version"] = saved_tags.get("tag_version")
    result["tag_version"] = TAG_VERSION
    result["acknowledgement"] = None
    if not assistants:
        return result
    ack = acknowledgement_format(meta, assistants[0].get("content"))
    result["acknowledgement"] = ack
    first = next(t for t in result["per_turn"] if t["model_turn"] == 1)
    errors = set(first["format_tags"]) - {"s0_ack_format"}
    if not ack["valid"]:
        errors.add("s0_ack_format")
    first["format_tags"] = sorted(errors)
    all_errors = set(result["format_tags"]) - {"s0_ack_format"}
    if not ack["valid"]:
        all_errors.add("s0_ack_format")
    result["format_tags"] = sorted(all_errors)
    result["format_status"] = ("fail" if all_errors - {"format_schema_not_supported"} else
                               "partial" if "format_schema_not_supported" in all_errors else
                               "pass" if result["generation_status"] == "complete" else "partial")
    return result


def finish_reason(turn):
    raw = turn.get("raw_payload") or {}
    reason = raw.get("finish_reason") or raw.get("stop_reason")
    choices = raw.get("choices")
    if not reason and isinstance(choices, list) and choices:
        reason = choices[0].get("finish_reason")
    return reason


def query_batches(meta):
    queries = meta.get("queries") or []
    size = max(1, math.ceil(len(queries) / 4))
    return [queries[i:i + size] for i in range(0, len(queries), size)]


def decode_answer(text, branch):
    tags = set()
    duplicate_keys = []

    def pairs_hook(pairs):
        data = {}
        for key, value in pairs:
            if key in data:
                duplicate_keys.append(key)
            data[key] = value
        return data

    def reject_constant(value):
        raise ValueError(value)

    def parse(value):
        return json.loads(value, object_pairs_hook=pairs_hook, parse_constant=reject_constant)

    try:
        data = parse(text.strip())
    except (ValueError, TypeError):
        opener, closer = ("[", "]") if branch == "pairwise" else ("{", "}")
        start, end = text.find(opener), text.rfind(closer)
        duplicate_keys.clear()
        try:
            if not 0 <= start < end:
                raise ValueError("No JSON container")
            data = parse(text[start:end + 1])
            tags.add("json_surrounding_text")
        except (ValueError, TypeError):
            if branch != "pairwise":
                return None, {"invalid_json"}
            duplicate_keys.clear()
            try:
                data = extract_pairwise_records(text, object_pairs_hook=pairs_hook, parse_constant=reject_constant)
                tags.add("json_surrounding_text")
            except (ValueError, TypeError):
                return None, {"invalid_json"}
    if branch == "pairwise" and isinstance(data, dict) and "query_id" in data:
        data = [data]
        tags.add("json_surrounding_text")
    if duplicate_keys:
        tags.add("duplicate_json_key")
    return data, tags


def response_format_tags(text, meta, queries=None):
    if meta.get("scenario", "abstract") not in {"abstract", "market"}:
        return {"format_schema_not_supported"}
    branch = meta.get("branch", "pairwise")
    data, tags = decode_answer(text, branch)
    if "invalid_json" in tags:
        return tags
    if branch == "reveal":
        if not isinstance(data, dict):
            return tags | {"wrong_json_shape"}
        if meta.get("scenario") == "market":
            fields = ["position_order_left_to_right", "price_order_low_to_high"]
        else:
            fields = ["x_order_left_to_right"] + (["y_order_bottom_to_top"] if meta.get("dimension", 1) == 2 else [])
        if set(data) - set(fields):
            tags.add("unexpected_json_fields")
        for field in fields:
            if field not in data:
                tags.add("missing_reveal_axis")
                continue
            values = data[field]
            expected = meta["objects"]
            if not (isinstance(values, list) and all(isinstance(x, str) for x in values)
                    and len(values) == len(expected) and set(values) == set(expected)):
                tags.add("invalid_reveal_objects")
        return tags
    if not isinstance(data, list):
        return tags | {"wrong_json_shape"}
    if queries is None:
        return tags | {"query_metadata_missing"}
    expected = [q["query_id"] for q in queries]
    if len(data) != len(expected):
        tags.add("wrong_item_count")
    if any(not isinstance(item, dict) for item in data):
        tags.add("non_object_items")
    items = [item for item in data if isinstance(item, dict)]
    if any(set(item) - {"query_id", "relation"} for item in items):
        tags.add("unexpected_json_fields")
    if any(not isinstance(item.get("query_id"), str) for item in items):
        tags.add("invalid_query_id")
    ids = [item["query_id"] for item in items if isinstance(item.get("query_id"), str)]
    if any(n > 1 for n in Counter(ids).values()):
        tags.add("duplicate_query_id")
    if set(ids) - set(expected):
        tags.add("unexpected_query_id")
    if set(expected) - set(ids):
        tags.add("missing_query_id")
    if len(ids) == len(expected) and set(ids) == set(expected) and ids != expected:
        tags.add("query_order_mismatch")
    query_map = {q["query_id"]: q for q in queries}
    for item in items:
        qid = item.get("query_id")
        query = query_map.get(qid, {}) if isinstance(qid, str) else {}
        if meta.get("scenario") == "market":
            allowed = {"LEFT", "RIGHT"} if query.get("axis") == "position" else {"LOWER", "HIGHER"}
        else:
            allowed = {"LEFT", "RIGHT"} if meta.get("dimension", 1) == 1 else {"NW", "NE", "SW", "SE"}
        relation = item.get("relation")
        if not isinstance(relation, str) or relation not in allowed:
            tags.add("invalid_relation_label")
    return tags


def tag_sample(meta, turns, status=None):
    """Report observed violations; never infer semantic relevance or ability."""
    state = status if isinstance(status, dict) else {"status": status}
    assistants = [t for t in turns if t.get("role") == "assistant"]
    batches = ([] if meta.get("_judge_scope") == "initialization_only" else
               query_batches(meta) if meta.get("branch") == "pairwise" else [[]])
    expected = 1 + len(batches)
    generation_status = state.get("status") or ("complete" if len(assistants) == expected else "incomplete_generation")
    if not state.get("status") and any(finish_reason(t) in {"length", "max_tokens", "max_output_tokens"} for t in assistants):
        generation_status = "incomplete_generation"
    generation_tags = set()
    if generation_status in {"initialization_failed", "generation_error", "incomplete_generation"}:
        generation_tags.add(generation_status)
    reason = str(state.get("reason") or "") + " " + str(state.get("error") or "")
    if re.search(r"context.{0,40}(overflow|exceed|limit|window)|exceed.{0,40}context|input.*\+.*budget.*(?:>|exceed)", reason, re.I):
        generation_tags.add("context_overflow")
    format_tags = set()
    per_turn = []
    for index, turn in enumerate(assistants):
        text = turn.get("content") or ""
        stop = finish_reason(turn)
        truncated = stop in {"length", "max_tokens", "max_output_tokens"}
        if truncated:
            generation_tags.add("output_truncated")
        if index == 0:
            errors = set() if acknowledgement_format(meta, text)["valid"] else {"s0_ack_format"}
        elif index <= len(batches):
            errors = response_format_tags(text, meta, batches[index - 1])
        else:
            errors = {"unexpected_response_turn"}
        if not text.strip():
            errors.add("empty_response")
        format_tags.update(errors)
        per_turn.append({"model_turn": index + 1, "format_tags": sorted(errors),
                         "output_truncated": truncated, "finish_reason": stop,
                         "assessment_scope": "truncated_output" if truncated else "observed_output"})
    if generation_status not in {"pending", "running", "paused"} and len(assistants) != expected:
        format_tags.add("missing_response_turns" if len(assistants) < expected else "unexpected_response_turn")
    assessable_errors = format_tags - {"format_schema_not_supported"}
    format_status = ("not_assessed" if not assistants else "fail" if assessable_errors else
                     "partial" if "format_schema_not_supported" in format_tags else
                     "pass" if generation_status == "complete" else "partial")
    return {"tag_version": TAG_VERSION, "generation_status": generation_status,
            "acknowledgement": acknowledgement_format(meta, assistants[0].get("content")) if assistants else None,
            "format_status": format_status, "format_tags": sorted(format_tags),
            "generation_tags": sorted(generation_tags), "observed_model_turns": len(assistants),
            "expected_model_turns": expected, "per_turn": per_turn}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir")
    parser.add_argument("--output", required=True, help="Aggregate tag JSON path, or '-' for stdout")
    args = parser.parse_args()
    root = Path(args.results_dir)
    dashboard = root.parent / "dashboard_data.json"
    read = lambda p: json.loads(p.read_text())
    if dashboard.exists():
        records = [r for r in read(dashboard)["records"] if r["cohort"] == "new"]
    else:
        records = [
            {"model": r["model_id"], "episode_id": r["episode_id"]}
            for r in iter_episode_records(root)
        ]
    rows, counts = [], defaultdict(Counter)
    for record in records:
        identity = {"model": record["model"], "episode_id": record["episode_id"]}
        stored = read_episode_record(root, record["model"], record["episode_id"])
        if stored is None:
            result = {**identity, "generation_status": record.get("status", "pending"),
                      "format_status": "not_assessed", "format_tags": [], "generation_tags": []}
        else:
            meta = stored["meta"]
            state = stored.get("status") or None
            turns = stored["turns"]
            result = {**identity, **tag_sample(meta, turns, state)}
        rows.append(result)
        counts[record["model"]]["samples"] += 1
        counts[record["model"]]["format_" + result["format_status"]] += 1
        counts[record["model"]].update(result["format_tags"] + result["generation_tags"])
    output = {"tag_version": TAG_VERSION, "generated_at": time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if Path(__file__).exists() else None,
              "scope": "Observed format and generation tags only; no semantic relevance judgments. Tag counts can overlap.",
              "models": {m: dict(c) for m, c in counts.items()}, "records": rows}
    serialized = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
    if args.output == "-":
        print(serialized)
    else:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(serialized)
        temporary.replace(path)
        print(json.dumps({"tag_version": TAG_VERSION, "samples": len(rows), "models": output["models"]}))


if __name__ == "__main__":
    main()
