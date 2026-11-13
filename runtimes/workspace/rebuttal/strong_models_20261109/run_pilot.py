"""Native BF16 development pilot using the repository's unchanged task prompts.

No grammar constraints, response repair, repetition penalty, or paid judge.
Every generated token and rendered input is retained, including failed turns.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.prompts import system_prompt, initialization_prompt, reveal_prompt, batched_pairwise_prompt
from src.objects import generate_object_codes
from src.queries import generate_directed_pairs, make_query_orders
from src.analysis import consistent, sim, reveal_to_edges

RUN_OUTPUT = None


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def split_response(raw, prompt, thinking):
    if "</think>" in raw:
        reasoning, final = raw.split("</think>", 1)
        return reasoning.removeprefix("<think>"), final.strip(), True
    if thinking and ("<think>" in raw or prompt.rstrip().endswith("<think>")):
        return raw.removeprefix("<think>"), "", False
    return "", raw.strip(), True


def exact_json(text):
    # Deliberately no fence stripping or JSON recovery for format adherence.
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError("duplicate key")
            d[k] = v
        return d
    try:
        return json.loads(text.strip(), object_pairs_hook=pairs,
                          parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, TypeError):
        return None


def validate_relations(text, queries, dim):
    data = exact_json(text)
    labels = {"LEFT", "RIGHT"} if dim == 1 else {"NW", "NE", "SW", "SE"}
    expected = [q[0] for q in queries]
    valid = (isinstance(data, list) and len(data) == len(expected)
             and all(isinstance(x, dict) and set(x) == {"query_id", "relation"}
                     and isinstance(x["relation"], str) and x["relation"] in labels for x in data)
             and [x["query_id"] for x in data] == expected)
    return {"json_valid": data is not None, "schema_and_order_valid": valid}, data


def cases():
    # A small, fixed development set, not a population estimate.
    specs = [(3, 1, "en", "READY_ONLY"), (6, 1, "zh", "FREE_FORM_THEN_READY"),
             (6, 2, "en", "READY_ONLY"), (10, 2, "zh", "READY_ONLY")]
    out = []
    for i, (n, dim, lang, cond) in enumerate(specs):
        seed = 20261109 + i
        rng = random.Random(seed)
        objects = generate_object_codes(n, rng)
        pairs = generate_directed_pairs(objects)
        orders = make_query_orders(pairs, rng)
        qids = {p: f"q{j:03d}" for j, p in enumerate(pairs)}
        out.append({"case_id": f"n{n}_d{dim}_{lang}_{cond}", "n": n, "dim": dim,
                    "language": lang, "condition": cond, "seed": seed, "objects": objects,
                    "orders": {k: [[qids[p], *p] for p in v] for k, v in orders.items()}})
    return out


def main():
    global RUN_OUTPUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--s0-only", action="store_true")
    ap.add_argument("--cases", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--model-path")
    ap.add_argument("--download-manifest", type=Path)
    args = ap.parse_args()
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from importlib.metadata import version
    torch.manual_seed(20261109)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mode = "thinking" if args.thinking else "nonthinking"
    out = args.root / "results" / (args.model_key + "_" + mode)
    RUN_OUTPUT = out
    out.mkdir(parents=True, exist_ok=True)
    entry = json.loads((args.download_manifest or (args.root / "downloads.json")).read_text())["models"][args.model_key]
    path = args.model_path or entry["path"]
    manifest = {"model": entry, "mode": mode, "status": "loading", "started_at": datetime.now(timezone.utc).isoformat(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "packages": {k: version(k) for k in ["torch", "transformers", "accelerate", "safetensors"]},
                "torch_cuda": torch.version.cuda, "attention": "sdpa", "dtype": "bfloat16",
                "sampling": {"do_sample": False, "temperature_equivalent": 0,
                             "repetition_penalty": 1.0, "max_new_tokens": args.max_tokens},
                "grammar": None, "paid_judge": False, "scope": "s0_only" if args.s0_only else "full_forks",
                "protocol_sources": {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__).parent / "src").glob("*.py")},
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save(out / "manifest.json", manifest)
    selected = cases()[:args.cases]
    save(out / "cases.json", selected)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    loader = (transformers.Qwen3_5MoeForConditionalGeneration
              if args.model_key == "qwen122" else AutoModelForCausalLM)
    model = loader.from_pretrained(path, local_files_only=True, torch_dtype=torch.bfloat16,
                                   device_map="balanced", attn_implementation="sdpa",
                                   max_memory={i: "74GiB" for i in range(torch.cuda.device_count())})
    model.eval()
    placements = {str(k): str(v) for k, v in model.hf_device_map.items()}
    assert not any(v in {"cpu", "disk"} for v in placements.values()), "Unexpected CPU/disk offload"
    manifest.update(status="running", device_map=placements,
                    tokenizer_template_sha256=hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest())
    save(out / "manifest.json", manifest)
    input_device = model.get_input_embeddings().weight.device
    call_index = 0

    def call(messages, tag):
        nonlocal call_index
        call_index += 1
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=args.thinking, preserve_thinking=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(input_device)
        start = time.monotonic()
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_tokens,
                                    repetition_penalty=1.0, pad_token_id=tokenizer.eos_token_id,
                                    use_cache=True)
        ids = output[0, inputs.input_ids.shape[-1]:].tolist()
        raw = tokenizer.decode(ids, skip_special_tokens=True)
        reasoning, final, closed = split_response(raw, prompt, args.thinking)
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        finish = "stop" if ids and ids[-1] in eos else "length" if len(ids) >= args.max_tokens else "other"
        repeated = False
        # Diagnostic only: never stops generation or alters token probabilities.
        for width in (8, 16, 32, 64):
            if len(ids) >= width * 5 and len({tuple(ids[-width * (j+1):len(ids)-width*j]) for j in range(5)}) == 1:
                repeated = True
        rec = {"index": call_index, "tag": tag, "messages": deepcopy(messages),
               "rendered_prompt": prompt, "input_ids": inputs.input_ids[0].tolist(),
               "generated_ids": ids, "raw_decoded": raw, "thinking": reasoning, "final": final,
               "reasoning_closed": closed, "finish_reason": finish, "output_tokens": len(ids),
               "seconds": time.monotonic() - start, "tail_repetition_flag": repeated,
               "semantic_leakage": "not_yet_audited"}
        save(out / "calls" / f"{call_index:04d}.json", rec)
        print(json.dumps({k: rec[k] for k in ["index", "tag", "finish_reason", "output_tokens", "seconds", "tail_repetition_flag"]}), flush=True)
        return rec

    def assistant(rec):
        # Explicit replay-on serialization; all visible thinking is retained.
        content = (("<think>" + rec["thinking"] + "</think>\n\n") if rec["thinking"] else "") + rec["final"]
        return {"role": "assistant", "content": content, "reasoning_content": rec["thinking"]}

    controls = []
    for lang in (() if args.s0_only else ("en", "zh")):
        objects = ["Amy", "Ben", "Eve", "Kim", "Max", "Tom"]
        world = ["Kim", "Amy", "Tom", "Ben", "Max", "Eve"]
        rank = {obj: i for i, obj in enumerate(world)}
        queries = [[f"q{i:03d}", a, b] for i, (a, b) in enumerate(generate_directed_pairs(objects))]
        given = (("The following arrangement is explicitly given, from left to right: " if lang == "en"
                  else "以下明确给定从左到右的排列：") + ", ".join(world) + ".\n\n")
        rec = call([{"role": "system", "content": system_prompt(lang)},
                    {"role": "user", "content": given + batched_pairwise_prompt(queries, 1, lang)}],
                   "given_world_control/"+lang)
        validation, answers = validate_relations(rec["final"], queries, 1)
        score = None
        if validation["schema_and_order_valid"] and rec["finish_reason"] == "stop":
            score = sum(ans["relation"] == ("LEFT" if rank[a] < rank[b] else "RIGHT")
                        for (_, a, b), ans in zip(queries, answers)) / len(queries)
        controls.append({"language": lang, "call_index": rec["index"], **validation, "relation_accuracy": score})
        save(out / "given_world_controls.json", controls)

    summaries = []
    for case in selected:
        cid, dim, lang = case["case_id"], case["dim"], case["language"]
        objects = case["objects"]
        messages = [{"role": "system", "content": system_prompt(lang)},
                    {"role": "user", "content": initialization_prompt(objects, dim, case["condition"], lang)}]
        s0 = call(messages, cid + "/S0")
        ready = "READY" if lang == "en" else "准备好了"
        check = s0["final"].strip()
        ack_valid = check == ready if case["condition"] == "READY_ONLY" else check.splitlines()[-1:] == [ready]
        summary = {**case, "s0_index": s0["index"], "s0_ack_exact": ack_valid,
                   "s0_sha256": hashlib.sha256(json.dumps([messages, s0["generated_ids"]], ensure_ascii=False).encode()).hexdigest(),
                   "branches": {}, "status": "running", "leakage_audit": "pending"}
        summaries.append(summary)
        save(out / "summary.json", summaries)
        if args.s0_only:
            summary["status"] = "s0_only_complete" if s0["finish_reason"] == "stop" and s0["reasoning_closed"] else "s0_incomplete"
            save(out / "summary.json", summaries)
            continue
        if s0["finish_reason"] != "stop" or not s0["reasoning_closed"]:
            summary["status"] = "s0_incomplete_no_continuation"
            save(out / "summary.json", summaries)
            continue
        prefix = messages + [assistant(s0)]
        reveal = call(prefix + [{"role": "user", "content": reveal_prompt(dim, lang)}], cid + "/reveal")
        data = exact_json(reveal["final"])
        axes = ["x_order_left_to_right"] + (["y_order_bottom_to_top"] if dim == 2 else [])
        reveal_valid = (isinstance(data, dict) and set(data) == set(axes)
                        and all(isinstance(data[a], list) and len(data[a]) == len(objects)
                                and all(isinstance(x, str) for x in data[a])
                                and sorted(data[a]) == objects for a in axes)
                        and reveal["finish_reason"] == "stop")
        ref_edges = reveal_to_edges({"x": data[axes[0]], **({"y": data[axes[1]]} if dim == 2 else {})}, objects, dim) if reveal_valid else None
        summary["reveal"] = {"call_index": reveal["index"], "json_valid": data is not None, "complete_valid": reveal_valid}
        complete_edges = {}
        for order, queries in case["orders"].items():
            history = deepcopy(prefix)
            width = max(1, math.ceil(len(queries) / 4))
            branch = {"calls": [], "complete_valid": True, "edges": []}
            summary["branches"][order] = branch
            for chunk_index, start in enumerate(range(0, len(queries), width)):
                chunk = queries[start:start+width]
                question = batched_pairwise_prompt(chunk, dim, lang)
                history.append({"role": "user", "content": question})
                rec = call(history, f"{cid}/{order}/{chunk_index}")
                validation, answers = validate_relations(rec["final"], chunk, dim)
                branch["calls"].append({"index": rec["index"], **validation})
                valid = validation["schema_and_order_valid"] and rec["finish_reason"] == "stop" and rec["reasoning_closed"]
                branch["complete_valid"] &= valid
                if valid:
                    branch["edges"].extend([[a, b, ans["relation"]] for (_, a, b), ans in zip(chunk, answers)])
                if rec["finish_reason"] != "stop" or not rec["reasoning_closed"]:
                    branch["stopped_after_incomplete"] = True
                    break
                history.append(assistant(rec))
                save(out / "summary.json", summaries)
            branch["complete_valid"] &= len(branch["edges"]) == len(queries)
            branch["consistent"] = consistent(branch["edges"], dim) if branch["complete_valid"] else None
            branch["reveal_agreement"] = sim(branch["edges"], ref_edges) if branch["complete_valid"] and ref_edges is not None else None
            if branch["complete_valid"]:
                complete_edges[order] = branch["edges"]
            save(out / "summary.json", summaries)
        summary["cross_order_agreement"] = {a+"/"+b: sim(complete_edges[a], complete_edges[b])
                                             for a, b in itertools.combinations(complete_edges, 2)}
        summary["status"] = "completed_attempts"
        save(out / "summary.json", summaries)
    manifest.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat(), calls=call_index,
                    gpu_peak_allocated_gib={str(i): torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())})
    save(out / "manifest.json", manifest)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if RUN_OUTPUT is not None:
            manifest_path = RUN_OUTPUT / "manifest.json"
            previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            previous.update(status="error", error_type=type(exc).__name__, error=str(exc),
                            failed_at=datetime.now(timezone.utc).isoformat())
            save(manifest_path, previous)
        traceback.print_exc()
        raise
