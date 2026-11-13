"""Six-scene task suitability check. Original images remain visible throughout.

Task prompts are fixed and never contain GT. GT is read only after generation,
for offline descriptive exact-match checks, not as a benchmark performance claim.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3VLForConditionalGeneration

from test_qwen_state_retention import QUESTION, atomic_json

TASKS = {
    "ordered_inventory": (QUESTION, 512),
    "object_count": ("How many geometric objects are visible in the image? Answer with one integer only.", 16),
    "leftmost_color": ("What is the color of the leftmost geometric object in the image? Answer with one color word only.", 16),
    "ordered_colors": ("List the colors of all geometric objects in the image, from left to right. Answer with a comma-separated list of color words only.", 64),
}


def score(answer, task, gt):
    objects = gt["objects"]
    expected = {
        "object_count": str(len(objects)),
        "leftmost_color": min(objects, key=lambda o: o["pixel_coords"][0])["color"],
        "ordered_inventory": [{"color": o["color"], "shape": o["shape"]}
            for o in sorted(objects, key=lambda o: o["pixel_coords"][0])],
        "ordered_colors": [o["color"] for o in sorted(objects, key=lambda o: o["pixel_coords"][0])],
    }[task]
    if task == "ordered_inventory":
        try:
            parsed = json.loads(answer)
        except ValueError:
            return {"exact_match": False, "valid_format": False, "expected": expected}
        valid = isinstance(parsed, list) and all(isinstance(o, dict) and "color" in o and "shape" in o for o in parsed)
        return {"exact_match": valid and parsed == expected, "valid_format": valid, "expected": expected}
    normalized = answer.strip().lower().strip('"\' .\n')
    if task == "ordered_colors":
        parsed = [s.strip() for s in normalized.split(",")]
        valid = all(s in {"gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"} for s in parsed)
        return {"exact_match": valid and parsed == expected, "valid_format": valid, "expected": expected}
    valid = bool(re.fullmatch(r"\d+", normalized)) if task == "object_count" else normalized in {"gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"}
    return {"exact_match": normalized == expected, "valid_format": valid, "expected": expected}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--kind", choices=["base", "cvrr"], required=True)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), default=["ordered_inventory", "object_count", "leftmost_color"])
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.manual_seed(20261109)
    dtype = getattr(torch, args.dtype)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.kind == "cvrr":
        model = AutoModelForImageTextToText.from_pretrained(str(args.model_path),
            trust_remote_code=True, dtype=dtype, device_map="cuda:0", local_files_only=True).eval()
        processor = None
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(str(args.model_path),
            dtype=dtype, device_map="cuda:0", attn_implementation="sdpa", local_files_only=True).eval()
        processor = AutoProcessor.from_pretrained(str(args.model_path), local_files_only=True)
    manifest = json.loads((args.data_root / "manifest.json").read_text())
    assert len(manifest["cases"]) == 6, "Development only: do not tune tasks on the forty-scene set"
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for case in manifest["cases"]:
        image_path = args.data_root / case["image"]
        assert hashlib.sha256(image_path.read_bytes()).hexdigest() == case["image_sha256"]
        image = Image.open(image_path).convert("RGB")
        for task in args.tasks:
            question, budget = TASKS[task]
            item_start = time.monotonic()
            with torch.inference_mode():
                if args.kind == "cvrr":
                    inputs = model.prepare_inputs(image, question)
                    answer_ids = model.generate(**inputs, do_sample=False,
                        max_new_tokens=budget, eos_token_id=model.tokenizer.eos_token_id)[0]
                    tokenizer = model.tokenizer
                else:
                    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
                    inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                        tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
                    output = model.generate(**inputs, do_sample=False, max_new_tokens=budget)
                    answer_ids = output[0, inputs["input_ids"].shape[1]:]
                    tokenizer = processor.tokenizer
                answer = tokenizer.decode(answer_ids, skip_special_tokens=True)
            # GT is accessed after generation and cannot enter inputs.
            gt = json.loads((args.data_root / case["ground_truth"]).read_text())
            row = {"case_id": case["case_id"], "n_objects": case["n_objects"], "task": task,
                "question": question, "answer": answer, "answer_token_ids": answer_ids.tolist(),
                "input_token_ids": inputs["input_ids"][0].tolist(), "max_new_tokens": budget,
                "hit_token_budget": answer_ids.numel() == budget,
                "condition": "native_original_image_visible", "image_sha256": case["image_sha256"],
                "elapsed_seconds": time.monotonic()-item_start, **score(answer, task, gt)}
            atomic_json(args.output / f"{case['case_id']}_{task}.json", row)
            rows.append(row)
            print(json.dumps({k: row[k] for k in ["case_id", "task", "answer", "exact_match", "valid_format"]}), flush=True)
    summary = {"status": "six_scene_development_completed", "model": str(args.model_path),
        "kind": args.kind, "dtype": args.dtype, "independent_scenes": 6,
        "responses": len(rows), "tasks": {t: {"correct": sum(r["exact_match"] for r in rows if r["task"] == t),
            "valid": sum(r["valid_format"] for r in rows if r["task"] == t), "total": 6} for t in args.tasks},
        "elapsed_seconds": time.monotonic()-start, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
        "scope": "Development task suitability only. Images remain visible, no hidden-state performance claim."}
    atomic_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
