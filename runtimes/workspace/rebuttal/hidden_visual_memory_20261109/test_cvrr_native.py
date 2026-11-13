"""Native released CVRR inference smoke; do not mislabel as closed-eye recurrence."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText

QUESTION = "List all visible geometric objects ordered from left to right in the image. Return only a JSON array; each entry has color and shape. Do not include reasoning."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model = AutoModelForImageTextToText.from_pretrained(str(args.model_path),
        trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
    torch.cuda.reset_peak_memory_stats()
    manifest = json.loads((args.data_root / "manifest.json").read_text())
    case = next(c for c in manifest["cases"] if c["n_objects"] == 3)
    image = Image.open(args.data_root / case["image"]).convert("RGB")
    inputs = model.prepare_inputs(image, QUESTION)
    with torch.inference_mode():
        answer = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
            eos_token_id=model.tokenizer.eos_token_id)
    result = {"status": "native_inference_completed", "case_id": case["case_id"],
        "question": QUESTION, "answer_token_ids": answer[0].tolist(),
        "answer": model.tokenizer.decode(answer[0], skip_special_tokens=True),
        "elapsed_seconds": time.monotonic()-start, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
        "config": model.config.to_dict(), "scope": "Native CVRR keeps visual access during recurrence; not closed-eye recurrence",
        "custom_code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.model_path.glob('*.py')}}
    (args.output / "native_smoke.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print(json.dumps({k:v for k,v in result.items() if k not in ['config','custom_code_sha256']},ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
