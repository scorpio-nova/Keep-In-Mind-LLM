"""Small authenticated text/vision probes; never records authentication headers."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parent
MODELS = ["sqz-gpt-oss-120b", "sqz-qwen3-235b", "sqz-qwq-32b",
          "sqz-deepseek-r1-14b", "sqz-qwen3-6-27b", "sqz-qwen3-6-35b-a3b"]


def probe(conf, model, kind, content, extra=None):
    payload = {"model": model, "messages": [{"role": "user", "content": content}],
               "temperature": 0, "max_tokens": 512, **(extra or {})}
    started = time.monotonic()
    row = {"requested_model": model, "kind": kind,
           "input_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
           "settings": {k: v for k, v in payload.items() if k != "messages"}}
    try:
        response = requests.post(conf["base_url"].rstrip("/") + "/chat/completions",
                                 headers={"Authorization": "Bearer " + conf["api_key"]},
                                 json=payload, timeout=(10, 55))
        row.update(http_status=response.status_code, response=response.json())
    except (requests.RequestException, ValueError) as exc:
        row["error_type"] = type(exc).__name__
    row["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return row


def image_content(case):
    raw = (ROOT / "whatsup_pilot" / case["local_image"]).read_bytes()
    labels = ["left_of", "right_of", "on", "under"] if case["subset"] == "A" else ["left_of", "right_of", "in_front_of", "behind"]
    text = (f"In this photograph, what is the spatial relation of the {case['object_a']} "
            f"to the {case['object_b']}? Choose exactly one of: {', '.join(labels)}. "
            "Return only the relation label, without reasoning.")
    return [{"type": "text", "text": text}, {"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(raw).decode()}}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    conf = json.loads(args.config.read_text())
    manifest = json.loads((ROOT / "whatsup_pilot/manifest.json").read_text())
    dev = [c for c in manifest["cases"] if c["split"] == "development"]
    cases = [next(c for c in dev if c["subset"] == "A" and c["gold_relation"] == r)
             for r in ["left_of", "right_of"]]
    jobs = [(m, "text", "Reply exactly SQZ_OK.", None, None) for m in MODELS]
    for m in MODELS[-2:]:
        for case in cases:
            jobs.append((m, "image", image_content(case), None, case))
        jobs.append((m, "text_thinking_disabled", "Reply exactly SQZ_OK.",
                     {"chat_template_kwargs": {"enable_thinking": False}}, None))
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(probe, conf, m, k, c, e): case for m, k, c, e, case in jobs}
        for future in as_completed(futures):
            row = future.result()
            case = futures[future]
            if case:
                row.update(case_id=case["case_id"], gold_relation=case["gold_relation"], image_sha256=case["image_sha256"])
            results.append(row)
            args.output.write_text(json.dumps({"base_url": conf["base_url"], "results": results}, ensure_ascii=False, indent=2))
            choices = row.get("response", {}).get("choices", [])
            print(json.dumps({"model": row["requested_model"], "kind": row["kind"],
                              "http_status": row.get("http_status"), "error_type": row.get("error_type"),
                              "seconds": row["elapsed_seconds"],
                              "messages": [c.get("message") for c in choices],
                              "error": row.get("response", {}).get("error", row.get("response", {}).get("detail"))}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
