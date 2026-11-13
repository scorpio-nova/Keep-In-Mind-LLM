"""Four fresh-context channels on fixed WhatsUp cases. G1 is a prior control."""
import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import re
import time

import requests

ROOT = Path(__file__).resolve().parent
LABELS = {"A": ["left_of", "right_of", "on", "under"],
          "B": ["left_of", "right_of", "in_front_of", "behind"]}
GOLD_MAP = {"in-front_of": "in_front_of"}
SYSTEM = "Follow the user's instructions. Give only the requested answer, without reasoning."


def sha(value):
    return hashlib.sha256(value).hexdigest()


def clean_content(response):
    choices = response.get("choices", [])
    if not choices:
        return ""
    text = choices[0].get("message", {}).get("content") or ""
    # Observed provider template artifact, fixed before evaluation. Never parse reasoning_content.
    return re.sub(r"^\s*<think>\s*", "", text, count=1).strip()


def request(conf, model, messages, tokens, output, request_id, metadata):
    path = output / "requests" / (request_id + ".json")
    payload = {"model": model, "messages": messages, "temperature": 0,
               "max_tokens": tokens, "chat_template_kwargs": {"enable_thinking": False}}
    input_sha = sha(json.dumps(payload, sort_keys=True).encode())
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["input_sha256"] != input_sha:
            raise ValueError("Refusing to reuse a request ID for changed input")
        return cached
    record = {**metadata, "request_id": request_id, "input_sha256": input_sha,
              "requested_model": model, "settings": {k: v for k, v in payload.items() if k != "messages"},
              "messages": [{"role": m["role"], "content": [
                  {"type": "image_reference", "image_sha256": metadata["image_sha256"]}
                  if item["type"] == "image_url" else item for item in m["content"]]}
                  if isinstance(m["content"], list) else m for m in messages],
              "attempts": []}
    for attempt in range(2):
        start = time.monotonic()
        try:
            r = requests.post(conf["base_url"].rstrip("/") + "/chat/completions",
                              headers={"Authorization": "Bearer " + conf["api_key"]},
                              json=payload, timeout=(10, 55))
            data = r.json()
            record["attempts"].append({"http_status": r.status_code, "response": data,
                                       "elapsed_seconds": round(time.monotonic() - start, 3)})
            if r.status_code == 200:
                record.update(http_status=200, response=data, content=clean_content(data))
                break
            if r.status_code not in {429, 500, 502, 503, 504}:
                break
        except (requests.RequestException, ValueError) as exc:
            record["attempts"].append({"error_type": type(exc).__name__,
                                       "elapsed_seconds": round(time.monotonic() - start, 3)})
        if attempt == 0:
            time.sleep(1)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def messages(text, image=None):
    content = text if image is None else [{"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": image}}]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def run_case(case, conf, args):
    image_bytes = (ROOT / "whatsup_pilot" / case["local_image"]).read_bytes()
    if sha(image_bytes) != case["image_sha256"]:
        raise ValueError("Image hash mismatch")
    image = "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode()
    meta = {k: case[k] for k in ["case_id", "group_id", "subset", "split", "image_sha256"]}
    note_prompt = (f"Describe the visible spatial relationship of the {case['object_a']} "
                   f"to the {case['object_b']} in this photograph. Write a concise scene note "
                   "of at most 60 words that another person can use without the photograph. "
                   "Output only the note; do not give reasoning.")
    note = request(conf, args.model, messages(note_prompt, image), 256, args.output,
                   case["case_id"] + "_note", {**meta, "arm": "note"})
    text = (f"What is the spatial relation of the {case['object_a']} to the {case['object_b']}? "
            f"Choose exactly one of: {', '.join(LABELS[case['subset']])}. "
            "Output only the relation label, without reasoning.")
    arms = {}
    # Every decoder receives a fresh request. No observation state or READY turn is replayed in G1.
    for arm, with_image, with_note in [("G1", False, False), ("G2", False, True),
                                      ("G3", True, False), ("G4", True, True)]:
        if with_note and not note.get("content"):
            arms[arm] = {"valid": False, "reason": "description_request_failed"}
            continue
        prompt = text
        if with_note:
            prompt += "\nScene note from an earlier observation:\n" + note["content"]
        row = request(conf, args.model, messages(prompt, image if with_image else None),
                      128, args.output, case["case_id"] + "_" + arm,
                      {**meta, "arm": arm, "note_sha256": sha(note.get("content", "").encode()) if with_note else None})
        content = row.get("content", "")
        valid = content in LABELS[case["subset"]]
        arms[arm] = {"content": content, "valid": valid,
                     "correct": valid and content == GOLD_MAP.get(case["gold_relation"], case["gold_relation"]),
                     "http_status": row.get("http_status")}
    return {**meta, "gold_relation": case["gold_relation"], "note": note.get("content", ""), "arms": arms}


def summarize(results):
    rng = random.Random(20261107)
    out = {}
    for arm in ["G1", "G2", "G3", "G4"]:
        groups = defaultdict(list)
        for r in results:
            groups[r["group_id"]].append(r["arms"][arm].get("correct", False))
        group_scores = [sum(v) / len(v) for v in groups.values()]
        boots = sorted(sum(rng.choice(group_scores) for _ in group_scores) / len(group_scores)
                       for _ in range(2000)) if group_scores else []
        out[arm] = {"n_images": len(results), "n_object_groups": len(groups),
                    "correct": sum(r["arms"][arm].get("correct", False) for r in results),
                    "invalid": sum(not r["arms"][arm].get("valid", False) for r in results),
                    "accuracy": sum(group_scores) / len(group_scores) if group_scores else None,
                    "cluster_bootstrap_95_interval": [boots[49], boots[1949]] if boots else None,
                    "four_image_set_correct": sum(len(v) == 4 and all(v) for v in groups.values()),
                    "by_subset": {s: {"n": sum(r["subset"] == s for r in results),
                        "correct": sum(r["subset"] == s and r["arms"][arm].get("correct", False) for r in results)}
                        for s in ["A", "B"]}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--model", default="sqz-qwen3-6-35b-a3b")
    ap.add_argument("--split", choices=["development", "pilot"], required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    conf = json.loads(args.config.read_text())
    manifest = json.loads((ROOT / "whatsup_pilot/manifest.json").read_text())
    cases = [c for c in manifest["cases"] if c["split"] == args.split]
    (args.output / "requests").mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_case, c, conf, args) for c in cases]):
            results.append(future.result())
            report = {"model": args.model, "split": args.split, "base_url": conf["base_url"],
                      "scope": "Relation recovery; G1 is a fresh-context prior control, not private memory",
                      "completed": len(results), "expected": len(cases),
                      "results": sorted(results, key=lambda r: r["case_id"]), "summary": summarize(results)}
            (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(json.dumps({"completed": len(results), "expected": len(cases),
                              "summary": {a: {k: v[k] for k in ["correct", "invalid"]} for a, v in report["summary"].items()}}), flush=True)


if __name__ == "__main__":
    main()
