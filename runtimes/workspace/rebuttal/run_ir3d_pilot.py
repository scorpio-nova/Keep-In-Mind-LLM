"""Small paired IR3D scene-parameter pilot with fresh visual/text channels."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time
import threading

import requests

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"
MODEL = "sqz-qwen3-6-35b-a3b"


def write_json_atomic(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def normalize_response(raw, protocol):
    """Keep raw responses separately; normalize final text/usage for the saved viewer."""
    if protocol == "responses":
        texts = [part.get("text", "") for item in raw.get("output", []) if item.get("type") == "message"
                 for part in item.get("content", []) if part.get("type") == "output_text"]
        usage = raw.get("usage", {})
        return {"id": raw.get("id"), "model": raw.get("model"), "choices": [{
            "message": {"role": "assistant", "content": "".join(texts)},
            "finish_reason": "length" if raw.get("status") == "incomplete" else "stop"}],
            "usage": {**usage, "prompt_tokens": usage.get("input_tokens", 0),
                      "completion_tokens": usage.get("output_tokens", 0)}}
    if protocol == "anthropic":
        usage = raw.get("usage", {})
        return {"id": raw.get("id"), "model": raw.get("model"), "choices": [{
            "message": {"role": "assistant", "content": "".join(p.get("text", "") for p in raw.get("content", []) if p.get("type") == "text")},
            "finish_reason": "length" if raw.get("stop_reason") == "max_tokens" else "stop"}],
            "usage": {**usage, "prompt_tokens": usage.get("input_tokens", 0),
                      "completion_tokens": usage.get("output_tokens", 0)}}
    return raw


def transport_payload(payload, protocol):
    if protocol == "responses":
        inputs = []
        for message in payload["messages"]:
            content = message["content"]
            if isinstance(content, list):
                content = [{"type": "input_text", "text": x["text"]} if x["type"] == "text" else
                           {"type": "input_image", "image_url": x["image_url"]["url"]} for x in content]
            inputs.append({"role": message["role"], "content": content})
        return {"model": payload["model"], "input": inputs, "max_output_tokens": payload["max_tokens"],
                **{k: v for k, v in payload.items() if k not in {"model", "messages", "max_tokens"}}}
    if protocol == "anthropic":
        messages = []
        for message in payload["messages"]:
            if message["role"] == "system":
                continue
            content = message["content"]
            if isinstance(content, list):
                converted = []
                for item in content:
                    if item["type"] == "text":
                        converted.append(item)
                    else:
                        header, data = item["image_url"]["url"].split(",", 1)
                        converted.append({"type": "image", "source": {"type": "base64", "media_type": header[5:].split(";")[0], "data": data}})
                content = converted
            messages.append({**message, "content": content})
        return {**payload, "system": payload["messages"][0]["content"], "messages": messages}
    return payload


def call(conf, case, stage, text, image, tokens, out):
    if conf.get("_abort_event") is not None and conf["_abort_event"].is_set():
        raise RuntimeError("Run stopped after authentication/balance failure")
    tokens = conf.get("note_max_tokens" if stage == "note" else "scene_max_tokens", tokens)
    path = out / "requests" / (case["case_id"] + "_" + stage + ".json")
    content = text if image is None else [{"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": image}}]
    payload = {"model": conf.get("model", MODEL), "messages": [
        {"role": "system", "content": conf.get("system_prompt", "Follow the task and output format precisely. Do not include reasoning.")},
        {"role": "user", "content": content}], "temperature": 0, "max_tokens": tokens,
        "chat_template_kwargs": {"enable_thinking": False}}
    if not conf.get("model", MODEL).startswith("sqz-"):
        payload.pop("chat_template_kwargs")
    payload.update(conf.get("request_overrides", {}))
    payload = {k: v for k, v in payload.items() if v is not None}
    protocol = conf.get("protocol", "chat")
    wire_payload = transport_payload(payload, protocol)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if path.exists():
        row = json.loads(path.read_text())
        assert row["input_sha256"] == digest
        assert row.get("protocol", "chat") == protocol, "Do not reuse results across API protocols"
        if "wire_input_sha256" in row:
            assert row["wire_input_sha256"] == hashlib.sha256(json.dumps(wire_payload, sort_keys=True).encode()).hexdigest()
        last_http = row.get("http_status")
        if last_http is None:
            last_http = next((a["http_status"] for a in reversed(row.get("attempts", [])) if "http_status" in a), None)
        if not conf.get("retry_service_failures") or last_http == 200:
            return row
        archive = out / "failed_request_history"
        archive.mkdir(exist_ok=True)
        archived = archive / (path.stem + "_" + hashlib.sha256(path.read_bytes()).hexdigest()[:12] + ".json")
        if not archived.exists():
            archived.write_bytes(path.read_bytes())
        path.unlink()
    if stage == "note" and conf.get("note_source_run"):
        source = Path(conf["note_source_run"]) / "requests" / path.name
        started = time.monotonic()
        while True:
            if source.exists():
                row = json.loads(source.read_text())
                http = row.get("http_status")
                if http is None:
                    http = next((a["http_status"] for a in reversed(row.get("attempts", [])) if "http_status" in a), None)
                if not conf.get("retry_service_failures") or http == 200:
                    break
            if time.monotonic() - started > 600:
                raise TimeoutError("Shared scene note did not become available")
            time.sleep(1)
        assert row["input_sha256"] == digest, "Shared note prompt/settings differ"
        assert row.get("protocol", "chat") == protocol
        row["reused_from"] = str(source)
        write_json_atomic(path, row)
        return row
    row = {"case_id": case["case_id"], "stage": stage, "input_sha256": digest,
           "image_present": image is not None, "image_sha256": case["image_sha256"] if image else None,
           "messages": [payload["messages"][0], {"role": "user", "content": text}],
           "settings": {k: v for k, v in payload.items() if k != "messages"},
           "protocol": protocol, "wire_input_sha256": hashlib.sha256(json.dumps(wire_payload, sort_keys=True).encode()).hexdigest(),
           "attempts": []}
    for attempt in range(2):
        start = time.monotonic()
        try:
            endpoint = {"chat": "/chat/completions", "responses": "/responses", "anthropic": "/messages"}[protocol]
            headers = {"Authorization": "Bearer " + conf["api_key"]}
            if protocol == "anthropic":
                headers.update({"x-api-key": conf["api_key"], "anthropic-version": "2023-06-01"})
            r = requests.post(conf["base_url"].rstrip("/") + endpoint,
                              headers=headers, json=wire_payload, timeout=(10, conf.get("request_timeout_seconds", 120)))
            raw = r.json()
            row["http_status"] = r.status_code
            row["attempts"].append({"http_status": r.status_code, "response": raw,
                                     "elapsed_seconds": round(time.monotonic() - start, 3)})
            if r.status_code == 200:
                normalized = normalize_response(raw, protocol)
                row.update(http_status=200, response=normalized)
                if protocol != "chat":
                    row["raw_provider_response"] = raw
                row["returned_model"] = raw.get("model")
                expected = conf.get("allowed_returned_models")
                if expected is not None and raw.get("model") not in expected:
                    row.update(model_identity_mismatch=True, content="")
                    break
                m = normalized.get("choices", [{}])[0].get("message", {})
                row["content"] = re.sub(r"^\s*<think>\s*", "", m.get("content") or "", count=1).strip()
                break
            if r.status_code not in {429, 500, 502, 503, 504}:
                break
        except (requests.RequestException, ValueError) as exc:
            row["attempts"].append({"error_type": type(exc).__name__, "elapsed_seconds": round(time.monotonic() - start, 3)})
        if not attempt:
            time.sleep(1)
    if stage != "note":
        try:
            # Only remove a single enclosing JSON Markdown fence; preserve the raw response above.
            s = row.get("content", "")
            if s.startswith("```"):
                s = re.sub(r"^```(?:json)?\s*", "", s)
                s = re.sub(r"\s*```$", "", s)
            obj = json.loads(s)
            if not isinstance(obj, dict) or not isinstance(obj.get("objects"), list):
                raise ValueError("Missing objects list")
            if not all(k in obj for k in ["camera", "lighting"]):
                raise ValueError("Missing scene-level fields")
            for item in obj["objects"]:
                if not all(k in item for k in ["name", "location", "rotation_euler", "size_params", "material"]):
                    raise ValueError("Missing object fields")
                if len(item["location"]) != 3 or not all(isinstance(v, (int, float)) for v in item["location"]):
                    raise ValueError("Invalid location")
            row.update(scene=obj, valid_scene=True)
            (out / "scenes" / (case["case_id"] + "_" + stage + ".json")).write_text(json.dumps(obj, indent=2))
        except (ValueError, TypeError, KeyError) as exc:
            row.update(valid_scene=False, parse_error=str(exc))
    write_json_atomic(path, row)
    if row.get("http_status") in {401, 402, 403}:
        if conf.get("_abort_event") is not None:
            conf["_abort_event"].set()
        raise RuntimeError(f"API authentication/balance failure HTTP {row['http_status']}; stop run and preserve requests")
    return row


def run_case(case, conf, prompt, out):
    raw = (Path(conf.get("data_root", ROOT)) / case["image"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == case["image_sha256"]
    image = "data:image/png;base64," + base64.b64encode(raw).decode()
    note_prompt = ("Observe this entire scene. Write a detailed scene note that will be the only visual "
                   "record available to a later reconstruction step. Describe all clearly visible geometric "
                   "objects, their colors, shapes, sizes, materials, and placement relative to the viewer and "
                   "one another. Be precise about left/right, foreground/background, overlap, and relative "
                   "spacing. Distinguish repeated objects. Do not invent hidden details. You may use numbered "
                   "object IDs. Use at most 400 words, without reasoning. Output only the scene note.")
    note_prompt = conf.get("note_prompt", note_prompt)
    note = call(conf, case, "note", note_prompt, image, 1024, out)
    results = {}
    for stage, with_image, with_note in [("G3_image", True, False), ("G2_note", False, True),
                                         ("G4_image_note", True, True)]:
        if with_note and not note.get("content"):
            results[stage] = {"valid_scene": False, "reason": "missing_note"}
            continue
        text = prompt
        if with_note:
            text += "\n\nScene note from an earlier observation:\n" + note["content"]
        text += ("\n\nUse only the scene evidence attached to this request. "
                 "If no photograph is attached, reconstruct from the scene note. "
                 "Output the complete scene JSON and no other text.")
        row = call(conf, case, stage, text, image if with_image else None, 6144, out)
        results[stage] = {"http_status": row.get("http_status"), "valid_scene": row.get("valid_scene", False),
                          "predicted_objects": len(row.get("scene", {}).get("objects", [])),
                          "parse_error": row.get("parse_error"),
                          "truncated": any(c.get("finish_reason") == "length" for c in row.get("response", {}).get("choices", []))}
        print(json.dumps({"case": case["case_id"], "stage": stage, **results[stage]}), flush=True)
    return {**case, "note": note.get("content", ""), "arms": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--data-root", type=Path, default=ROOT)
    ap.add_argument("--retry-service-failures", action="store_true")
    args = ap.parse_args()
    conf = json.loads(args.config.read_text())
    conf["model"] = args.model
    conf["retry_service_failures"] = args.retry_service_failures
    conf["_abort_event"] = threading.Event()
    conf["data_root"] = str(args.data_root.resolve())
    manifest = json.loads((args.data_root / "manifest.json").read_text())
    prompt = (args.data_root / "sources/prompts_vlm_estimate_params.txt").read_text()
    prompt = prompt.replace("provided image", "available scene evidence").replace("based on the image analysis", "based on the available scene evidence")
    if conf.get("scene_prompt_append"):
        prompt += "\n\n" + conf["scene_prompt_append"]
    out = args.output or ROOT / "runs/sqz_qwen36_35b_development_20261108"
    if args.model != MODEL and args.output is None:
        ap.error("An explicit --output is required for a new model to preserve existing results")
    for name in ["requests", "scenes", "renders"]:
        (out / name).mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(run_case, c, conf, prompt, out) for c in manifest["cases"]]):
            results.append(f.result())
            report = {"scope": manifest.get("scope", "Scene reconstruction evaluation"),
                      "data_root": str(args.data_root.resolve()),
                      "manifest_sha256": hashlib.sha256((args.data_root / "manifest.json").read_bytes()).hexdigest(),
                      "model": args.model, "completed": len(results), "expected": len(manifest["cases"]),
                      "run_id": conf.get("run_id", args.model), "label": conf.get("label", args.model),
                      "request_overrides": conf.get("request_overrides", {}),
                      "note_max_tokens": conf.get("note_max_tokens", 1024),
                      "scene_max_tokens": conf.get("scene_max_tokens", 6144),
                      "description_budget_words": conf.get("description_budget_words", 400),
                      "prompt_variant": conf.get("prompt_variant", "original"),
                      "note_source_run": conf.get("note_source_run"),
                      "results": sorted(results, key=lambda r: (r["n_objects"], r["case_id"]))}
            temporary = out / "results.json.tmp"
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            temporary.replace(out / "results.json")


if __name__ == "__main__":
    main()
