"""Append-only completion of the three unfinished six-scene API pilot runs.

Original observations stay untouched. Reused successes and higher-budget follow-up
attempts are explicitly distinguished; the resulting runs are conditional repair
views, not new independent, budget-matched model evaluations.
"""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import requests

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
DATA = HERE / "ir3d_pilot"
OUT = DATA / "completion_20261110"
ARMS = ["G3_image", "G2_note", "G4_image_note"]
NOTE = ("Observe this entire scene. Write a detailed scene note that will be the only visual "
        "record available to a later reconstruction step. Describe all clearly visible geometric "
        "objects, their colors, shapes, sizes, materials, and placement relative to the viewer and "
        "one another. Be precise about left/right, foreground/background, overlap, and relative "
        "spacing. Distinguish repeated objects. Do not invent hidden details. You may use numbered "
        "object IDs. Use at most 400 words, without reasoning. Output only the scene note.")
PROFILES = [
    dict(name="qwen", model="sqz-qwen3-6-27b", source="sqz_qwen36_27b_development_20261108",
         config=".runtime/sqz_model_probe/api_config.json", credential=None,
         label="Qwen 27B · 缺项补跑（部分增预算）", allowed=["Qwen3.6-27B", "sqz-qwen3-6-27b"]),
    dict(name="glm", model="glm-5.3-flash", source="beeapi_glm53_flash_development_20261108",
         config=".runtime/ir3d_multimodel/glm53_flash_config.json", credential="BEEAPI_GLM_KEY",
         label="GLM Flash · 缺项补跑（部分增预算）", allowed=["glm-5.3-flash", "glm-5-3-flash"]),
    dict(name="deepseek", model="deepseek-v4.1-flash", source="beeapi_deepseek_v41_flash_development_20261108",
         config=".runtime/ir3d_multimodel/deepseek-v4_1-flash_config.json", credential="BEEAPI_DEEPSEEK_KEY",
         label="DeepSeek Flash · 缺项补跑（部分增预算）", allowed=["deepseek-v4.1-flash"]),
]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def env_values():
    result = dict(os.environ)
    for line in (WORK / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip().strip("\"").strip("'")
    return result


def parse_scene(row, run):
    if row["stage"] == "note":
        return
    try:
        text = row.get("content", "")
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        scene = json.loads(text)
        if not isinstance(scene, dict) or not isinstance(scene.get("objects"), list):
            raise ValueError("Missing objects list")
        if not all(k in scene for k in ["camera", "lighting"]):
            raise ValueError("Missing scene-level fields")
        for obj in scene["objects"]:
            if not all(k in obj for k in ["name", "location", "rotation_euler", "size_params", "material"]):
                raise ValueError("Missing object fields")
            if len(obj["location"]) != 3 or not all(isinstance(v, (int, float)) for v in obj["location"]):
                raise ValueError("Invalid location")
        row.update(scene=scene, valid_scene=True)
        write(run / "scenes" / (row["case_id"] + "_" + row["stage"] + ".json"), scene)
    except (ValueError, TypeError, KeyError) as exc:
        row.update(valid_scene=False, parse_error=str(exc))


def call(profile, config, case, stage, text, image, run, abort):
    path = run / "requests" / (case["case_id"] + "_" + stage + ".json")
    if path.exists():
        return json.loads(path.read_text())
    old = DATA / "runs" / profile["source"] / "requests" / path.name
    if old.exists() and profile.get("reuse_original", True):
        original = json.loads(old.read_text())
        if (stage == "note" and original.get("content", "").strip()) or (stage != "note" and original.get("valid_scene")):
            # Existing dependent outputs are only valid with their original note.
            note = run / "requests" / (case["case_id"] + "_note.json")
            note_reused = stage == "note" or json.loads(note.read_text()).get("completion_provenance", {}).get("reused_original", False)
            if stage == "G3_image" or note_reused:
                original["completion_provenance"] = dict(reused_original=True, source=str(old.relative_to(WORK)), sha256=sha(old))
                parse_scene(original, run)
                write(path, original)
                return original
    if abort.is_set():
        raise RuntimeError("Provider stopped after authentication or balance failure")
    budget = 8192 if stage == "note" else 16384
    content = text if image is None else [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": image}}]
    payload = dict(model=profile["model"], messages=[
        {"role": "system", "content": "Follow the task and output format precisely. Do not include reasoning."},
        {"role": "user", "content": content}], temperature=0, max_tokens=budget)
    if profile["name"] == "qwen":
        template = config.get("qwen_template_kwargs", {"enable_thinking": False})
        if template is not None:
            payload["chat_template_kwargs"] = template
        payload.update(config.get("request_overrides", {}))
    else:
        payload.update(config.get("request_overrides", {}))
        payload.update(stream=True, stream_options={"include_usage": True})
    row = dict(case_id=case["case_id"], stage=stage,
               image_present=image is not None, image_sha256=case["image_sha256"] if image else None,
               input_sha256=hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
               messages=[payload["messages"][0], {"role": "user", "content": text}],
               settings={k: v for k, v in payload.items() if k != "messages"},
               protocol="chat", attempts=[], content="", completion_provenance=dict(
                   reused_original=False, original_request=str(old.relative_to(WORK)) if old.exists() else None,
                   original_request_sha256=sha(old) if old.exists() else None,
                   changes=["note max_tokens 1024 -> 8192; scene 6144 -> 16384", "SSE transport for BeeAPI"],
                   quality_resampling=False), started_utc=stamp())
    # Only HTTP/network failures may retry. Empty outputs, reasoning-only outputs,
    # invalid JSON, wrong scenes, and exhausted budgets are terminal observations.
    for attempt in range(2):
        started = time.monotonic()
        substantive_stream_output = False
        try:
            with requests.post(config["base_url"].rstrip("/") + "/chat/completions",
                               headers={"Authorization": "Bearer " + config["api_key"]}, json=payload,
                               stream=payload.get("stream", False), timeout=(10, 180)) as response:
                row["http_status"] = response.status_code
                row["response_content_type"] = response.headers.get("Content-Type", "")
                if response.status_code != 200:
                    # Persist provider diagnostics locally; never print response bodies.
                    error = response.text
                    row["attempts"].append(dict(http_status=response.status_code, response_text=error,
                                                 elapsed_seconds=round(time.monotonic()-started, 3)))
                    if response.status_code in [401, 402, 403]:
                        abort.set()
                    if response.status_code in [429, 500, 502, 503, 504] and attempt == 0:
                        time.sleep(2)
                        continue
                    break
                if payload.get("stream") and "application/json" not in row["response_content_type"].lower():
                    raw_path = run / "raw_streams" / f"{case['case_id']}_{stage}_{attempt}.jsonl"
                    raw_path.parent.mkdir(exist_ok=True)
                    if raw_path.exists():
                        raw_path = raw_path.with_name(raw_path.stem+f"_{time.time_ns()}"+raw_path.suffix)
                    row.setdefault("raw_stream_attempt_files", []).append(str(raw_path.relative_to(run)))
                    pieces, reasoning, models = [], [], []
                    usage, finish, request_id = None, None, None
                    with raw_path.open("w") as stream:
                        for line in response.iter_lines():
                            if time.monotonic()-started > config.get("total_timeout_seconds", 420):
                                raise TimeoutError("SSE total duration exceeded configured bound")
                            if not line or not line.startswith(b"data:"):
                                continue
                            body = line[5:].strip()
                            if body == b"[DONE]":
                                break
                            chunk = json.loads(body)
                            stream.write(json.dumps(chunk, ensure_ascii=False)+"\n")
                            stream.flush()
                            if chunk.get("error"):
                                row["stream_error"] = chunk["error"]
                                raise requests.exceptions.ChunkedEncodingError("Provider SSE error event")
                            request_id = chunk.get("id", request_id)
                            if chunk.get("model") and chunk["model"] not in models:
                                models.append(chunk["model"])
                            usage = chunk.get("usage") or usage
                            for choice in chunk.get("choices", []):
                                delta = choice.get("delta", {})
                                if isinstance(delta.get("content"), str):
                                    pieces.append(delta["content"])
                                    substantive_stream_output |= bool(delta["content"].strip())
                                if isinstance(delta.get("reasoning_content"), str):
                                    reasoning.append(delta["reasoning_content"])
                                    substantive_stream_output |= bool(delta["reasoning_content"].strip())
                                finish = choice.get("finish_reason") or finish
                    raw = dict(id=request_id, model=models[-1] if models else None, usage=usage,
                               choices=[dict(index=0, message=dict(role="assistant", content="".join(pieces),
                                            reasoning_content="".join(reasoning)), finish_reason=finish)])
                    row["raw_stream_file"] = str(raw_path.relative_to(run))
                    row["raw_stream_sha256"] = sha(raw_path)
                    row["returned_models"] = models
                else:
                    raw = response.json()
                    if payload.get("stream"):
                        row["stream_requested_but_json_received"] = True
                row["attempts"].append(dict(http_status=200, elapsed_seconds=round(time.monotonic()-started, 3)))
                row["response"] = raw
                row["returned_model"] = raw.get("model")
                row["model_identity_verified"] = raw.get("model") in profile["allowed"]
                if raw.get("model") and not row["model_identity_verified"]:
                    row["model_identity_mismatch"] = True
                    break
                choices = raw.get("choices") or [{}]
                row["content"] = re.sub(r"^\s*<think>\s*", "", choices[0].get("message", {}).get("content") or "", count=1).strip()
                if config.get("allow_reasoning_fallback") and not row["content"]:
                    # Explicit alternative interface, never enabled in original or
                    # final-only follow-ups. Use the entire channel, no JSON search.
                    reasoning = choices[0].get("message", {}).get("reasoning_content") or ""
                    row["content"] = reasoning.strip()
                    row["output_channel"] = "reasoning_content_fallback" if row["content"] else "empty"
                row["usage_reaches_requested_budget"] = bool(raw.get("usage") and (raw["usage"].get("completion_tokens") or 0) >= budget)
                break
        except (requests.RequestException, ValueError, TimeoutError) as exc:
            row["attempts"].append(dict(error_type=type(exc).__name__, elapsed_seconds=round(time.monotonic()-started, 3)))
            # Once any streamed output is received, do not regenerate the answer.
            if substantive_stream_output:
                row["partial_stream_retained"] = True
                break
            if attempt == 0:
                time.sleep(2)
    row["finished_utc"] = stamp()
    parse_scene(row, run)
    write(path, row)
    print(json.dumps(dict(model=profile["name"], case=case["case_id"], stage=stage,
                          http=row.get("http_status"), chars=len(row.get("content", "")), valid=row.get("valid_scene"),
                          budget_hit=row.get("usage_reaches_requested_budget", False))), flush=True)
    return row


def one_case(profile, config, case, run, abort, prompt):
    image_bytes = (DATA / case["image"]).read_bytes()
    assert hashlib.sha256(image_bytes).hexdigest() == case["image_sha256"]
    image = "data:image/png;base64,"+base64.b64encode(image_bytes).decode()
    note = call(profile, config, case, "note", NOTE, image, run, abort)
    arms = {}
    for stage in ARMS:
        if stage != "G3_image" and not note.get("content"):
            arms[stage] = dict(valid_scene=False, reason="missing_note")
            continue
        text = prompt
        if stage != "G3_image":
            text += "\n\nScene note from an earlier observation:\n"+note["content"]
        text += ("\n\nUse only the scene evidence attached to this request. "
                 "If no photograph is attached, reconstruct from the scene note. "
                 "Output the complete scene JSON and no other text.")
        result = call(profile, config, case, stage, text, image if stage != "G2_note" else None, run, abort)
        arms[stage] = dict(http_status=result.get("http_status"), valid_scene=result.get("valid_scene", False),
                           predicted_objects=len(result.get("scene", {}).get("objects", [])),
                           reused_original=result.get("completion_provenance", {}).get("reused_original", False),
                           parse_error=result.get("parse_error"))
    return dict(**case, note=note.get("content", ""), arms=arms)


def run_profile(profile, manifest, values):
    config = json.loads((WORK / profile["config"]).read_text())
    config.update(profile.get("config_overrides", {}))
    if profile["credential"]:
        config["api_key"] = values[profile["credential"]]
    run_id = profile.get("run_id", profile["model"]+"-completion-20261110")
    run = DATA / "runs" / profile.get("output_name", profile["source"].replace("_20261108", "")+"_completion_20261110")
    for directory in ["requests", "scenes", "renders"]:
        (run / directory).mkdir(parents=True, exist_ok=True)
    prompt = (DATA / "sources/prompts_vlm_estimate_params.txt").read_text()
    prompt = prompt.replace("provided image", "available scene evidence").replace("based on the image analysis", "based on the available scene evidence")
    report = dict(scope=profile.get("scope", "Conditional completion of six-scene development pilot; originals retained; mixed old/new budgets, not an independent matched evaluation"),
                  model=profile["model"], run_id=run_id, label=profile["label"], completed=0, expected=6,
                  description_budget_words=400, note_max_tokens=8192, scene_max_tokens=16384,
                  completion_protocol=str((OUT/"protocol.json").relative_to(DATA)),
                  completion_kind=profile.get("completion_kind", "missing_only"),
                  template_override=config.get("qwen_template_kwargs"),
                  budget_note="Per-request settings authoritative: successful originals reused at 1024/6144; missing or failed requests have one follow-up at 8192/16384.",
                  results=[])
    write(run / "results.json", report)
    write(run / "COMPLETION_PROTOCOL.json", json.loads((OUT/"protocol.json").read_text()))
    abort = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(one_case, profile, config, case, run, abort, prompt):case for case in manifest["cases"]}
        for future in as_completed(futures):
            try:
                report["results"].append(future.result())
            except Exception as exc:
                case = futures[future]
                report.setdefault("errors", []).append(dict(case_id=case["case_id"], error_type=type(exc).__name__))
            report["completed"] = len(report["results"])
            report["results"].sort(key=lambda r:(r["n_objects"], r["case_id"]))
            write(run / "results.json", report)
    return dict(name=profile["name"], run=str(run), completed=report["completed"], errors=report.get("errors", []),
                valid_by_arm={arm:sum(r["arms"].get(arm, {}).get("valid_scene", False) for r in report["results"]) for arm in ARMS})


def refresh(run_paths):
    blender = WORK / ".runtime/ir3d_blender/mount/Blender.app/Contents/MacOS/Blender"
    commands = [[sys.executable, HERE / "render_ir3d_batch.py", "--blender", blender, "--run", run] for run in run_paths]
    for command in commands:
        subprocess.run([str(x) for x in command], cwd=WORK, check=True)
    score = DATA / "spatial_scoring_v1_20261108"
    for command in [
        [blender,"-b","--python",HERE/"export_ir3d_scoring_geometry.py","--",score/"geometry_cache.json",DATA],
        [sys.executable,HERE/"score_ir3d_results.py","--data-root",DATA],
        [sys.executable,HERE/"build_ir3d_dashboard.py"]]:
        subprocess.run([str(x) for x in command], cwd=WORK, check=True)


def main():
    OUT.mkdir(exist_ok=True)
    lock = OUT/"RUN.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    import fcntl
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((DATA/"manifest.json").read_text())
    assert len(manifest["cases"]) == 6
    protocol = dict(version="pilot-completion-20261110-v1", created_utc=stamp(),
                    data_manifest_sha256=sha(DATA/"manifest.json"), samples=6,
                    scope="Only the three unfinished original six-scene runs. No N40 expansion.",
                    profiles=[{k:v for k,v in profile.items() if k not in ["config", "credential"]} for profile in PROFILES],
                    original_note_max_tokens=1024, original_scene_max_tokens=6144,
                    followup_note_max_tokens=8192, followup_scene_max_tokens=16384,
                    reuse="Reuse successful original notes and scene outputs, preserving source hashes. No new decode of a previously valid scene.",
                    stopping="One generated follow-up per missing/failed request. No retry for empty, invalid, truncated, or inaccurate generated content. At most one transport/HTTP retry before any output.",
                    reporting="Keep original runs visible and unchanged. Separate completion rows reuse successes, so valid-only means are selected and mixed-budget; not model rankings.",
                    prompts="Original note and scene prompts unchanged; no target GT or counts sent.")
    if (OUT/"protocol.json").exists():
        protocol = json.loads((OUT/"protocol.json").read_text())
    else:
        write(OUT/"protocol.json", protocol)
    sources = {str(f.relative_to(WORK)):sha(f) for p in PROFILES for f in (DATA/"runs"/p["source"]).rglob("*") if f.is_file()}
    write(OUT/"ORIGINAL_SHA256.json", sources)
    write(OUT/"STATUS.json", dict(status="running", pid=os.getpid(), started_utc=stamp(), results=[]))
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(run_profile,p,manifest,env_values()) for p in PROFILES]):
            results.append(future.result())
            write(OUT/"STATUS.json", dict(status="running", pid=os.getpid(), results=results, updated_utc=stamp()))
    assert all(sha(WORK/f)==h for f,h in sources.items()), "Original files changed"
    write(OUT/"STATUS.json", dict(status="scoring_and_rendering", results=results, original_files_unchanged=True))
    refresh([r["run"] for r in results])
    write(OUT/"STATUS.json", dict(status="complete_attempts_scored", results=results,
                                 original_files_unchanged=True, finished_utc=stamp(),
                                 caveat="Completion attempts may still be invalid; do not interpret completion as all successful scenes."))


if __name__ == "__main__":
    main()
