#!/usr/bin/env python3
"""Versioned top-up generation for incomplete recurrent720 slots.

The original run stays immutable. Replacement candidates are written under:

    <run>/topup_20260911/results/<model>/<episode_id>/

Each top-up slot records the source path/status and the dynamic max-length
policy used to avoid the earlier hand cap on output length.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback
from typing import Any
import urllib.request


TOPUP_ID = "topup_20260911"
TERMINAL = {
    "complete",
    "generation_error",
    "incomplete_generation",
    "initialization_failed",
    "output_dead_loop",
}
MAIN_TARGETS = {
    "qwen3.8-27b": [False],
    "huginn-3.5b": [None],
    "ouro-1.4b": [None],
    "ouro-2.6b-thinking": [True],
}
REFERENCE_TARGETS = [
    "mimo-7b",
    "nemotron-nano-9b",
    "phi4-mini-reasoning",
]
REFERENCE_TEMPLATE = "qwen3-4b-thinking"
REFERENCE_MODEL_PATHS = {
    "mimo-7b": [
        "/workspace/hf_cache/hub/models--XiaomiMiMo--MiMo-7B-RL-0530",
        "/mnt/user-ssd/anonymous/models/MiMo-7B-RL-0530",
    ],
    "nemotron-nano-9b": [
        "/workspace/hf_cache/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2",
        "/mnt/user-ssd/anonymous/models/NVIDIA-Nemotron-Nano-9B-v2",
    ],
    "phi4-mini-reasoning": [
        "/workspace/hf_cache/hub/models--microsoft--Phi-4-mini-reasoning",
        "/mnt/user-ssd/anonymous/models/Phi-4-mini-reasoning",
    ],
}
VLLM_SETTINGS = {
    "ouro-2.6b-thinking": {
        "server_max_model_len": 65536,
        "gpu_memory_utilization": 0.92,
        "runtime": ".runtime/vllm0112/bin/python",
        "worker_runtime": ".runtime/ouro/bin/python",
        "extra_server_args": [],
        "hf_overrides": {"total_ut_steps": 4, "early_exit_threshold": 1.0},
    },
    "ouro-1.4b": {
        "server_max_model_len": 65536,
        "gpu_memory_utilization": 0.90,
        "runtime": ".runtime/vllm0112/bin/python",
        "worker_runtime": ".runtime/ouro/bin/python",
        "extra_server_args": [],
        "hf_overrides": {"total_ut_steps": 4, "early_exit_threshold": 1.0},
    },
    "mimo-7b": {
        "server_max_model_len": 65536,
        "gpu_memory_utilization": 0.85,
        "runtime": ".runtime/vllm0112/bin/python",
        "worker_runtime": ".runtime/ouro/bin/python",
        "extra_server_args": [],
        "hf_overrides": None,
    },
    "nemotron-nano-9b": {
        "server_max_model_len": 131072,
        "gpu_memory_utilization": 0.85,
        "runtime": ".runtime/vllm0112/bin/python",
        "worker_runtime": ".runtime/ouro/bin/python",
        "extra_server_args": [],
        "hf_overrides": None,
    },
    "phi4-mini-reasoning": {
        "server_max_model_len": 131072,
        "gpu_memory_utilization": 0.85,
        "runtime": ".runtime/vllm0112/bin/python",
        "worker_runtime": ".runtime/ouro/bin/python",
        "extra_server_args": [],
        "hf_overrides": None,
    },
}
NATIVE_SETTINGS = {
    "qwen3.8-27b": {"runtime": ".runtime/qwen38/bin/python"},
    "huginn-3.5b": {"runtime": ".runtime/recurrent/bin/python"},
}


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def repo_from_run(root: Path) -> Path:
    return root.resolve().parents[1]


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def complete_turn_dict(turn: dict[str, Any]) -> bool:
    raw = turn.get("raw_payload") or {}
    return (
        raw.get("finish_reason") == "stop"
        and raw.get("reasoning_complete", True)
        and bool((turn.get("content") or "").strip())
    )


def as_turn(data: dict[str, Any]):
    from src.runner import Turn

    return Turn(
        role=data["role"],
        content=data.get("content") or "",
        thinking=data.get("thinking"),
        thinking_signature=data.get("thinking_signature"),
        raw_payload=data.get("raw_payload"),
        timestamp=data.get("timestamp", 0.0),
        token_usage=data.get("token_usage") or {},
    )


def turn_dict(turn: Any) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(turn)


def main_episode_id(model: str, unit: dict[str, Any], branch: dict[str, Any], replay: Any) -> str:
    arm = "na" if replay is None else str(int(bool(replay)))
    return f"{model}_{unit['id']}_{branch['name']}_replay{arm}"


def ref_slot(meta: dict[str, Any]) -> tuple[Any, ...]:
    episode_id = meta["episode_id"]
    match = re.search(r"_r(\d+)_", episode_id)
    if not match:
        raise ValueError(f"Cannot recover repetition from {episode_id}")
    order = meta.get("query_order") or meta.get("branch")
    return (
        meta["dimension"],
        meta["n_objects"],
        meta["language"],
        meta["initial_condition"],
        order,
        int(match.group(1)),
    )


def ref_unit_key_from_slot(slot: tuple[Any, ...]) -> str:
    dim, n, lang, condition, _order, rep = slot
    return f"{dim}d_n{n}_{lang}_{condition}_r{rep}"


def ref_source_dir(repo: Path, model: str) -> Path:
    archived = repo / "archive" / "legacy_20260907" / f"results_720_{model}" / model
    if archived.exists():
        return archived
    return repo / f"results_720_{model}" / model


def infer_reference_status(meta: dict[str, Any], turns: list[dict[str, Any]]) -> str:
    if meta["branch"] == "reveal":
        expected_queries = 1
    else:
        batch_size = math.ceil(len(meta["queries"]) / 4)
        expected_queries = math.ceil(len(meta["queries"]) / batch_size)
    assistant_turns = [t for t in turns if t.get("role") == "assistant"]
    if len(assistant_turns) != 1 + expected_queries:
        return "incomplete_generation"
    if all(complete_turn_dict(t) for t in assistant_turns):
        return "complete"
    return "incomplete_generation"


def reference_model_path(model: str) -> str | None:
    for item in REFERENCE_MODEL_PATHS[model]:
        path = Path(item)
        if (path / "config.json").is_file():
            return str(path)
        snapshots = path / "snapshots"
        if snapshots.is_dir():
            choices = sorted(p for p in snapshots.iterdir() if (p / "config.json").is_file())
            if choices:
                return str(choices[-1])
    return None


def main_tasks(root: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for model, arms in MAIN_TARGETS.items():
        for unit in manifest["units"]:
            for replay in arms:
                for branch in unit["branches"]:
                    eid = main_episode_id(model, unit, branch, replay)
                    source = root / "results" / model / eid
                    status = read_json(source / "status.json", {}).get("status", "missing")
                    if status == "complete":
                        continue
                    tasks.append(
                        {
                            "kind": "main",
                            "model": model,
                            "episode_id": eid,
                            "unit_id": unit["id"],
                            "unit_index": unit["index"],
                            "branch_name": branch["name"],
                            "replay": replay,
                            "source_status": status,
                            "source_dir": str(source),
                        }
                    )
    return tasks


def reference_tasks(root: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    repo = repo_from_run(root)
    template_dir = ref_source_dir(repo, REFERENCE_TEMPLATE)
    template: dict[tuple[Any, ...], tuple[dict[str, Any], Path]] = {}
    for meta_path in template_dir.glob("*/meta.json"):
        meta = read_json(meta_path)
        template[ref_slot(meta)] = (meta, meta_path.parent)
    if len(template) != 720:
        raise RuntimeError(f"Reference template has {len(template)} slots, expected 720")

    tasks: list[dict[str, Any]] = []
    for model in REFERENCE_TARGETS:
        source_dir = ref_source_dir(repo, model)
        existing: dict[tuple[Any, ...], tuple[dict[str, Any], Path, str]] = {}
        s0_candidates: dict[str, Counter[str]] = defaultdict(Counter)
        s0_by_hash: dict[tuple[str, str], dict[str, Any]] = {}
        if source_dir.exists():
            for meta_path in source_dir.glob("*/meta.json"):
                meta = read_json(meta_path)
                turns = read_json(meta_path.parent / "turns.json", [])
                status = infer_reference_status(meta, turns)
                slot = ref_slot(meta)
                existing[slot] = (meta, meta_path.parent, status)
                if len(turns) >= 2 and complete_turn_dict(turns[1]):
                    key = ref_unit_key_from_slot(slot)
                    h = digest(turns[1])
                    s0_candidates[key][h] += 1
                    s0_by_hash[(key, h)] = turns[1]
        model_path = reference_model_path(model)
        for slot, (template_meta, _template_path) in sorted(template.items()):
            found = existing.get(slot)
            if found:
                meta, folder, status = found
                if status == "complete":
                    continue
                episode_id = meta["episode_id"]
                source_path = folder
            else:
                meta = dict(template_meta)
                order = slot[4]
                episode_id = (
                    f"{model}_not_collected_{slot[0]}d_n{slot[1]}_{slot[2]}_"
                    f"{slot[3]}_{order}_r{slot[5]}"
                )
                meta["episode_id"] = episode_id
                meta["model_id"] = model
                meta["prompt_format"] = {
                    "mimo-7b": "mimo",
                    "nemotron-nano-9b": "nemotron",
                    "phi4-mini-reasoning": "phi4",
                }[model]
                meta["seed"] = None
                meta["replay_thinking"] = True
                status = "not_collected"
                source_path = source_dir / episode_id
            unit_key = ref_unit_key_from_slot(slot)
            majority_s0_hash = None
            if s0_candidates[unit_key]:
                majority_s0_hash = s0_candidates[unit_key].most_common(1)[0][0]
            tasks.append(
                {
                    "kind": "reference",
                    "model": model,
                    "episode_id": episode_id,
                    "slot": list(slot),
                    "unit_id": unit_key,
                    "branch_name": meta.get("query_order") or meta["branch"],
                    "replay": True,
                    "source_status": status,
                    "source_dir": str(source_path),
                    "model_path": model_path,
                    "blocked_reason": None if model_path else "missing_reference_model_path",
                    "majority_s0_hash": majority_s0_hash,
                }
            )
    return tasks


def build_plan(args: argparse.Namespace) -> None:
    root = args.run.resolve()
    manifest = read_json(root / "manifest.json")
    tasks = main_tasks(root, manifest)
    if args.include_references:
        tasks.extend(reference_tasks(root, manifest))
    plan = {
        "topup_id": TOPUP_ID,
        "created_at": time.time(),
        "run": str(root),
        "policy": {
            "source_results_immutable": True,
            "max_length": "per call, max_new_tokens = context_limit - prompt_tokens",
            "manual_small_cap": False,
            "dead_loop_terminal_status": "output_dead_loop",
            "dead_loop_reason_text": "输出死循环",
        },
        "targets": {
            "main": MAIN_TARGETS,
            "reference": REFERENCE_TARGETS if args.include_references else [],
        },
        "tasks": tasks,
        "counts": {
            "by_model": Counter(t["model"] for t in tasks),
            "by_kind": Counter(t["kind"] for t in tasks),
            "blocked": Counter(t["model"] for t in tasks if t.get("blocked_reason")),
        },
    }
    topup = root / TOPUP_ID
    atomic_json(topup / "plan.json", plan)
    print(json.dumps(plan["counts"], ensure_ascii=False, indent=2))


def load_task(root: Path, plan: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    repo = repo_from_run(root)
    if task["kind"] == "main":
        manifest = read_json(root / "manifest.json")
        unit = manifest["units"][task["unit_index"]]
        branch = next(b for b in unit["branches"] if b["name"] == task["branch_name"])
        return {"unit": unit, "branch": branch, "meta": None, "template_meta": None}

    folder = Path(task["source_dir"])
    meta = read_json(folder / "meta.json")
    turns = read_json(folder / "turns.json", [])
    if meta is None:
        template_dir = ref_source_dir(repo, REFERENCE_TEMPLATE)
        slot = tuple(task["slot"])
        for meta_path in template_dir.glob("*/meta.json"):
            candidate = read_json(meta_path)
            if ref_slot(candidate) == slot:
                meta = dict(candidate)
                meta["episode_id"] = task["episode_id"]
                meta["model_id"] = task["model"]
                meta["prompt_format"] = {
                    "mimo-7b": "mimo",
                    "nemotron-nano-9b": "nemotron",
                    "phi4-mini-reasoning": "phi4",
                }[task["model"]]
                meta["seed"] = None
                meta["replay_thinking"] = True
                break
    if meta is None:
        raise RuntimeError(f"Cannot reconstruct reference meta for {task['episode_id']}")
    return {"meta": meta, "turns": turns}


def branch_prompts_from_meta(meta: dict[str, Any]) -> list[str]:
    from src.prompts import batched_pairwise_prompt, reveal_prompt

    if meta["branch"] == "reveal":
        return [reveal_prompt(meta["dimension"], meta["language"])]
    queries = meta["queries"]
    batch_size = math.ceil(len(queries) / 4)
    prompts = []
    for i in range(0, len(queries), batch_size):
        batch = queries[i : i + batch_size]
        prompts.append(
            batched_pairwise_prompt(
                [(q["query_id"], q["object_a"], q["object_b"]) for q in batch],
                meta["dimension"],
                meta["language"],
            )
        )
    return prompts


def make_meta(
    root: Path,
    manifest: dict[str, Any],
    spec: Any,
    task: dict[str, Any],
    loaded: dict[str, Any],
    s0_sha256: str,
    context_limit: int | None,
) -> dict[str, Any]:
    if task["kind"] == "main":
        unit, branch = loaded["unit"], loaded["branch"]
        meta = {k: unit[k] for k in ["dimension", "n_objects", "language", "initial_condition", "objects", "scenario", "rep"]}
        meta.update(
            episode_id=task["episode_id"],
            model_id=task["model"],
            provider="local",
            temperature=spec.temperature,
            seed=spec.seed,
            branch=branch["branch"],
            query_order=branch["query_order"],
            queries=branch["queries"],
            replay_thinking=task["replay"],
            replay_ablation_applicable=spec.supports_text_replay,
            architecture_group=spec.architecture_group,
            reasoning_channel=spec.reasoning_channel,
            model_revision=spec.model_revision,
            backend=args_backend_name(),
            recurrent_steps=spec.recurrent_steps,
            max_tokens=context_limit,
            max_tokens_policy="dynamic_context_limit_minus_prompt_tokens",
            reasoning_effort=spec.reasoning_effort,
            unit_id=unit["id"],
            s0_sha256=s0_sha256,
            configuration_sha256=manifest["configuration_sha256"],
            expected_query_turns=len(branch["prompts"]),
            latent_state_replayed=False,
        )
    else:
        source_meta = loaded["meta"]
        meta = {
            k: source_meta.get(k)
            for k in [
                "dimension",
                "n_objects",
                "language",
                "initial_condition",
                "objects",
                "scenario",
                "branch",
                "query_order",
                "queries",
            ]
        }
        meta.update(
            episode_id=task["episode_id"],
            model_id=task["model"],
            provider="local",
            temperature=0,
            seed=None,
            thinking_budget=None,
            replay_thinking=True,
            prompt_format=spec.prompt_format,
            architecture_group=spec.architecture_group,
            reasoning_channel="text",
            backend="vllm",
            model_path=spec.model_path,
            max_tokens=context_limit,
            max_tokens_policy="dynamic_context_limit_minus_prompt_tokens",
            unit_id=task["unit_id"],
            s0_sha256=s0_sha256,
            expected_query_turns=1 if source_meta["branch"] == "reveal" else len(branch_prompts_from_meta(source_meta)),
            latent_state_replayed=False,
        )
        match = re.search(r"_r(\d+)_", task["episode_id"])
        if match:
            meta["rep"] = int(match.group(1))
    meta.update(
        topup_id=TOPUP_ID,
        replacement_candidate=True,
        source_status=task["source_status"],
        source_dir=task["source_dir"],
        original_run=str(root),
        generation_policy="greedy, seed preserved from original spec when present",
        dead_loop_policy="stop and record output_dead_loop/输出死循环 only for severe repeated-token loops",
    )
    return meta


_CURRENT_BACKEND = "unknown"


def args_backend_name() -> str:
    return _CURRENT_BACKEND


def expected_prompts(task: dict[str, Any], loaded: dict[str, Any]) -> tuple[str, str, list[str], list[dict[str, Any]]]:
    from src.prompts import initialization_prompt, system_prompt

    if task["kind"] == "main":
        unit, branch = loaded["unit"], loaded["branch"]
        return unit["system"], unit["initial_prompt"], list(branch["prompts"]), branch["queries"]

    meta = loaded["meta"]
    system = system_prompt(meta["language"])
    init = initialization_prompt(
        meta["objects"], meta["dimension"], meta["initial_condition"], meta["language"]
    )
    return system, init, branch_prompts_from_meta(meta), meta.get("queries") or []


def find_existing_s0(root: Path, task: dict[str, Any], loaded: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    repo = repo_from_run(root)
    if task["kind"] == "main":
        init_path = root / "initializations" / task["model"] / (task["unit_id"] + ".json")
        init = read_json(init_path)
        if init and init.get("status") == "complete" and complete_turn_dict(init.get("turn") or {}):
            return init["turn"], "canonical_initialization"
        source_turns = read_json(Path(task["source_dir"]) / "turns.json", [])
        if len(source_turns) >= 2 and complete_turn_dict(source_turns[1]):
            return source_turns[1], "source_episode_s0"
        return None, None

    turns = loaded.get("turns") or []
    if len(turns) >= 2 and complete_turn_dict(turns[1]):
        return turns[1], "source_episode_s0"
    unit_key = task["unit_id"]
    source_dir = ref_source_dir(repo, task["model"])
    candidates: Counter[str] = Counter()
    payloads: dict[str, dict[str, Any]] = {}
    if source_dir.exists():
        for turns_path in source_dir.glob("*/turns.json"):
            meta_path = turns_path.parent / "meta.json"
            meta = read_json(meta_path)
            if not meta or ref_unit_key_from_slot(ref_slot(meta)) != unit_key:
                continue
            candidate_turns = read_json(turns_path, [])
            if len(candidate_turns) >= 2 and complete_turn_dict(candidate_turns[1]):
                h = digest(candidate_turns[1])
                candidates[h] += 1
                payloads[h] = candidate_turns[1]
    if candidates:
        h = candidates.most_common(1)[0][0]
        return payloads[h], "existing_unit_s0_majority"
    return None, None


def detect_dead_loop(tokens: list[int]) -> str | None:
    if len(tokens) < 768:
        return None
    tail = tokens[-12288:]
    for period in range(1, min(1024, len(tail) // 12) + 1):
        repeats = max(12, math.ceil(768 / period))
        if period * repeats > len(tail) or tail[-8:] != tail[-period - 8:-period]:
            continue
        pattern = tail[-period:]
        window = tail[-period * repeats:]
        if pattern * repeats == window:
            return f"repeated_period_{period}_x{repeats}"
    return None


def generation_progress(client: Any, generated_tokens: int, tail: str, **extra: Any) -> None:
    path = getattr(client, "progress_path", None)
    if path:
        atomic_json(path, {
            "pid": os.getpid(), "stage": getattr(client, "current_stage", None),
            "updated_at": time.time(), "generated_tokens": generated_tokens,
            "tail": tail[-4000:], **extra,
        })


def detect_stream_dead_loop(tokens: list[int]) -> str | None:
    reason = detect_dead_loop(tokens)
    if reason or not tokens:
        return reason
    # Re-tokenized streaming text can end inside a word. One partial token must
    # not hide an otherwise exact >=768-token cycle immediately before it.
    reason = detect_dead_loop(tokens[:-1])
    return reason + "_stream_tail_fragment" if reason else None


class DynamicNativeClient:
    def __init__(self, model: Any):
        self.model = model
        if not model.model_path:
            raise ValueError("Native top-up requires model_path")

    def call(self, messages: list[dict[str, Any]], system: str):
        import torch
        import transformers
        from src.native_inference import _device, load_runtime
        from src.native_prompts import parse_output, render_prompt
        from src.runner import Turn

        spec = self.model
        device = _device(spec)
        with torch.inference_mode():
            torch.manual_seed(spec.seed if spec.seed is not None else 2026)
            model, tokenizer, extra = load_runtime(
                spec.model_path,
                spec.prompt_format,
                device,
                spec.recurrent_steps,
                spec.base_model_path,
                spec.id,
            )
            torch.manual_seed(spec.seed if spec.seed is not None else 2026)
            prompt = render_prompt(spec, messages, system, tokenizer)
            ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
            input_len = ids.input_ids.shape[-1]
            config = getattr(model.config, "text_config", model.config)
            limit = getattr(config, "max_position_embeddings", getattr(config, "block_size", 4096))
            max_new_tokens = max(1, int(limit) - input_len)
            eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
            eos = list(eos) if isinstance(eos, (tuple, list)) else [eos]
            turn_end = {"qwen38": "<|im_end|>", "huginn": "<|end_turn|>"}.get(spec.prompt_format)
            if turn_end:
                turn_end_id = tokenizer.convert_tokens_to_ids(turn_end)
                if turn_end_id is not None and turn_end_id not in eos:
                    eos.append(turn_end_id)

            from transformers import StoppingCriteria, StoppingCriteriaList

            class LoopStopper(StoppingCriteria):
                def __init__(self, start: int):
                    self.start = start
                    self.reason: str | None = None
                    self.last_progress = 0.0

                def __call__(self, input_ids, scores, **kwargs):
                    count = input_ids.shape[-1] - self.start
                    if count % 64:
                        return False
                    new_tokens = input_ids[0, max(self.start, input_ids.shape[-1] - 12288):].tolist()
                    self.reason = detect_dead_loop(new_tokens)
                    if self.reason or time.monotonic() - self.last_progress >= 30:
                        generation_progress(client, count, tokenizer.decode(new_tokens[-2048:]),
                                            phase="generating", dead_loop_reason=self.reason)
                        self.last_progress = time.monotonic()
                    return self.reason is not None

            client = self
            stopper = LoopStopper(input_len)
            kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "use_cache": True,
                "eos_token_id": eos,
                "pad_token_id": tokenizer.pad_token_id or eos[0],
                "stopping_criteria": StoppingCriteriaList([stopper]),
            }
            if spec.prompt_format == "huginn":
                kwargs["num_steps"] = spec.recurrent_steps
            started = time.monotonic()
            generation_progress(self, 0, "", phase="generating", max_new_tokens=max_new_tokens)
            generated = model.generate(
                input_ids=ids.input_ids, attention_mask=ids.attention_mask, **kwargs
            )
            if hasattr(generated, "sequences"):
                generated = generated.sequences
            tokens = generated[0, input_len:].tolist()
            if stopper.reason:
                finish = "dead_loop"
            else:
                finish = "stop" if tokens and tokens[-1] in eos else "length"
            visible_tokens = tokens[:-1] if finish == "stop" else tokens
            raw = tokenizer.decode(
                visible_tokens,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            generation_progress(self, len(tokens), raw, phase="finished", finish_reason=finish)
            thinking, content = parse_output(
                raw, thinking=spec.is_thinking, prefilled=prompt.endswith("<think>\n")
            )
            return Turn(
                role="assistant",
                content=content,
                thinking=thinking,
                timestamp=time.time(),
                token_usage={"input_tokens": input_len, "output_tokens": len(tokens)},
                raw_payload={
                    "finish_reason": finish,
                    "dead_loop_reason": stopper.reason,
                    "raw_text": raw,
                    "generated_token_ids": tokens,
                    "prompt": prompt,
                    "prompt_chars": len(prompt),
                    "prompt_format": spec.prompt_format,
                    "effective_seed": spec.seed if spec.seed is not None else 2026,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "backend": "native",
                    "architecture_group": spec.architecture_group,
                    "model_revision": spec.model_revision,
                    "recurrent_steps": spec.recurrent_steps,
                    "reasoning_channel": spec.reasoning_channel,
                    "replay_thinking": spec.replay_thinking if spec.supports_text_replay else None,
                    "reasoning_complete": not spec.is_thinking or "</think>" in raw,
                    "latent_state_replayed": False,
                    "device": device,
                    "dtype": str(next(model.parameters()).dtype),
                    "transformers_version": transformers.__version__,
                    "torch_version": torch.__version__,
                    "elapsed_seconds": time.monotonic() - started,
                    "context_limit": int(limit),
                    "max_new_tokens_policy": "context_limit_minus_prompt_tokens",
                    "max_new_tokens": max_new_tokens,
                    "ignored_training_tensors": extra.get("ignored_training_tensors", []),
                    "base_config_sha256": extra.get("base_config_sha256"),
                },
            )


class DynamicVLLMClient:
    def __init__(self, model: Any, endpoint: str, server_max_model_len: int):
        from src.native_prompts import get_tokenizer

        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.server_max_model_len = server_max_model_len
        self.tokenizer = get_tokenizer(model.model_path)

    def render_prompt(self, messages: list[dict[str, Any]], system: str) -> str:
        if self.model.prompt_format in {"ouro", "qwen38"}:
            from src.native_prompts import render_prompt

            return render_prompt(self.model, messages, system, self.tokenizer)
        from src.native_prompts import split_message
        from src.runner import PROMPT_FORMATS

        fmt = PROMPT_FORMATS[self.model.prompt_format]
        parts = [fmt.prefix]
        if system:
            parts.append(fmt.system.format(content=system))
        for msg in messages:
            if msg["role"] == "user":
                parts.append(fmt.user.format(content=msg["content"]))
                continue
            cot, text = split_message(msg["content"])
            if self.model.replay_thinking and cot:
                parts.append(fmt.assistant_cot.format(cot=cot.strip(), content=text))
            else:
                parts.append(fmt.assistant.format(content=text))
        parts.append(fmt.gen_prefix)
        if self.model.is_thinking:
            parts.append(fmt.think_open)
        return "".join(parts)

    def stop_payload(self) -> dict[str, Any]:
        if self.model.prompt_format in {"ouro", "qwen38"}:
            eos = self.tokenizer.eos_token_id
            ids = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
            tid = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if tid is not None and tid not in ids:
                ids.append(tid)
            return {"stop_token_ids": ids}
        from src.runner import PROMPT_FORMATS

        return {"stop": list(PROMPT_FORMATS[self.model.prompt_format].stop)}

    def parse(self, raw: str, prompt: str) -> tuple[str | None, str]:
        if self.model.prompt_format in {"ouro", "qwen38"}:
            from src.native_prompts import parse_output

            return parse_output(
                raw, thinking=self.model.is_thinking, prefilled=prompt.endswith("<think>\n")
            )
        from src.runner import PROMPT_FORMATS

        fmt = PROMPT_FORMATS[self.model.prompt_format]
        if not self.model.is_thinking:
            return None, raw.strip()
        body = raw
        if not fmt.think_open:
            body = body.lstrip()
            if body.startswith("<think>"):
                body = body[len("<think>") :]
        if "</think>" in body:
            cot, content = body.split("</think>", 1)
            return cot.strip(), content.lstrip("\n").strip()
        return body.strip(), ""

    def call(self, messages: list[dict[str, Any]], system: str):
        import httpx
        from src.runner import Turn

        prompt = self.render_prompt(messages, system)
        input_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        max_new_tokens = max(1, self.server_max_model_len - len(input_tokens))
        payload = {
            "model": self.model.served_name or self.model.id,
            "prompt": input_tokens,
            "temperature": 0,
            "max_tokens": max_new_tokens,
            "skip_special_tokens": False,
            "add_special_tokens": False,
            "stream": True,
        }
        if self.model.seed is not None:
            payload["seed"] = self.model.seed
        payload.update(self.stop_payload())
        started = time.monotonic()
        raw_parts: list[str] = []
        raw_chars = 0
        checked_chars = 0
        last_progress = 0.0
        finish = None
        dead_loop_reason = None
        usage = {"prompt_tokens": len(input_tokens), "completion_tokens": 0}
        generation_progress(self, 0, "", phase="generating", max_new_tokens=max_new_tokens)
        with httpx.Client(timeout=None) as client:
            with client.stream(
                "POST",
                self.endpoint + "/v1/completions",
                json=payload,
                timeout=None,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    if not line.startswith("data: "):
                        continue
                    data = line[len("data: ") :]
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("usage"):
                        usage.update(chunk["usage"])
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    piece = choice.get("text") or ""
                    raw_parts.append(piece)
                    raw_chars += len(piece)
                    if choice.get("finish_reason"):
                        finish = choice.get("finish_reason")
                    if raw_chars - checked_chars >= 512 or time.monotonic() - last_progress >= 30:
                        tail_text = "".join(raw_parts)[-65536:]
                        tail_tokens = self.tokenizer.encode(
                            tail_text, add_special_tokens=False
                        )
                        dead_loop_reason = detect_stream_dead_loop(tail_tokens)
                        checked_chars = raw_chars
                        if dead_loop_reason or time.monotonic() - last_progress >= 30:
                            generation_progress(self, len(self.tokenizer.encode("".join(raw_parts), add_special_tokens=False)),
                                                tail_text, phase="generating", dead_loop_reason=dead_loop_reason)
                            last_progress = time.monotonic()
                        if dead_loop_reason:
                            response.close()
                            finish = "dead_loop"
                            break
        raw = "".join(raw_parts)
        thinking, content = self.parse(raw, prompt)
        if usage.get("completion_tokens", 0) == 0:
            usage["completion_tokens"] = len(
                self.tokenizer.encode(raw, add_special_tokens=False)
            )
        generation_progress(self, usage["completion_tokens"], raw, phase="finished", finish_reason=finish)
        return Turn(
            role="assistant",
            content=content,
            thinking=thinking,
            timestamp=time.time(),
            token_usage={
                "input_tokens": usage.get("prompt_tokens", len(input_tokens)),
                "output_tokens": usage.get("completion_tokens", 0),
            },
            raw_payload={
                "finish_reason": finish,
                "dead_loop_reason": dead_loop_reason,
                "reasoning_complete": not self.model.is_thinking or "</think>" in raw,
                "raw_text": raw,
                "prompt": prompt,
                "prompt_chars": len(prompt),
                "prompt_format": self.model.prompt_format,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "backend": "vllm",
                "server": self.endpoint,
                "server_max_model_len": self.server_max_model_len,
                "max_new_tokens_policy": "context_limit_minus_prompt_tokens",
                "max_new_tokens": max_new_tokens,
                "effective_seed": self.model.seed,
                "replay_thinking": self.model.replay_thinking,
                "model_revision": self.model.model_revision,
                "recurrent_steps": self.model.recurrent_steps,
                "elapsed_seconds": time.monotonic() - started,
            },
        )


def task_output_dir(root: Path, task: dict[str, Any]) -> Path:
    return root / TOPUP_ID / "results" / task["model"] / task["episode_id"]


def complete_turn(turn: Any) -> bool:
    return complete_turn_dict(turn_dict(turn))


class SharedInitializationBusy(Exception):
    """Another worker is generating the canonical S0 for this unit."""


def get_or_make_s0(
    root: Path,
    client: Any,
    task: dict[str, Any],
    loaded: dict[str, Any],
    system: str,
    initial_prompt: str,
) -> tuple[Any, str]:
    init_path = root / TOPUP_ID / "initializations" / task["model"] / (task["unit_id"] + ".json")
    lock_path = root / TOPUP_ID / "locks" / "initializations" / task["model"] / (task["unit_id"] + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SharedInitializationBusy(task["unit_id"]) from None
        saved = read_json(init_path)
        if saved and saved.get("status") in {"complete", "incomplete_generation", "output_dead_loop"} and (
            (saved.get("turn", {}).get("raw_payload") or {}).get("finish_reason") in {"stop", "length", "dead_loop"}
        ):
            return as_turn(saved["turn"]), saved.get("s0_source", "topup_initialization")
        existing, source = find_existing_s0(root, task, loaded)
        if existing:
            payload = {
                "status": "complete",
                "turn": existing,
                "s0_sha256": digest(existing),
                "s0_source": source,
                "topup_id": TOPUP_ID,
                "created_at": time.time(),
            }
            atomic_json(init_path, payload)
            return as_turn(existing), source or "existing_s0"
        start = time.time()
        turn = client.call([{"role": "user", "content": initial_prompt}], system)
        payload = {
            "status": "complete" if complete_turn(turn) else "incomplete_generation",
            "turn": turn_dict(turn),
            "s0_sha256": digest(turn_dict(turn)),
            "s0_source": "new_topup_s0",
            "topup_id": TOPUP_ID,
            "started_at": start,
            "finished_at": time.time(),
        }
        atomic_json(init_path, payload)
        return turn, "new_topup_s0"


def run_one_task(root: Path, manifest: dict[str, Any], spec: Any, client: Any, task: dict[str, Any]) -> str:
    from src.runner import Turn, _build_transcript_for_replay

    loaded = load_task(root, manifest, task)
    system, initial_prompt, prompts, queries = expected_prompts(task, loaded)
    output_dir = task_output_dir(root, task)
    client.progress_path = output_dir / "live_generation.json"
    client.current_stage = "initialization"
    state = read_json(output_dir / "status.json", {})
    if state.get("status") in TERMINAL:
        return state["status"]
    start = time.time()
    atomic_json(
        output_dir / "status.json",
        {
            "status": "running",
            "started_at": state.get("started_at", start),
            "topup_id": TOPUP_ID,
            "source_status": task["source_status"],
            "completed_query_turns": 0,
        },
    )
    try:
        s0, s0_source = get_or_make_s0(root, client, task, loaded, system, initial_prompt)
        turns = [Turn("user", initial_prompt), s0]
        s0_dict = turn_dict(s0)
        context_limit = None
        raw = s0_dict.get("raw_payload") or {}
        context_limit = raw.get("context_limit") or raw.get("server_max_model_len")
        meta = make_meta(root, manifest, spec, task, loaded, digest(s0_dict), context_limit)
        meta["s0_source"] = s0_source
        atomic_json(output_dir / "meta.json", meta)
        if not complete_turn(s0):
            failed_status = "output_dead_loop" if raw.get("finish_reason") == "dead_loop" else "initialization_failed"
            atomic_json(output_dir / "turns.json", [turn_dict(t) for t in turns])
            atomic_json(
                output_dir / "status.json",
                {
                    "status": failed_status,
                    "reason": "输出死循环" if failed_status == "output_dead_loop" else "Top-up S0 did not finish cleanly",
                    "failure_stage": "initialization",
                    "topup_id": TOPUP_ID,
                    "source_status": task["source_status"],
                    "finished_at": time.time(),
                    "completed_query_turns": 0,
                },
            )
            return failed_status
        status = {
            "status": "running",
            "started_at": start,
            "topup_id": TOPUP_ID,
            "source_status": task["source_status"],
            "completed_query_turns": 0,
        }
        for index, prompt in enumerate(prompts, start=1):
            client.current_stage = f"query_{index}"
            messages = _build_transcript_for_replay(turns, spec)
            messages.append({"role": "user", "content": prompt})
            response = client.call(messages, system)
            turns.extend([Turn("user", prompt), response])
            status["completed_query_turns"] = index
            atomic_json(output_dir / "turns.json", [turn_dict(t) for t in turns])
            raw = response.raw_payload or {}
            if raw.get("finish_reason") == "dead_loop":
                status.update(status="output_dead_loop", reason="输出死循环")
                break
            if not complete_turn(response):
                status.update(
                    status="incomplete_generation",
                    reason="Response reached model/context limit, unclosed reasoning, or empty final answer",
                )
                break
            atomic_json(output_dir / "status.json", status)
        else:
            status["status"] = "complete"
        status["finished_at"] = time.time()
        atomic_json(output_dir / "turns.json", [turn_dict(t) for t in turns])
        atomic_json(output_dir / "status.json", status)
        return status["status"]
    except SharedInitializationBusy:
        atomic_json(output_dir / "status.json", {
            "status": "pending", "deferred_reason": "shared_initialization_in_progress",
            "topup_id": TOPUP_ID, "source_status": task["source_status"],
            "updated_at": time.time(), "completed_query_turns": 0,
        })
        generation_progress(client, 0, "", phase="waiting_for_shared_initialization")
        return "deferred"
    except BaseException as exc:
        atomic_json(
            output_dir / "status.json",
            {
                "status": "generation_error",
                "reason": str(exc),
                "traceback": traceback.format_exc(),
                "topup_id": TOPUP_ID,
                "source_status": task["source_status"],
                "finished_at": time.time(),
                "completed_query_turns": read_json(output_dir / "status.json", {}).get("completed_query_turns", 0),
            },
        )
        return "generation_error"


def make_spec(root: Path, manifest: dict[str, Any], task: dict[str, Any], backend: str, model_path: str | None):
    from src.config import MODELS, ModelSpec

    if task["kind"] == "main":
        spec = ModelSpec(**manifest["models"][task["model"]])
        spec = replace(spec, replay_thinking=task["replay"] if task["replay"] is not None else spec.replay_thinking)
        if backend == "native":
            spec = replace(spec, backend="native", device="cuda")
        elif backend == "vllm":
            spec = replace(
                spec,
                backend="vllm",
                provider="local",
                base_url="http://127.0.0.1",
                served_name=task["model"],
            )
        return spec
    template = next(m for m in MODELS if m.id == task["model"])
    chosen_path = model_path or task.get("model_path") or reference_model_path(task["model"])
    if not chosen_path:
        raise RuntimeError(f"Missing model path for {task['model']}")
    return replace(
        template,
        model_path=chosen_path,
        hf_repo={
            "mimo-7b": "XiaomiMiMo/MiMo-7B-RL-0530",
            "nemotron-nano-9b": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
            "phi4-mini-reasoning": "microsoft/Phi-4-mini-reasoning",
        }[task["model"]],
        backend="vllm",
        provider="local",
        replay_thinking=True,
        seed=None,
        max_tokens=VLLM_SETTINGS[task["model"]]["server_max_model_len"],
    )


def worker(args: argparse.Namespace) -> None:
    global _CURRENT_BACKEND
    _CURRENT_BACKEND = args.backend
    root = args.run.resolve()
    sys.path.insert(0, str(repo_from_run(root)))
    manifest = read_json(root / "manifest.json")
    plan = read_json(root / TOPUP_ID / "plan.json")
    if not plan:
        raise RuntimeError("Run plan first")
    tasks = [t for t in plan["tasks"] if t["model"] == args.model and not t.get("blocked_reason")]
    if args.kind:
        tasks = [t for t in tasks if t["kind"] == args.kind]
    spec_probe = make_spec(root, manifest, tasks[0], args.backend, args.model_path) if tasks else None
    if args.backend == "native":
        client = DynamicNativeClient(spec_probe)
    else:
        if not args.endpoint:
            raise RuntimeError("--endpoint is required for vllm")
        client = DynamicVLLMClient(spec_probe, args.endpoint, args.server_max_model_len)
    counts = Counter()
    processed = 0
    for task in tasks:
        output_dir = task_output_dir(root, task)
        if read_json(output_dir / "status.json", {}).get("status") in TERMINAL:
            continue
        lock_path = root / TOPUP_ID / "locks" / "tasks" / args.model / (task["episode_id"] + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if read_json(output_dir / "status.json", {}).get("status") in TERMINAL:
                continue
            spec = make_spec(root, manifest, task, args.backend, args.model_path)
            if args.backend == "native":
                client.model = spec
            else:
                client.model = spec
            status = run_one_task(root, manifest, spec, client, task)
            if status == "deferred":
                continue
            counts[status] += 1
            processed += 1
            atomic_json(
                root / TOPUP_ID / "workers" / (args.worker + ".json"),
                {
                    "worker": args.worker,
                    "model": args.model,
                    "backend": args.backend,
                    "pid": os.getpid(),
                    "processed": processed,
                    "counts": counts,
                    "updated_at": time.time(),
                },
            )
            if status == "generation_error" or (args.limit and processed >= args.limit):
                break
    atomic_json(
        root / TOPUP_ID / "workers" / (args.worker + ".json"),
        {
            "worker": args.worker,
            "model": args.model,
            "backend": args.backend,
            "pid": os.getpid(),
            "phase": "finished",
            "processed": processed,
            "counts": counts,
            "updated_at": time.time(),
        },
    )


def healthy(port: int) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def gpu_label(gpus: list[int] | int) -> str:
    if isinstance(gpus, int):
        return str(gpus)
    return ",".join(str(g) for g in gpus)


def launch_vllm(repo: Path, root: Path, model: str, model_path: str, gpus: list[int], port: int):
    settings = VLLM_SETTINGS[model]
    cmd = [
        str(repo / settings["runtime"]),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--served-model-name",
        model,
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(len(gpus)),
        "--gpu-memory-utilization",
        str(settings["gpu_memory_utilization"]),
        "--max-model-len",
        str(settings["server_max_model_len"]),
        "--max-num-seqs",
        "4" if model in REFERENCE_TARGETS else "1",
        "--max-num-batched-tokens",
        "8192",
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--generation-config",
        "vllm",
        "--disable-log-requests",
    ]
    if settings.get("hf_overrides"):
        cmd += ["--hf-overrides", json.dumps(settings["hf_overrides"])]
    cmd += settings.get("extra_server_args") or []
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu_label(gpus),
        LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", ""),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        OMP_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    log_path = root / TOPUP_ID / "logs" / f"server-gpu{gpu_label(gpus).replace(',', '_')}-{model}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a")
    proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return proc, log


def launch_worker(repo: Path, root: Path, model: str, backend: str, gpu: int | list[int], worker_name: str, endpoint: str | None, model_path: str | None, server_max: int | None):
    runtime = (
        repo / (NATIVE_SETTINGS[model]["runtime"] if backend == "native" else VLLM_SETTINGS[model]["worker_runtime"])
    )
    cmd = [
        str(runtime),
        "-u",
        str(Path(__file__).resolve()),
        "worker",
        "--run",
        str(root),
        "--model",
        model,
        "--backend",
        backend,
        "--worker",
        worker_name,
    ]
    if endpoint:
        cmd += ["--endpoint", endpoint]
    if model_path:
        cmd += ["--model-path", model_path]
    if server_max:
        cmd += ["--server-max-model-len", str(server_max)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_label(gpu), TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    if backend == "vllm":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    log_path = root / TOPUP_ID / "logs" / (worker_name + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a")
    proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, log


def supervisor(args: argparse.Namespace) -> None:
    root = args.run.resolve()
    repo = repo_from_run(root)
    manifest = read_json(root / "manifest.json")
    plan = read_json(root / TOPUP_ID / "plan.json")
    if not plan:
        raise RuntimeError("Run plan first")
    allocations = [
        {"gpus": [0, 1], "model": "ouro-2.6b-thinking", "backend": "vllm", "port": 9000},
        {"gpus": [2, 3], "model": "ouro-2.6b-thinking", "backend": "vllm", "port": 9001},
        {"gpus": [4], "model": "ouro-1.4b", "backend": "vllm", "port": 9004},
        {"gpus": [5], "model": "huginn-3.5b", "backend": "native"},
        {"gpus": [6], "model": "qwen3.8-27b", "backend": "native"},
    ]
    if args.include_references:
        ref_allocs = [
            {"gpus": [7], "model": "mimo-7b", "backend": "vllm", "port": 9007},
        ]
        allocations.extend(ref_allocs)
    procs: list[tuple[subprocess.Popen, Any, str]] = []
    servers: list[tuple[subprocess.Popen, Any, str]] = []
    try:
        for alloc in allocations:
            model = alloc["model"]
            remaining = [
                t for t in plan["tasks"]
                if t["model"] == model
                and not t.get("blocked_reason")
                and read_json(task_output_dir(root, t) / "status.json", {}).get("status") not in TERMINAL
            ]
            if not remaining:
                continue
            if alloc["backend"] == "vllm":
                if model in manifest.get("models", {}):
                    model_path = manifest["models"][model]["model_path"]
                else:
                    model_path = reference_model_path(model)
                if not model_path:
                    continue
                server, slog = launch_vllm(repo, root, model, model_path, alloc["gpus"], alloc["port"])
                servers.append((server, slog, model))
                waited = 0
                while server.poll() is None and waited < args.server_startup_timeout and not healthy(alloc["port"]):
                    time.sleep(10)
                    waited += 10
                if not healthy(alloc["port"]):
                    atomic_json(
                        root / TOPUP_ID / "supervisor_status.json",
                        {
                            "status": "needs_attention",
                            "reason": f"vLLM server for {model} did not become healthy",
                            "model": model,
                            "updated_at": time.time(),
                        },
                    )
                    continue
                worker_name = f"topup-gpu{gpu_label(alloc['gpus']).replace(',', '_')}-{model}"
                worker_proc, wlog = launch_worker(
                    repo,
                    root,
                    model,
                    "vllm",
                    alloc["gpus"],
                    worker_name,
                    f"http://127.0.0.1:{alloc['port']}",
                    model_path,
                    VLLM_SETTINGS[model]["server_max_model_len"],
                )
                procs.append((worker_proc, wlog, worker_name))
            else:
                worker_name = f"topup-gpu{gpu_label(alloc['gpus']).replace(',', '_')}-{model}"
                worker_proc, wlog = launch_worker(
                    repo, root, model, "native", alloc["gpus"], worker_name, None, None, None
                )
                procs.append((worker_proc, wlog, worker_name))
        while procs:
            live = []
            for proc, log, name in procs:
                if proc.poll() is None:
                    live.append((proc, log, name))
                else:
                    log.flush()
            procs = live
            status_snapshot(root)
            atomic_json(
                root / TOPUP_ID / "supervisor_status.json",
                {
                    "status": "running" if procs else "complete",
                    "pid": os.getpid(),
                    "active_workers": [name for _proc, _log, name in procs],
                    "active_servers": [name for proc, _log, name in servers if proc.poll() is None],
                    "updated_at": time.time(),
                },
            )
            if procs:
                time.sleep(30)
    finally:
        for proc, log, _name in servers:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=30)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
            log.close()
        for proc, log, _name in procs:
            if proc.poll() is None:
                proc.terminate()
            log.close()
        status_snapshot(root)


def has_claimable_work(root: Path, plan: dict, model: str) -> bool:
    """Probe the same task/S0 locks as workers without starting generation."""
    for task in plan["tasks"]:
        if task["model"] != model or task.get("blocked_reason"):
            continue
        if read_json(task_output_dir(root, task) / "status.json", {}).get("status") in TERMINAL:
            continue
        paths = [
            root / TOPUP_ID / "locks/tasks" / model / (task["episode_id"] + ".lock"),
            root / TOPUP_ID / "locks/initializations" / model / (task["unit_id"] + ".lock"),
        ]
        held = []
        try:
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                handle = path.open("a")
                held.append(handle)
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if read_json(task_output_dir(root, task) / "status.json", {}).get("status") not in TERMINAL:
                return True
        except BlockingIOError:
            continue
        finally:
            for handle in reversed(held):
                handle.close()
    return False


def supervisor(args: argparse.Namespace) -> None:
    """Dynamic 8-GPU scheduler using only real top-up jobs."""
    root = args.run.resolve()
    repo = repo_from_run(root)
    manifest = read_json(root / "manifest.json")
    plan = read_json(root / TOPUP_ID / "plan.json")
    if not plan:
        raise RuntimeError("Run plan first")

    next_port = 9000
    free_gpus = set(range(8))
    slots: list[dict[str, Any]] = []
    logs: list[Any] = []
    serial = 0
    run_models = list(MAIN_TARGETS)
    if args.include_references:
        run_models.extend(REFERENCE_TARGETS)
    runtime_blocked: dict[str, Any] = {}
    parked_supervisor = None
    if args.adopt_supervisor_pid:
        from scheduler_handoff import adopt_slots

        slots, parked_supervisor = adopt_slots(root, args.adopt_supervisor_pid)
        free_gpus.difference_update(g for slot in slots for g in slot["gpus"])
        next_port = max((slot.get("port", 8999) for slot in slots), default=8999) + 1
        serial = 100
        atomic_json(root / TOPUP_ID / "scheduler_handoff.json", {
            "new_supervisor_pid": os.getpid(), "parked_supervisor": parked_supervisor,
            "adopted_workers": [slot["worker_name"] for slot in slots],
        })

    def remaining_count(model: str) -> int:
        total = 0
        for task in plan["tasks"]:
            if task["model"] != model or task.get("blocked_reason"):
                continue
            status = read_json(task_output_dir(root, task) / "status.json", {}).get("status")
            if status not in TERMINAL:
                total += 1
        return total

    def model_path_for(model: str) -> str | None:
        if model in manifest.get("models", {}):
            return manifest["models"][model]["model_path"]
        return reference_model_path(model)

    def launch_slot(model: str, backend: str, gpus: list[int]) -> bool:
        nonlocal next_port, serial
        if model in runtime_blocked:
            return False
        serial += 1
        label = gpu_label(gpus).replace(",", "_")
        worker_name = f"topup-gpu{label}-{model}-{serial}"
        slot: dict[str, Any] = {
            "model": model,
            "backend": backend,
            "gpus": gpus,
            "worker_name": worker_name,
            "launched_at": time.time(),
        }
        if backend == "vllm":
            model_path = model_path_for(model)
            if not model_path:
                return False
            port = next_port
            next_port += 1
            server, slog = launch_vllm(repo, root, model, model_path, gpus, port)
            logs.append(slog)
            slot.update(server=server, server_log=slog, port=port, model_path=model_path,
                        server_max_model_len=VLLM_SETTINGS[model]["server_max_model_len"])
        else:
            worker_proc, wlog = launch_worker(
                repo, root, model, "native", gpus, worker_name, None, None, None
            )
            logs.append(wlog)
            slot.update(worker=worker_proc, worker_log=wlog, ready_at=time.time())
        for gpu in gpus:
            free_gpus.discard(gpu)
        slots.append(slot)
        return True

    def launch_worker_for_slot(slot: dict[str, Any]) -> None:
        worker_proc, wlog = launch_worker(
            repo,
            root,
            slot["model"],
            "vllm",
            slot["gpus"],
            slot["worker_name"],
            f"http://127.0.0.1:{slot['port']}",
            slot["model_path"],
            slot["server_max_model_len"],
        )
        logs.append(wlog)
        slot["worker"] = worker_proc
        slot["worker_log"] = wlog
        slot["worker_started_at"] = time.time()
        if slot["model"] in REFERENCE_TARGETS:
            slot["extra_workers"] = []
            for index in range(1, 4):
                extra, extra_log = launch_worker(
                    repo, root, slot["model"], "vllm", slot["gpus"],
                    f"{slot['worker_name']}-batch{index}",
                    f"http://127.0.0.1:{slot['port']}", slot["model_path"],
                    slot["server_max_model_len"],
                )
                logs.append(extra_log)
                slot["extra_workers"].append(extra)

    def stop_server(slot: dict[str, Any]) -> None:
        proc = slot.get("server")
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass

    def release_slot(slot: dict[str, Any]) -> None:
        stop_server(slot)
        for gpu in slot["gpus"]:
            free_gpus.add(gpu)

    def launch_needed_work() -> None:
        active = Counter(slot["model"] for slot in slots)
        claimable = {model: has_claimable_work(root, plan, model) for model in run_models}
        while (
            remaining_count("ouro-2.6b-thinking") > active["ouro-2.6b-thinking"]
            and claimable.get("ouro-2.6b-thinking")
            and active["ouro-2.6b-thinking"] < getattr(args, "max_ouro_replicas", 3)
            and len(free_gpus) >= 2
        ):
            pair = sorted(free_gpus)[:2]
            if launch_slot("ouro-2.6b-thinking", "vllm", pair):
                active["ouro-2.6b-thinking"] += 1
            else:
                break
        if claimable.get("qwen3.8-27b") and active["qwen3.8-27b"] < 1 and free_gpus:
            launch_slot("qwen3.8-27b", "native", [min(free_gpus)])
            active["qwen3.8-27b"] += 1
        if claimable.get("huginn-3.5b") and active["huginn-3.5b"] < 1 and free_gpus:
            launch_slot("huginn-3.5b", "native", [min(free_gpus)])
            active["huginn-3.5b"] += 1
        while claimable.get("ouro-1.4b") and remaining_count("ouro-1.4b") > active["ouro-1.4b"] and free_gpus:
            gpu = min(free_gpus)
            if launch_slot("ouro-1.4b", "vllm", [gpu]):
                active["ouro-1.4b"] += 1
            else:
                break
        while (
            remaining_count("ouro-2.6b-thinking") > active["ouro-2.6b-thinking"]
            and claimable.get("ouro-2.6b-thinking")
            and active["ouro-2.6b-thinking"] < getattr(args, "max_ouro_replicas", 3)
            and len(free_gpus) >= 2
        ):
            pair = sorted(free_gpus)[:2]
            if launch_slot("ouro-2.6b-thinking", "vllm", pair):
                active["ouro-2.6b-thinking"] += 1
            else:
                break
        if args.include_references:
            while free_gpus:
                choices = [
                    model
                    for model in REFERENCE_TARGETS
                    if model not in runtime_blocked and claimable.get(model)
                    and remaining_count(model) > active[model]
                ]
                if not choices:
                    break
                model = max(choices, key=lambda m: remaining_count(m) / (1 + active[m]))
                gpu = min(free_gpus)
                if launch_slot(model, "vllm", [gpu]):
                    active[model] += 1
                else:
                    break

    idle_started_at: float | None = None
    try:
        launch_needed_work()
        while slots or any(remaining_count(model) for model in run_models):
            kept: list[dict[str, Any]] = []
            failures: dict[str, Any] = {}
            for slot in slots:
                model = slot["model"]
                if slot["backend"] == "vllm":
                    server = slot["server"]
                    if server.poll() is not None:
                        failures[slot["worker_name"]] = {
                            "model": model,
                            "server_exit_code": server.returncode,
                            "gpus": slot["gpus"],
                        }
                        runtime_blocked[model] = failures[slot["worker_name"]]
                        release_slot(slot)
                        continue
                    if healthy(slot["port"]):
                        slot["ready_at"] = slot.get("ready_at") or time.time()
                        worker_proc = slot.get("worker")
                        if worker_proc is None:
                            launch_worker_for_slot(slot)
                        elif worker_proc.poll() is not None and all(
                            proc.poll() is not None for proc in slot.get("extra_workers", [])
                        ):
                            if has_claimable_work(root, plan, model):
                                slot["worker_name"] = f"{slot['worker_name']}-r"
                                launch_worker_for_slot(slot)
                            else:
                                release_slot(slot)
                                continue
                    elif slot.get("ready_at"):
                        failures[slot["worker_name"]] = {
                            "model": model,
                            "reason": "Health probe failed for an already-ready server; preserving active requests",
                            "gpus": slot["gpus"],
                        }
                    elif time.time() - slot["launched_at"] > args.server_startup_timeout:
                        failures[slot["worker_name"]] = {
                            "model": model,
                            "reason": "vLLM server startup timeout",
                            "gpus": slot["gpus"],
                        }
                        runtime_blocked[model] = failures[slot["worker_name"]]
                        release_slot(slot)
                        continue
                    kept.append(slot)
                    continue
                worker_proc = slot.get("worker")
                if worker_proc and worker_proc.poll() is None:
                    kept.append(slot)
                else:
                    release_slot(slot)
            slots = kept
            launch_needed_work()
            status_snapshot(root)
            idle = sorted(free_gpus)
            idle_started_at = (idle_started_at or time.time()) if idle else None
            atomic_json(
                root / TOPUP_ID / "supervisor_status.json",
                {
                    "status": "complete"
                    if not any(remaining_count(model) for model in run_models)
                    else "running",
                    "pid": os.getpid(),
                    "include_references": args.include_references,
                    "parked_supervisor": parked_supervisor,
                    "free_gpus": idle,
                    "idle_seconds": None if idle_started_at is None else time.time() - idle_started_at,
                    "active_slots": [
                        {
                            "model": slot["model"],
                            "backend": slot["backend"],
                            "gpus": slot["gpus"],
                            "port": slot.get("port"),
                            "worker": slot["worker_name"],
                            "worker_pid": slot["worker"].pid if slot.get("worker") else None,
                            "extra_worker_pids": [p.pid for p in slot.get("extra_workers", [])],
                            "server_pid": slot["server"].pid if slot.get("server") else None,
                            "server_max_model_len": slot.get("server_max_model_len"),
                            "ready_at": slot.get("ready_at"),
                        }
                        for slot in slots
                    ],
                    "failures": failures,
                    "runtime_blocked": runtime_blocked,
                    "updated_at": time.time(),
                },
            )
            if not slots and not any(remaining_count(model) for model in run_models):
                break
            time.sleep(20)
    except BaseException:
        atomic_json(root / TOPUP_ID / "supervisor_exception.json", {
            "pid": os.getpid(), "updated_at": time.time(),
            "traceback": traceback.format_exc(), "inference_processes_preserved": True,
        })
        raise
    finally:
        for log in logs:
            try:
                log.close()
            except Exception:
                pass
        status_snapshot(root)


def status_snapshot(root: Path) -> dict[str, Any]:
    plan = read_json(root / TOPUP_ID / "plan.json", {"tasks": []})
    by_model: dict[str, Counter[str]] = defaultdict(Counter)
    blocked = Counter()
    for task in plan["tasks"]:
        if task.get("blocked_reason"):
            blocked[task["model"]] += 1
            continue
        status = read_json(task_output_dir(root, task) / "status.json", {}).get("status", "pending")
        by_model[task["model"]][status] += 1
    snapshot = {
        "topup_id": TOPUP_ID,
        "updated_at": time.time(),
        "by_model": {m: dict(c) for m, c in sorted(by_model.items())},
        "blocked": dict(blocked),
    }
    atomic_json(root / TOPUP_ID / "status_summary.json", snapshot)
    return snapshot


def status(args: argparse.Namespace) -> None:
    print(json.dumps(status_snapshot(args.run.resolve()), ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--run", type=Path, required=True)
    plan.add_argument("--include-references", action="store_true")
    plan.set_defaults(func=build_plan)

    work = sub.add_parser("worker")
    work.add_argument("--run", type=Path, required=True)
    work.add_argument("--model", required=True)
    work.add_argument("--backend", choices=["native", "vllm"], required=True)
    work.add_argument("--worker", required=True)
    work.add_argument("--endpoint")
    work.add_argument("--server-max-model-len", type=int, default=65536)
    work.add_argument("--model-path")
    work.add_argument("--kind", choices=["main", "reference"])
    work.add_argument("--limit", type=int, default=0)
    work.set_defaults(func=worker)

    sup = sub.add_parser("supervisor")
    sup.add_argument("--run", type=Path, required=True)
    sup.add_argument("--include-references", action="store_true")
    sup.add_argument("--adopt-supervisor-pid", type=int)
    sup.add_argument("--max-ouro-replicas", type=int, choices=range(1, 5), default=3)
    sup.add_argument("--server-startup-timeout", type=int, default=1500)
    sup.set_defaults(func=supervisor)

    stat = sub.add_parser("status")
    stat.add_argument("--run", type=Path, required=True)
    stat.set_defaults(func=status)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
