#!/usr/bin/env python3
"""Offline template audit and opt-in, serial generation smoke tests."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import re
from pathlib import Path
import sys
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS
from src.native_prompts import get_tokenizer, parse_output, render_prompt
from src.runner import make_client, _build_transcript_for_replay, Turn


def template_audit(spec):
    if spec.prompt_format in {"codi", "coconut"}:
        messages = [{"role": "user", "content": "What is 2 + 3?"}]
        raw = render_prompt(spec, messages, "")
        assert raw == "What is 2 + 3?"
        assert render_prompt(replace(spec, replay_thinking=False), messages, "") == raw
        return {"status": "pass", "kind": "plain_question_contract", "text_replay_applicable": False}
    tok = get_tokenizer(spec.model_path)
    first = [{"role": "user", "content": "Reply with READY."}]
    rendered = render_prompt(spec, first, "You are a helpful assistant.", tok)
    official = tok.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."}, *first],
        tokenize=False, add_generation_prompt=True, enable_thinking=spec.is_thinking,
        preserve_thinking=True, reasoning_effort=spec.reasoning_effort)
    assert rendered == official
    assert tok.encode(rendered, add_special_tokens=False) == tok.encode(official, add_special_tokens=False)
    history = [Turn("user", "First"), Turn("assistant", "\nREADY", "\nCOT_SENTINEL_ONE\n"),
               Turn("user", "Second"), Turn("assistant", "\nOK", "\nCOT_SENTINEL_TWO\n"), Turn("user", "Third")]
    messages = _build_transcript_for_replay(history, spec)
    on = render_prompt(replace(spec, replay_thinking=True), messages, "sys", tok)
    off = render_prompt(replace(spec, replay_thinking=False), messages, "sys", tok)
    assert "COT_SENTINEL" not in off
    assert "READY" in on and "READY" in off and "OK" in on and "OK" in off
    if spec.supports_text_replay:
        assert on.count("COT_SENTINEL_ONE") == 1 and on.count("COT_SENTINEL_TWO") == 1
        assert on != off
    else:
        assert on == off
    return {"status": "pass", "kind": "official_template_and_token_ids",
            "single_turn_prompt": rendered, "replay_on_prompt": on, "replay_off_prompt": off,
            "text_replay_applicable": spec.supports_text_replay,
            "template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest()}


def generation_audit(spec, max_tokens):
    spec = replace(spec, backend="native", max_tokens=max_tokens)
    client = make_client(spec)
    system = "You are a helpful assistant. Keep any reasoning to one short sentence."
    question = "Reply with the single word READY (no punctuation)."
    if spec.prompt_format in {"codi", "coconut"}:
        system, question = "", "There are 2 apples. I buy 3 more apples. How many apples do I have?"
    s0 = client.call([{"role": "user", "content": question}], system)
    records = {"s0": asdict(s0), "continuations": {}}
    print(f"  S0: {s0.token_usage}, finish={s0.raw_payload['finish_reason']}", flush=True)
    if s0.raw_payload["finish_reason"] == "length" or not s0.raw_payload["reasoning_complete"]:
        records["status"] = "incomplete_or_nonanswer"
        return records
    arms = [True, False] if spec.supports_text_replay else [False]
    for replay in arms:
        branch = replace(spec, replay_thinking=replay)
        messages = _build_transcript_for_replay([Turn("user", question), s0], branch)
        messages.append({"role": "user", "content": "Reply with the single word OK (no punctuation)."})
        continuation = make_client(branch).call(messages, system)
        records["continuations"][str(replay)] = asdict(continuation)
        print(f"  replay={replay}: {continuation.token_usage}, finish={continuation.raw_payload['finish_reason']}", flush=True)
    turns = [records["s0"], *records["continuations"].values()]
    records["status"] = "pass" if all(t["content"].strip() and t["raw_payload"]["finish_reason"] == "stop"
                                          and t["raw_payload"]["reasoning_complete"] for t in turns) else "incomplete_or_nonanswer"
    records["instruction_following"] = {"s0_ready": (s0.content.strip() == "READY") if system else None,
        "s0_math_answer_correct": (re.findall(r"-?\d+", s0.content)[-1:] == ["5"]) if not system else None,
        "continuation_ok": {k: v["content"].strip() == "OK" for k, v in records["continuations"].items()}}
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="model_adaptation/evidence")
    p.add_argument("--base-model-path")
    args = p.parse_args()
    candidates = [m for m in MODELS if m.model_path and (args.models is None or m.id in args.models)]
    if not candidates or (args.models and set(args.models) - {m.id for m in candidates}):
        p.error("Unknown model selection")
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    failed = False
    for original in candidates:
        spec = replace(original, device=args.device, base_model_path=args.base_model_path)
        if args.generate:
            # Record the settings actually used by generation_audit, including
            # native overrides for models whose default backend is vLLM.
            spec = replace(spec, backend='native', max_tokens=args.max_tokens)
        result = {"model": asdict(spec)}
        for phase in ["template", "generation"] if args.generate else ["template"]:
            print(f"{spec.id}: {phase}", flush=True)
            try:
                result[phase] = template_audit(spec) if phase == "template" else generation_audit(spec, args.max_tokens)
            except Exception as exc:
                result[phase] = {"status": "error", "error": str(exc), "traceback": traceback.format_exc()}
            failed |= result[phase]["status"] != "pass"
            path = output / (spec.id + ("-generation" if args.generate else "-templates") + ".json")
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            print(f"{spec.id}: {phase}: {result[phase]['status']}", flush=True)
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(main())
