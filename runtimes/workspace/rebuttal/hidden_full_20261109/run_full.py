"""Frozen forty-scene state-retention and recurrent inference study.

All generation inputs exclude GT. GT is used only by offline scoring.
Writes each arm immediately; valid/incorrect/truncated outputs are never retried.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time
import traceback

import torch
import transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3VLForConditionalGeneration

from test_qwen_state_retention import (OBSERVATION, QUESTION, atomic_json, cache_digest,
    readout, replace_text, replace_visual, tensors)
from test_cvrr_closed_recurrence import intercept_recurrence, last_logits

NOTE = "Observe this scene and write a complete record of the visible geometric objects and their spatial arrangement, so another model can recover the scene without the image. Preserve object identities and relative positions."
BASE_ARMS = ["V_image", "H_text_KV", "R_fresh_text", "T_fresh_note", "H_swap", "H_reset_matched"]
CVRR_ARMS = ["T1_open", "T2_open", "T2_closed", "T4_open", "T4_closed"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--kind", choices=["base8", "base32", "cvrr8"], required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--development-validation", action="store_true")
    args = ap.parse_args()
    root = args.root
    config = json.loads((root / "protocol.json").read_text())
    answer_budget = config["answer_max_new_tokens"]
    note_budget = config["note_max_new_tokens"]
    data = root / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    assert digest(data / "manifest.json") == config["data_manifest_sha256"]
    cases = sorted(manifest["cases"], key=lambda c: (c["n_objects"], c["case_id"]))
    if not args.development_validation:
        assert len(cases) == 40
        assert all(sum(c["n_objects"] == n for c in cases) == 5 for n in range(3, 11))
    donors = {}
    for n in sorted({c["n_objects"] for c in cases}):
        group = [c for c in cases if c["n_objects"] == n]
        assert len(group) >= 2
        for i, case in enumerate(group):
            donors[case["case_id"]] = group[(i+1) % len(group)]
    mine = cases[args.shard::args.shards]
    output = root / "results" / args.kind
    output.mkdir(parents=True, exist_ok=True)
    progress = root / "results" / f"{args.kind}_shard{args.shard}_progress.json"
    started = time.monotonic()
    progress_value = {"kind": args.kind, "shard": args.shard, "pid": __import__('os').getpid(),
        "status": "loading", "assigned_cases": len(mine), "completed_cases": 0}

    def update(**values):
        progress_value.update(values, updated_at_unix=time.time(), elapsed_seconds=time.monotonic()-started)
        atomic_json(progress, progress_value)

    update()
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    model_path = Path(config["models"][args.kind]["path"])
    assert transformers.__version__ == "4.57.6"
    if args.kind == "cvrr8":
        model = AutoModelForImageTextToText.from_pretrained(str(model_path),
            trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
        runtime = model.runtime
        assert runtime.config.visual_counterfactual_recurrence
        assert int(runtime.config.num_workspace_steps) == 4
        runtime.text_model.config._attn_implementation = "eager"
        for layer in runtime.text_model.layers:
            layer.self_attn.config._attn_implementation = "eager"
        processor = None
    else:
        extra = {"max_memory": {i: "66GiB" for i in range(torch.cuda.device_count())}} if args.kind == "base32" else {}
        model = Qwen3VLForConditionalGeneration.from_pretrained(str(model_path), dtype=torch.float32,
            device_map="auto" if args.kind == "base32" else "cuda:0", attn_implementation="eager",
            local_files_only=True, **extra).eval()
        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)

    def image(case):
        path = data / case["image"]
        assert digest(path) == case["image_sha256"]
        return Image.open(path).convert("RGB")

    def encode(messages, generation=True):
        return processor.apply_chat_template(messages, add_generation_prompt=generation, tokenize=True,
            return_dict=True, return_tensors="pt").to("cuda:0")

    def snapshot(case, reset=False):
        messages = [{"role": "user", "content": [{"type": "image", "image": image(case)}, {"type": "text", "text": OBSERVATION}]}]
        pref = encode(messages, False)
        full = encode(messages + [{"role": "user", "content": [{"type": "text", "text": QUESTION}]}])
        ids = pref["input_ids"]
        length = ids.shape[1]
        assert torch.equal(ids, full["input_ids"][:, :length])
        pos, _ = model.model.get_rope_index(full["input_ids"], full["image_grid_thw"], attention_mask=full["attention_mask"])
        prefpos, _ = model.model.get_rope_index(ids, pref["image_grid_thw"], attention_mask=pref["attention_mask"])
        assert torch.equal(pos[:, :, :length], prefpos)
        visual = torch.zeros(length, device=ids.device, dtype=torch.bool)
        for key in ["image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"]:
            visual |= ids[0].eq(getattr(model.config, key))
        cache = model.model(**pref, use_cache=True).past_key_values
        result = {"cache": cache, "ids": ids, "full_ids": full["input_ids"], "positions": pos,
            "length": length, "visual": visual, "sha256": cache_digest(cache)}
        if reset:
            mask = torch.ones_like(ids)
            mask[:, visual] = 0
            result["reset"] = model.model.language_model(input_ids=ids, attention_mask=mask,
                position_ids=prefpos, use_cache=True).past_key_values
            full_output = model.model(**full, use_cache=False)
            result["native_logits"] = model.lm_head(full_output.last_hidden_state[:, -1]).float()
        return result

    def fresh(text, budget):
        messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        inputs = encode(messages)
        out = model.generate(**inputs, do_sample=False, max_new_tokens=budget)
        ids = out[0, inputs["input_ids"].shape[1]:]
        return {"answer": processor.tokenizer.decode(ids, skip_special_tokens=True),
            "answer_token_ids": ids.tolist(), "generated_tokens": ids.numel(),
            "input_token_ids": inputs["input_ids"][0].tolist()}

    errors = []
    arms = CVRR_ARMS if args.kind == "cvrr8" else BASE_ARMS
    for ci, case in enumerate(mine):
        update(status="running", current_case=case["case_id"], completed_cases=ci, current_arm="prefill")
        state = donor_state = None
        try:
            pending = [a for a in arms if not (output / f"{case['case_id']}_{a}.json").exists()]
            if not pending:
                continue
            with torch.inference_mode():
                if args.kind != "cvrr8":
                    state = snapshot(case, reset=True)
                    donor = donors[case["case_id"]]
                    donor_state = snapshot(donor)
                    assert torch.equal(state["ids"], donor_state["ids"])
                    assert torch.equal(state["positions"], donor_state["positions"])
                else:
                    inputs = model.prepare_inputs(image(case), QUESTION)
                for arm in pending:
                    update(current_arm=arm)
                    arm_start = time.monotonic()
                    try:
                        record = {"case_id": case["case_id"], "n_objects": case["n_objects"], "kind": args.kind,
                            "arm": arm, "question": QUESTION, "image_sha256": case["image_sha256"],
                            "max_new_tokens": answer_budget, "generated_intermediate_description_tokens": 0,
                            "protocol_sha256": digest(root / "protocol.json")}
                        if args.kind == "cvrr8":
                            steps = int(arm[1])
                            closed = arm.endswith("closed")
                            runtime.config.num_workspace_steps = steps
                            runtime.config.er_step_override = 0
                            with intercept_recurrence(runtime, closed=closed) as audit:
                                upper, cache, _, _ = runtime.prefill(**inputs)
                            assert audit["recurrent_calls"] == steps
                            assert audit["blocked_calls"] == (steps-1 if closed else 0)
                            r1_sha = hashlib.sha256(audit["states"][0].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                            for prior in output.glob(f"{case['case_id']}_T*_*.json"):
                                saved = json.loads(prior.read_text())
                                if saved.get("status") == "generated":
                                    assert saved["R1_sha256"] == r1_sha, "R1 changed across recurrence arms"
                            lengths = {k.shape[-2] for k, _ in tensors(cache)}
                            assert lengths == {inputs["question_ids"].shape[1]}
                            first = last_logits(runtime, upper, inputs["question_attention_mask"])
                            ids = runtime._greedy_decode_from_prefill(upper, cache, inputs["question_ids"],
                                inputs["question_attention_mask"], max_new_tokens=answer_budget,
                                eos_token_id=model.tokenizer.eos_token_id)[0]
                            record.update(answer=model.tokenizer.decode(ids, skip_special_tokens=True),
                                answer_token_ids=ids.tolist(), generated_tokens=ids.numel(),
                                recurrent_steps=steps, closed_after_R1=closed,
                                R1_sha256=r1_sha,
                                input_token_ids=inputs["input_ids"][0].tolist(),
                                question_token_ids=inputs["question_ids"][0].tolist(),
                                audit={k:v for k,v in audit.items() if k!="states"},
                                first_answer_computed_after_intervention=True, answer_cache_lengths=sorted(lengths),
                                steps_scope="T4 is trained depth; T1/2 are inference-depth sensitivity, not equal compute")
                            del cache, upper, first, ids, audit
                        elif arm in ["V_image", "H_text_KV", "H_swap", "H_reset_matched"]:
                            cache = state["cache"]
                            if arm == "H_swap":
                                cache = replace_text(cache, donor_state["cache"], state["visual"])
                            elif arm == "H_reset_matched":
                                cache = state["reset"]
                            common = dict(model=model, full_ids=state["full_ids"], full_positions=state["positions"],
                                prefix_length=state["length"], visual=state["visual"],
                                blocked=arm!="V_image", max_new_tokens=answer_budget, tokenizer=processor.tokenizer)
                            result, logits = readout(cache=cache, **common)
                            record.update(result, observation_prompt=OBSERVATION,
                                prefix_token_ids=state["ids"][0].tolist(), visual_token_positions=state["visual"].nonzero().flatten().tolist())
                            if arm == "V_image":
                                record["noop_max_abs_logits"] = (logits-state["native_logits"]).abs().max().item()
                                torch.testing.assert_close(logits, state["native_logits"], atol=1e-3, rtol=1e-4)
                                assert logits.argmax().item() == state["native_logits"].argmax().item()
                            if arm == "H_text_KV":
                                noisy = replace_visual(cache, state["visual"])
                                _, noise_logits = readout(cache=noisy, **{**common, "max_new_tokens": 1})
                                torch.testing.assert_close(logits, noise_logits, atol=1e-5, rtol=1e-5)
                                record["visual_KV_noise_max_abs_logits"] = (logits-noise_logits).abs().max().item()
                                del noisy, noise_logits
                            if arm == "H_swap":
                                record.update(donor_case_id=donor["case_id"], swap_scope="Same N/question/token layout, different objects; weak content control, not isolated layout counterfactual")
                            assert cache_digest(state["cache"]) == state["sha256"]
                            record["source_cache_unchanged"] = True
                            del cache, logits
                        elif arm == "R_fresh_text":
                            record.update(fresh(OBSERVATION + "\n\n" + QUESTION, answer_budget))
                            record["image_ever_present"] = False
                        elif arm == "T_fresh_note":
                            note_path = output / f"{case['case_id']}_note.json"
                            if note_path.exists():
                                note_record = json.loads(note_path.read_text())
                            else:
                                msgs = [{"role":"user","content":[{"type":"image","image":image(case)},{"type":"text","text":NOTE}]}]
                                encoded = encode(msgs)
                                out = model.generate(**encoded, do_sample=False, max_new_tokens=note_budget)
                                ids = out[0, encoded["input_ids"].shape[1]:]
                                note_record = {"case_id":case["case_id"],"prompt":NOTE,
                                    "answer":processor.tokenizer.decode(ids, skip_special_tokens=True),
                                    "answer_token_ids":ids.tolist(),"max_new_tokens":note_budget,
                                    "input_token_ids":encoded["input_ids"][0].tolist(),"gt_in_prompt":False}
                                atomic_json(note_path, note_record)
                                del out, ids, encoded
                            text = "A previous observer recorded this scene:\n" + note_record["answer"] + "\n\n" + QUESTION
                            record.update(fresh(text, answer_budget), note_file=note_path.name,
                                generated_intermediate_description_tokens=len(note_record["answer_token_ids"]),
                                fresh_encoding=True, image_available_at_readout=False)
                        record.update(status="generated", hit_token_budget=record["generated_tokens"]==answer_budget,
                            elapsed_seconds=time.monotonic()-arm_start,
                            gpu_peak_allocated_gib={str(i):torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())})
                        atomic_json(output / f"{case['case_id']}_{arm}.json", record)
                        print(json.dumps({"case":case["case_id"],"arm":arm,"status":"generated","seconds":record["elapsed_seconds"]}),flush=True)
                    except Exception as e:
                        err={"case_id":case["case_id"],"arm":arm,"kind":args.kind,"status":"execution_error",
                            "error":repr(e),"traceback":traceback.format_exc(),"time":time.time()}
                        atomic_json(output / f"{case['case_id']}_{arm}_error.json",err)
                        errors.append(err)
                        print(json.dumps(err),flush=True)
                        if isinstance(e, torch.OutOfMemoryError):torch.cuda.empty_cache()
        except Exception as e:
            err={"case_id":case["case_id"],"kind":args.kind,"status":"case_prefill_error","error":repr(e),"traceback":traceback.format_exc()}
            atomic_json(output / f"{case['case_id']}_prefill_error.json",err)
            errors.append(err)
        finally:
            del state, donor_state
            torch.cuda.empty_cache()
            update(completed_cases=ci+1)
    update(status="completed_with_execution_errors" if errors else "completed", error_count=len(errors), current_arm=None)


if __name__ == "__main__":
    main()
