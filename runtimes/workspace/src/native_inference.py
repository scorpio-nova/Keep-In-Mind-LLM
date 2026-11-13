"""Serial, stateless inference for pinned recurrent and latent checkpoints.

No KV/latent state survives a call. Text CoT replay is the sole history treatment.
Heavy dependencies are optional and imported only when this backend is selected.
"""
import hashlib
import json
import os
import threading
import time
from functools import lru_cache
from pathlib import Path

from .native_prompts import get_tokenizer, parse_output, render_prompt

_LOCK = threading.RLock()
ROOT = Path(__file__).resolve().parents[1]


def _device(spec):
    import torch
    return ("cuda" if torch.cuda.is_available() else "cpu") if spec.device == "auto" else spec.device


def _load_state(path, coconut=False):
    import torch
    from safetensors.torch import load_file
    files = sorted(Path(path).glob("*.safetensors"))
    if files:
        state = {}
        for file in files:
            chunk = load_file(str(file))
            if state.keys() & chunk.keys():
                raise ValueError("Duplicate tensors in checkpoint shards")
            state.update(chunk)
        return state
    return torch.load(Path(path) / ("checkpoint_28" if coconut else "pytorch_model.bin"),
                      map_location="cpu", weights_only=True, mmap=True)


def _load_latent(spec, device, dtype):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, TaskType, get_peft_model
    from .model_inventory import HUB

    is_llama = "llama" in spec.id
    base_path = spec.base_model_path or os.environ.get("LLAMA32_BASE_PATH" if is_llama else "GPT2_BASE_PATH")
    if not base_path and not is_llama:
        candidates = sorted((HUB / "models--gpt2" / "snapshots").glob("*/config.json"))
        if candidates:
            base_path = str(candidates[0].parent)
    if not base_path or not (Path(base_path) / "config.json").is_file():
        raise FileNotFoundError("Set --base-model-path (or LLAMA32_BASE_PATH/GPT2_BASE_PATH) "
                                "to the original backbone config/tokenizer directory. "
                                "Checkpoint weights are already present; no base weights are needed.")
    config = AutoConfig.from_pretrained(base_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    original_vocab = config.vocab_size
    if spec.prompt_format == "coconut":
        for token in ["<|start-latent|>", "<|end-latent|>", "<|latent|>"]:
            tokenizer.add_tokens(token)
        if [tokenizer.convert_tokens_to_ids(t) for t in ["<|start-latent|>", "<|end-latent|>", "<|latent|>"]] != list(range(original_vocab, original_vocab + 3)):
            raise ValueError("Coconut tokenizer special IDs do not match checkpoint vocabulary")
        tokenizer.pad_token = tokenizer.eos_token
    elif tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        if tokenizer.pad_token_id != original_vocab:
            raise ValueError("CODI pad token ID does not match checkpoint vocabulary")
    config.vocab_size += 3
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config)
    state = _load_state(spec.model_path, spec.prompt_format == "coconut")
    if spec.prompt_format == "codi":
        targets = (["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
                   if is_llama else ["c_attn", "c_proj", "c_fc"])
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=128,
                              lora_alpha=32, lora_dropout=0.0, target_modules=targets))
        wrapper = torch.nn.Module()
        wrapper.codi = model
        dim = config.hidden_size
        wrapper.prj = torch.nn.Sequential(torch.nn.Dropout(0), torch.nn.Linear(dim, dim),
                                          torch.nn.GELU(), torch.nn.Linear(dim, dim))
        wrapper.prj.add_module("ln", torch.nn.LayerNorm(dim))
        # Published inference uses codi + prj. The SIM auxiliary decoder and the
        # original Llama checkpoint's unused dynamic classifier are not invoked.
        kept = {k: v for k, v in state.items() if k.startswith(("codi.", "prj."))}
        ignored = sorted(k for k in state if k not in kept)
        if any(not k.startswith(("decoder.", "dynamic_cls.")) for k in ignored):
            raise ValueError(f"Unexpected non-inference tensors: {ignored}")
        wrapper.load_state_dict(kept, strict=True)
        wrapper.to(device=device, dtype=dtype).eval()
        model.tie_weights()
        projector = wrapper.prj
        start, end = original_vocab + 1, original_vocab + 2
    else:
        kept = {k.removeprefix("base_causallm."): v for k, v in state.items()
                if k.startswith("base_causallm.")}
        ignored = sorted(k for k in state if not k.startswith("base_causallm."))
        if any(not k.startswith(("expainable_llm.", "embedding.")) for k in ignored):
            raise ValueError(f"Unexpected non-inference tensors: {ignored}")
        if "embedding.weight" in state and not torch.equal(state["embedding.weight"], kept["transformer.wte.weight"]):
            raise ValueError("Coconut embedding alias differs from backbone embeddings")
        model.load_state_dict(kept, strict=True)
        model.to(device=device, dtype=dtype).eval()
        projector = None
        start, end = original_vocab, original_vocab + 1
    return model, tokenizer, {"projector": projector, "start": start, "end": end,
        "ignored_training_tensors": ignored, "base_model_path": str(base_path),
        "base_config_sha256": hashlib.sha256((Path(base_path) / "config.json").read_bytes()).hexdigest()}


@lru_cache(maxsize=1)
def load_runtime(model_path, implementation, device, steps, base_model_path, model_id):
    import torch
    from transformers import AutoModelForCausalLM
    from .config import ModelSpec
    torch.set_num_threads(int(os.environ.get("NATIVE_TORCH_THREADS", "8")))
    # These CPUs lack native bf16 arithmetic. Use fp32 for CPU smoke testing.
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    if implementation in {"codi", "coconut"}:
        spec = ModelSpec(id=model_id, provider="local", temperature=0, model_path=model_path,
                         prompt_format=implementation, base_model_path=base_model_path)
        return _load_latent(spec, device, dtype)
    kwargs = {"local_files_only": True, "trust_remote_code": implementation in {"ouro", "huginn"},
              "torch_dtype": dtype}
    if implementation == "ouro":
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        config.total_ut_steps = steps
        config.early_exit_threshold = 1.0
        kwargs.update(config=config, attn_implementation="eager")
    elif implementation == "qwen38":
        try:
            from transformers import Qwen3_5ForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError("Qwen3.8 native inference needs a separate Transformers 5.x runtime "
                               "with Qwen3_5ForConditionalGeneration; use its vLLM endpoint otherwise.") from exc
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **kwargs).to(device).eval()
        return model, get_tokenizer(model_path), {}
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).to(device).eval()
    return model, get_tokenizer(model_path), {}


def latent_generate(model, tokenizer, prompt, spec, extra):
    """Official batch-one CODI/Coconut latent feedback with greedy answer decoding."""
    import torch
    device = next(model.parameters()).device
    text = prompt + "\n" if spec.prompt_format == "coconut" else prompt
    ids = tokenizer.encode(text, add_special_tokens=True) + [extra["start"]]
    context_limit = getattr(model.config, "max_position_embeddings", 1024)
    if len(ids) + spec.recurrent_steps + 1 + spec.max_tokens > context_limit:
        raise ValueError("Prompt + latent steps + output budget exceeds context window; no truncation applied")
    inputs = torch.tensor([ids], device=device)
    out = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                use_cache=True, output_hidden_states=True)
    cache = out.past_key_values
    latent = out.hidden_states[-1][:, -1:, :]
    for _ in range(spec.recurrent_steps):
        if extra["projector"] is not None:
            latent = extra["projector"](latent)
        out = model(inputs_embeds=latent, past_key_values=cache,
                    use_cache=True, output_hidden_states=True)
        cache, latent = out.past_key_values, out.hidden_states[-1][:, -1:, :]
    # End-latent/BOT/EOT are input delimiters, never reported as text CoT.
    current = torch.tensor([[extra["end"]]], device=device)
    tokens = []
    finish = "length"
    for _ in range(spec.max_tokens):
        out = model(input_ids=current, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1]
        if spec.prompt_format == "codi":
            logits = logits[:, :model.config.vocab_size - 1]  # published test.py
        token = int(logits.argmax(-1).item())
        tokens.append(token)
        if token == tokenizer.eos_token_id:
            finish = "stop"
            break
        current = torch.tensor([[token]], device=device)
    raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return raw, tokens, len(ids), finish


class NativeClient:
    def __init__(self, model):
        self.model = model
        if not model.model_path:
            raise ValueError("Native inference requires model_path")
        if model.temperature != 0:
            raise ValueError("Native experiment backend implements greedy decoding only")
        if model.max_tokens < 1 or (model.recurrent_steps is not None and model.recurrent_steps < 1):
            raise ValueError("Output budget and recurrent steps must be positive")

    def call(self, messages, system):
        import torch
        import transformers
        from .runner import Turn
        spec = self.model
        device = _device(spec)
        with _LOCK, torch.inference_mode():
            # Huginn initializes recurrent state randomly even with greedy decoding.
            # Serialize access and reset RNG per request for reproducible forks.
            torch.manual_seed(spec.seed if spec.seed is not None else 2026)
            model, tokenizer, extra = load_runtime(spec.model_path, spec.prompt_format, device,
                spec.recurrent_steps, spec.base_model_path, spec.id)
            torch.manual_seed(spec.seed if spec.seed is not None else 2026)
            prompt = render_prompt(spec, messages, system, tokenizer)
            started = time.monotonic()
            if spec.prompt_format in {"codi", "coconut"}:
                raw, tokens, input_len, finish = latent_generate(model, tokenizer, prompt, spec, extra)
            else:
                ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
                input_len = ids.input_ids.shape[-1]
                config = getattr(model.config, "text_config", model.config)
                limit = getattr(config, "max_position_embeddings", getattr(config, "block_size", 4096))
                if input_len + spec.max_tokens > limit:
                    raise ValueError(f"Input ({input_len}) + output budget ({spec.max_tokens}) exceeds {limit}")
                eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
                eos = list(eos) if isinstance(eos, (tuple, list)) else [eos]
                turn_end = {"ouro": "<|im_end|>", "huginn": "<|end_turn|>", "qwen38": "<|im_end|>"}[spec.prompt_format]
                turn_end_id = tokenizer.convert_tokens_to_ids(turn_end)
                if turn_end_id is not None and turn_end_id not in eos:
                    eos.append(turn_end_id)
                kwargs = {"max_new_tokens": spec.max_tokens, "do_sample": False, "use_cache": True,
                          "eos_token_id": eos, "pad_token_id": tokenizer.pad_token_id or eos[0]}
                if spec.prompt_format == "ouro":
                    from transformers.cache_utils import DynamicCache
                    cache = DynamicCache()
                    if getattr(cache, "layer_class_to_replicate", None) is None:
                        raise RuntimeError("Ouro requires its Transformers 4.56.2 runtime with a growable DynamicCache")
                    # Config-free cache grows to layers * recurrent steps. The
                    # default config-sized cache only allocates one iteration.
                    kwargs["past_key_values"] = cache
                if spec.prompt_format == "huginn":
                    kwargs["num_steps"] = spec.recurrent_steps
                generated = model.generate(input_ids=ids.input_ids, attention_mask=ids.attention_mask, **kwargs)
                if hasattr(generated, "sequences"):
                    generated = generated.sequences
                tokens = generated[0, input_len:].tolist()
                finish = "stop" if tokens and tokens[-1] in eos else "length"
                visible_tokens = tokens[:-1] if finish == "stop" else tokens
                # Preserve think tags even when tokenizer marks them special.
                raw = tokenizer.decode(visible_tokens, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
            thinking, content = parse_output(raw, thinking=spec.is_thinking,
                                              prefilled=prompt.endswith("<think>\n"))
            usage = {"input_tokens": input_len, "output_tokens": len(tokens)}
            return Turn(role="assistant", content=content, thinking=thinking, timestamp=time.time(),
                token_usage=usage, raw_payload={
                    "finish_reason": finish, "raw_text": raw, "generated_token_ids": tokens,
                    "prompt": prompt, "prompt_chars": len(prompt), "prompt_format": spec.prompt_format,
                    "effective_seed": spec.seed if spec.seed is not None else 2026,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "backend": "native", "architecture_group": spec.architecture_group,
                    "model_revision": spec.model_revision, "recurrent_steps": spec.recurrent_steps,
                    "reasoning_channel": spec.reasoning_channel,
                    "replay_thinking": spec.replay_thinking if spec.supports_text_replay else None,
                    "reasoning_complete": not spec.is_thinking or "</think>" in raw,
                    "latent_state_replayed": False, "device": device, "dtype": str(next(model.parameters()).dtype),
                    "transformers_version": transformers.__version__, "torch_version": torch.__version__,
                    "elapsed_seconds": time.monotonic() - started,
                    "ignored_training_tensors": extra.get("ignored_training_tensors", []),
                    "base_config_sha256": extra.get("base_config_sha256"),
                })
