"""Prompt and output handling shared by native inference and raw completions."""
from functools import lru_cache
from .config import ModelSpec


def split_message(content):
    if isinstance(content, str):
        return None, content
    thinking = [b.get("thinking", "") for b in content if b.get("type") == "thinking"]
    text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
    return "".join(thinking) if thinking else None, text


@lru_cache(maxsize=16)
def get_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def render_prompt(model: ModelSpec, messages, system, tokenizer=None):
    if model.prompt_format in {"codi", "coconut"}:
        # These checkpoints were trained on plain questions, not chat templates.
        # Multi-turn experiments use an explicit, documented text serialization.
        if not system and len(messages) == 1 and messages[0]["role"] == "user":
            return messages[0]["content"].strip()
        parts = [f"System: {system.strip()}"] if system else []
        for msg in messages:
            _, content = split_message(msg["content"])
            parts.append(f"{msg['role'].capitalize()}: {content.strip()}")
        return "\n\n".join(parts) + "\n\nAssistant:"
    tokenizer = tokenizer or get_tokenizer(model.model_path)
    packed = [{"role": "system", "content": system}] if system else []
    for msg in messages:
        role = msg["role"]
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported role: {role}")
        cot, content = split_message(msg["content"])
        item = {"role": role, "content": content}
        if role == "assistant" and model.supports_text_replay and model.replay_thinking:
            if model.prompt_format == "qwen38":
                item["reasoning_content"] = cot or ""
            elif cot is not None:
                item["content"] = "<think>" + cot + "</think>" + content
        packed.append(item)
    kwargs = {"enable_thinking": model.is_thinking}
    if model.prompt_format == "qwen38":
        kwargs.update(preserve_thinking=model.replay_thinking,
                      reasoning_effort=model.reasoning_effort)
    return tokenizer.apply_chat_template(packed, tokenize=False,
                                         add_generation_prompt=True, **kwargs)


def parse_output(raw, *, thinking, prefilled=False):
    """Keep exact whitespace for replay. Never label truncated CoT as an answer."""
    if not thinking:
        return None, raw
    full = "<think>\n" + raw if prefilled else raw
    if not full.lstrip().startswith("<think>"):
        # A thinking-capable model may answer directly when no opener is forced.
        return None, raw
    body = full.lstrip()[len("<think>"):]
    if "</think>" not in body:
        return body, ""
    return tuple(body.split("</think>", 1))
