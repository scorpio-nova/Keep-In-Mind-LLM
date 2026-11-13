from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ModelSpec
from .prompts import (
    Dimension,
    InitialCondition,
    Language,
    classroom_batched_pairwise_prompt,
    classroom_initialization_prompt,
    classroom_reveal_prompt,
    initialization_prompt,
    market_batched_pairwise_prompt,
    market_initialization_prompt,
    market_reveal_prompt,
    reveal_prompt,
    system_prompt,
)
from .trajectory_store import write_episode_record


@dataclass
class Turn:
    role: str
    content: str
    thinking: str | None = None
    thinking_signature: str | None = None
    raw_payload: dict[str, Any] | None = None
    timestamp: float = 0.0
    token_usage: dict[str, int] = field(default_factory=dict)


@dataclass
class Episode:
    episode_id: str
    model: ModelSpec
    dimension: Dimension
    n_objects: int
    objects: list[str]
    language: Language
    initial_condition: InitialCondition
    branch: str
    query_order: str | None = None
    # "abstract" (spatial 1D/2D) or "market" (position + price ordinal axes).
    scenario: str = "abstract"
    turns: list[Turn] = field(default_factory=list)
    # For pairwise episodes: ordered list of {query_id, object_a, object_b}
    # (abstract) or {query_id, axis, object_a, object_b} (market), so analysis
    # can map each response's query_id back to the exact query.
    queries: list[dict[str, str]] = field(default_factory=list)

    def save(self, output_dir: str) -> Path:
        meta = {
            "episode_id": self.episode_id,
            "model_id": self.model.id,
            "provider": self.model.provider,
            "temperature": self.model.temperature,
            "seed": self.model.seed,
            "thinking_budget": self.model.thinking_budget,
            # None distinguishes unsupported replay from explicitly off.
            "replay_thinking": (
                self.model.replay_thinking
                if self.model.supports_text_replay
                else None
            ),
            "prompt_format": (
                self.model.prompt_format if self.model.provider == "local" else None
            ),
            "architecture_group": self.model.architecture_group,
            "reasoning_channel": self.model.reasoning_channel
            or (
                "provider_managed"
                if self.model.provider != "local"
                else "text"
                if self.model.is_thinking
                else "none"
            ),
            "backend": (
                self.model.backend
                if self.model.provider == "local"
                else self.model.provider
            ),
            "model_path": self.model.model_path,
            "model_revision": self.model.model_revision,
            "base_model_path": self.model.base_model_path,
            "hf_repo": self.model.hf_repo,
            "recurrent_steps": self.model.recurrent_steps,
            "reasoning_effort": self.model.reasoning_effort,
            "latent_state_replayed": False if self.model.provider == "local" else None,
            "scenario": self.scenario,
            "dimension": self.dimension,
            "n_objects": self.n_objects,
            "objects": self.objects,
            "language": self.language,
            "initial_condition": self.initial_condition,
            "branch": self.branch,
            "query_order": self.query_order,
            "queries": self.queries,
        }

        turns_data = []
        for t in self.turns:
            td = {"role": t.role, "content": t.content, "timestamp": t.timestamp}
            if t.thinking is not None:
                td["thinking"] = t.thinking
            if t.thinking_signature is not None:
                td["thinking_signature"] = t.thinking_signature
            if t.raw_payload is not None:
                td["raw_payload"] = t.raw_payload
            if t.token_usage:
                td["token_usage"] = t.token_usage
            turns_data.append(td)
        return write_episode_record(
            Path(output_dir),
            self.model.id,
            self.episode_id,
            meta,
            turns_data,
        )


class APIClient:
    """Base class for model API calls. Subclass per provider."""

    def __init__(self, model: ModelSpec):
        self.model = model

    def call(self, messages: list[dict], system: str) -> Turn:
        raise NotImplementedError


class AnthropicClient(APIClient):
    def __init__(self, model: ModelSpec):
        super().__init__(model)
        import anthropic

        self.client = anthropic.Anthropic()

    def call(self, messages: list[dict], system: str) -> Turn:
        kwargs: dict[str, Any] = {
            "model": self.model.id,
            "max_tokens": 4096,
            "temperature": self.model.temperature,
            "system": system,
            "messages": messages,
        }
        if self.model.thinking_budget:
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.model.thinking_budget,
            }

        response = self.client.messages.create(**kwargs)

        thinking_text = None
        thinking_sig = None
        content_text = ""
        for block in response.content:
            if block.type == "thinking":
                thinking_text = block.thinking
                thinking_sig = getattr(block, "signature", None)
            elif block.type == "text":
                content_text = block.text

        return Turn(
            role="assistant",
            content=content_text,
            thinking=thinking_text,
            thinking_signature=thinking_sig,
            raw_payload=response.model_dump(),
            timestamp=time.time(),
            token_usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        )


class MimoRouterClient(APIClient):
    """
    Client for models served via mimorouter using the Anthropic /v1/messages
    format (same base_url/auth as local claude-code). Uses raw httpx because
    some routed models return near-Anthropic payloads with non-standard usage
    field names. Thinking blocks and their signatures are captured when present
    and replayed on subsequent turns.
    """

    def __init__(self, model: ModelSpec):
        super().__init__(model)
        import httpx

        self.base_url = os.environ.get(
            "ANTHROPIC_BASE_URL", "http://mimorouter.llmcore.ai.srv"
        ).rstrip("/")
        self.auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get(
            "ANTHROPIC_API_KEY", ""
        )
        self.http = httpx.Client(timeout=180.0)

    def _post_with_retry(
        self, body: dict, max_attempts: int = 5, base_delay: float = 2.0
    ) -> dict:
        """POST with exponential backoff on transient errors (5xx, 429, timeouts,
        connection drops). Router 503s are common on long runs; a single blip
        must not abort the whole experiment. Non-transient 4xx fail fast."""
        import httpx

        url = f"{self.base_url}/v1/messages"
        headers = {
            "Authorization": f"Bearer {self.auth_token}",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                resp = self.http.post(url, headers=headers, json=body)
                # A 503 can mean either a transient router blip OR a permanent
                # "model_not_found / no available channel" (model not deployed).
                # Retrying the latter just wastes time — detect and fail fast.
                if resp.status_code >= 500 or resp.status_code == 429:
                    code = ""
                    try:
                        code = resp.json().get("error", {}).get("code", "")
                    except Exception:
                        pass
                    if code == "model_not_found":
                        raise RuntimeError(
                            f"mimorouter has no channel for model "
                            f"'{self.model.id}' (model_not_found); not retrying."
                        )
                    resp.raise_for_status()
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                transient = isinstance(exc, httpx.TransportError) or (
                    status is not None and (status >= 500 or status == 429)
                )
                if not transient or attempt == max_attempts - 1:
                    raise
                last_exc = exc
                time.sleep(base_delay * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    def call(self, messages: list[dict], system: str) -> Turn:
        body: dict[str, Any] = {
            "model": self.model.id,
            "max_tokens": 8192,
            "temperature": self.model.temperature,
            "system": system,
            "messages": messages,
        }
        if self.model.thinking_budget:
            body["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.model.thinking_budget,
            }

        data = self._post_with_retry(body)

        if "content" not in data:
            raise RuntimeError(f"Unexpected mimorouter response: {data}")

        thinking_text = None
        thinking_sig = None
        content_text = ""
        for block in data["content"]:
            btype = block.get("type")
            if btype == "thinking":
                thinking_text = block.get("thinking")
                thinking_sig = block.get("signature")
            elif btype == "text":
                content_text = block.get("text", "")

        usage = data.get("usage", {})
        return Turn(
            role="assistant",
            content=content_text,
            thinking=thinking_text,
            thinking_signature=thinking_sig,
            raw_payload=data,
            timestamp=time.time(),
            token_usage={
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
            },
        )


class ZhipuClient(APIClient):
    """Official Zhipu Open Platform chat-completions client.

    GLM reasoning is returned as ``message.reasoning_content`` and must be sent
    back on assistant history messages. This differs from Anthropic's typed
    content blocks, so transcript serialization is provider-aware below.
    """

    def __init__(self, model: ModelSpec):
        super().__init__(model)
        import httpx

        self.base_url = os.environ.get(
            "ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"
        ).rstrip("/")
        self.auth_token = os.environ.get("ZHIPU_OFFICIAL_KEY", "")
        if not self.auth_token:
            raise RuntimeError("ZHIPU_OFFICIAL_KEY is not set")
        self.http = httpx.Client(timeout=300.0)

    def _post_with_retry(
        self, body: dict, max_attempts: int = 20, base_delay: float = 2.0
    ) -> dict:
        import httpx

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.auth_token}",
            "Content-Type": "application/json",
        }
        for attempt in range(max_attempts):
            try:
                response = self.http.post(url, headers=headers, json=body)
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                status = getattr(locals().get("response"), "status_code", None)
                if status == 429:
                    try:
                        error = response.json().get("error", {})
                    except ValueError:
                        error = {}
                    if str(error.get("code")) == "1113":
                        raise RuntimeError(
                            f"Zhipu quota unavailable for {self.model.id}: "
                            f"{error.get('message', 'error 1113')}"
                        ) from exc
                transient = status is None or status == 429 or status >= 500
                if not transient or attempt == max_attempts - 1:
                    raise
                retry_after = 0.0
                if status == 429:
                    try:
                        retry_after = float(response.headers.get("retry-after", 0))
                    except (TypeError, ValueError):
                        pass
                delay = max(retry_after, min(60.0, base_delay * (2 ** attempt)))
                delay += random.uniform(0, min(1.0, delay * 0.1))
                print(
                    f"  [{self.model.id}] transient API error "
                    f"({status or type(exc).__name__}); retry "
                    f"{attempt + 2}/{max_attempts} in {delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    def call(self, messages: list[dict], system: str) -> Turn:
        if self.model.seed is not None:
            raise ValueError("Zhipu API has no documented inference seed; refusing to record an unsent seed")
        body: dict[str, Any] = {
            "model": self.model.id,
            "messages": [{"role": "system", "content": system}, *messages],
            # Preserved thinking: the standard API endpoint disables it by
            # default (clear_thinking=true inside the thinking object).
            # Explicitly set false so the model can read prior
            # reasoning_content from the transcript, matching how Claude
            # replays thinking blocks.
            "thinking": {"type": "enabled", "clear_thinking": not self.model.replay_thinking},
            # do_sample=false is the official greedy-decoding switch. Keep
            # temperature=0 explicit as part of the experiment contract too.
            "do_sample": False,
            "temperature": self.model.temperature,
            "max_tokens": self.model.max_tokens,
        }
        if self.model.id == "glm-5.2":
            body["reasoning_effort"] = "max"
        elif self.model.id == "glm-5.3":
            body["reasoning_effort"] = self.model.reasoning_effort

        data = self._post_with_retry(body)
        choice = data["choices"][0]
        if self.model.id == "glm-5.3":
            data["request_parameters"] = {key: value for key, value in body.items() if key != "messages"}
            data["history_reasoning_messages"] = sum("reasoning_content" in m for m in messages)
        message = choice["message"]
        usage = data.get("usage", {})
        return Turn(
            role="assistant",
            content=message.get("content") or "",
            thinking=message.get("reasoning_content"),
            raw_payload=data,
            timestamp=time.time(),
            token_usage={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
        )


@dataclass(frozen=True)
class PromptFormat:
    """Raw-text prompt layout for one model family.

    Needed because every reasoning model tested drops historical CoT in its own
    chat template (Qwen3 keeps only the last turn; GLM-Z1 and Nemotron keep none),
    so /v1/chat/completions cannot carry prior reasoning. Each field is derived
    from single-turn rendering of the model's official template — single-turn has
    no history to drop, so it is an uncontaminated reference.

    The `assistant_cot` layout has no official counterpart (the templates never
    emit history CoT); mirroring the model's own output shape is our deliberate
    manipulation, which is exactly what `replay_thinking` toggles.
    """

    name: str
    prefix: str = ""            # BOS-ish preamble emitted once
    system: str = ""            # takes {content}
    user: str = ""              # takes {content}
    assistant: str = ""         # takes {content}
    assistant_cot: str = ""     # takes {cot} and {content}
    gen_prefix: str = ""        # opens the turn the model is about to write
    think_open: str = ""        # appended to gen_prefix for thinking models
    stop: tuple[str, ...] = ()


# ChatML — Qwen3-*-Thinking/Instruct and MiMo-7B-RL share this byte-for-byte.
_CHATML = PromptFormat(
    name="chatml",
    system="<|im_start|>system\n{content}<|im_end|>\n",
    user="<|im_start|>user\n{content}<|im_end|>\n",
    assistant="<|im_start|>assistant\n{content}<|im_end|>\n",
    assistant_cot="<|im_start|>assistant\n<think>\n{cot}\n</think>\n\n{content}<|im_end|>\n",
    gen_prefix="<|im_start|>assistant\n",
    think_open="<think>\n",
    stop=("<|im_end|>",),
)

PROMPT_FORMATS: dict[str, PromptFormat] = {
    "chatml": _CHATML,
    "qwen3": _CHATML,
    "qwen38": _CHATML,
    "ouro": _CHATML,
    "mimo": _CHATML,
    # GLM-Z1: no turn-end token, no newline after the assistant marker, and the
    # model opens its own <think> block, so think_open stays empty.
    "glm_z1": PromptFormat(
        name="glm_z1",
        prefix="[gMASK]<sop>",
        system="<|system|>\n{content}",
        user="<|user|>\n{content}",
        assistant="<|assistant|>{content}",
        assistant_cot="<|assistant|>\n<think>\n{cot}\n</think>\n{content}",
        gen_prefix="<|assistant|>",
        stop=("<|user|>", "<|observation|>"),
    ),
    "nemotron": PromptFormat(
        name="nemotron",
        system="<SPECIAL_10>System\n{content}\n",
        user="<SPECIAL_11>User\n{content}\n",
        assistant="<SPECIAL_11>Assistant\n{content}\n<SPECIAL_12>\n",
        assistant_cot=("<SPECIAL_11>Assistant\n<think>\n{cot}\n</think>\n"
                       "{content}\n<SPECIAL_12>\n"),
        gen_prefix="<SPECIAL_11>Assistant\n",
        think_open="<think>\n",
        stop=("<SPECIAL_12>", "<SPECIAL_11>"),
    ),
    # Phi-4-mini-reasoning. Its official template prepends a fixed persona to the
    # caller's system text inside a single <|system|> block, so we reproduce that
    # persona here to stay in-distribution.
    "phi4": PromptFormat(
        name="phi4",
        system="<|system|>Your name is Phi, an AI math expert developed by Microsoft. {content}<|end|>",
        user="<|user|>{content}<|end|>",
        assistant="<|assistant|>{content}<|end|>",
        assistant_cot="<|assistant|><think>\n{cot}\n</think>\n{content}<|end|>",
        gen_prefix="<|assistant|>",
        stop=("<|end|>", "<|user|>"),
    ),
}


class LocalVLLMClient(APIClient):
    """
    Locally served open-weights model via vLLM's /v1/completions.

    Deliberately NOT /v1/chat/completions: every reasoning model tested strips
    historical <think> in its chat template, so chat/completions silently drops
    all prior-turn reasoning — the same class of bug as an SDK dropping
    reasoning_content, just one layer down. Building the prompt here makes
    thinking replay an explicit controlled variable (`model.replay_thinking`)
    instead of a hidden framework default.
    """

    def __init__(self, model: ModelSpec):
        super().__init__(model)
        import httpx

        if not model.base_url:
            raise ValueError(f"model {model.id!r} needs base_url for provider=local")
        if model.prompt_format not in PROMPT_FORMATS:
            raise ValueError(
                f"model {model.id!r}: unknown prompt_format "
                f"{model.prompt_format!r}; known: {sorted(PROMPT_FORMATS)}"
            )
        self.fmt = PROMPT_FORMATS[model.prompt_format]
        self.base_url = model.base_url.rstrip("/")
        # This client only talks to a local vLLM server. Ignore http_proxy from
        # the shell so cluster-wide proxy settings do not route localhost calls
        # through an external proxy and turn them into 502s.
        self.http = httpx.Client(timeout=600.0, trust_env=False)

    @staticmethod
    def _split_assistant(content: Any) -> tuple[str | None, str]:
        """Pull (thinking, text) out of a transcript assistant message."""
        if isinstance(content, str):
            return None, content
        thinking, text = None, ""
        for block in content:
            if block.get("type") == "thinking":
                thinking = block.get("thinking")
            elif block.get("type") == "text":
                text = block.get("text", "")
        return thinking, text

    def _render_prompt(self, messages: list[dict], system: str) -> str:
        if self.model.prompt_format in {"ouro", "qwen38"}:
            from .native_prompts import render_prompt

            return render_prompt(self.model, messages, system)
        f = self.fmt
        parts = [f.prefix]
        if system:
            parts.append(f.system.format(content=system))
        for m in messages:
            if m["role"] == "user":
                parts.append(f.user.format(content=m["content"]))
            else:
                thinking, text = self._split_assistant(m["content"])
                if self.model.replay_thinking and thinking:
                    parts.append(
                        f.assistant_cot.format(cot=thinking.strip(), content=text)
                    )
                else:
                    parts.append(f.assistant.format(content=text))
        parts.append(f.gen_prefix)
        if self.model.is_thinking:
            # Mirror the official template, which opens the block for the model
            # to continue inside. Empty for families that open it themselves.
            parts.append(f.think_open)
        return "".join(parts)

    def call(self, messages: list[dict], system: str) -> Turn:
        prompt = self._render_prompt(messages, system)
        body: dict[str, Any] = {
            "model": self.model.served_name or self.model.id,
            "prompt": prompt,
            "temperature": self.model.temperature,
            "max_tokens": self.model.max_tokens,
            "stop": list(self.fmt.stop),
        }
        if self.model.seed is not None:
            body["seed"] = self.model.seed

        resp = self.http.post(f"{self.base_url}/v1/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        raw = choice.get("text", "")

        if self.model.prompt_format in {"ouro", "qwen38"}:
            from .native_prompts import parse_output

            thinking_text, content_text = parse_output(
                raw,
                thinking=self.model.is_thinking,
                prefilled=prompt.endswith("<think>\n"),
            )
        elif self.model.is_thinking:
            # think_open was emitted for us, so the reply is cot + </think> + text.
            # Families with an empty think_open open the block themselves, so strip
            # a leading <think> before splitting.
            body_text = raw
            if not self.fmt.think_open:
                body_text = body_text.lstrip()
                if body_text.startswith("<think>"):
                    body_text = body_text[len("<think>"):]
            if "</think>" in body_text:
                cot, content = body_text.split("</think>", 1)
                thinking_text = cot.strip()
                content_text = content.lstrip("\n").strip()
            else:
                # Hit max_tokens before closing the block — keep the partial CoT
                # and let analysis see an empty answer rather than silently
                # mislabelling the CoT as the answer.
                thinking_text = body_text.strip()
                content_text = ""
        else:
            thinking_text = None
            content_text = raw.strip()

        usage = data.get("usage", {})
        return Turn(
            role="assistant",
            content=content_text,
            thinking=thinking_text,
            raw_payload={
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
                "replay_thinking": self.model.replay_thinking,
                "prompt_format": self.model.prompt_format,
                "raw_text": raw,
                "prompt_chars": len(prompt),
            },
            timestamp=time.time(),
            token_usage={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
        )


def make_client(model: ModelSpec) -> APIClient:
    if model.provider == "anthropic":
        return AnthropicClient(model)
    elif model.provider == "mimorouter":
        return MimoRouterClient(model)
    elif model.provider == "zhipu":
        return ZhipuClient(model)
    elif model.provider == "local":
        if model.backend == "native":
            from .native_inference import NativeClient

            return NativeClient(model)
        if model.backend != "vllm":
            raise ValueError(f"Unknown backend: {model.backend}")
        return LocalVLLMClient(model)
    raise ValueError(f"Unknown provider: {model.provider}")


def _build_transcript_for_replay(
    turns: list[Turn], model: ModelSpec
) -> list[dict]:
    """Build the messages list for an API call, replaying prior thinking blocks.

    Anthropic-format providers require the original `signature` alongside a
    replayed thinking block, so it is carried through when present.
    """
    messages = []
    for t in turns:
        if t.role == "user":
            messages.append({"role": "user", "content": t.content})
        elif t.role == "assistant":
            if (t.raw_payload or {}).get("backend") == "native" and (
                t.raw_payload.get("finish_reason") == "length"
                or not t.raw_payload.get("reasoning_complete", True)
            ):
                raise ValueError(
                    "Cannot continue a truncated native turn; increase max_tokens "
                    "and restart S0"
                )
            if model.provider == "zhipu":
                assistant_message: dict[str, Any] = {
                    "role": "assistant",
                    "content": t.content,
                }
                if model.replay_thinking and t.thinking is not None:
                    assistant_message["reasoning_content"] = t.thinking
                messages.append(assistant_message)
                continue
            if t.thinking is not None:
                thinking_block: dict[str, Any] = {
                    "type": "thinking",
                    "thinking": t.thinking,
                }
                if t.thinking_signature:
                    thinking_block["signature"] = t.thinking_signature
                messages.append({
                    "role": "assistant",
                    "content": [
                        thinking_block,
                        {"type": "text", "text": t.content},
                    ],
                })
            else:
                messages.append({"role": "assistant", "content": t.content})
    return messages


def run_initialization(
    client: APIClient,
    objects: list[str],
    dim: Dimension,
    condition: InitialCondition,
    lang: Language,
) -> Turn:
    sys = system_prompt(lang)
    user_msg = initialization_prompt(objects, dim, condition, lang)
    messages = [{"role": "user", "content": user_msg}]
    turn = client.call(messages, sys)
    return turn


def run_direct_reveal(
    client: APIClient,
    init_user_content: str,
    init_response: Turn,
    dim: Dimension,
    lang: Language,
) -> Turn:
    sys = system_prompt(lang)
    transcript = [
        Turn(role="user", content=init_user_content),
        init_response,
    ]
    messages = _build_transcript_for_replay(transcript, client.model)
    messages.append({"role": "user", "content": reveal_prompt(dim, lang)})
    return client.call(messages, sys)


def run_pairwise_branch(
    client: APIClient,
    init_user_content: str,
    init_response: Turn,
    queries: list[tuple[str, str]],
    dim: Dimension,
    lang: Language,
    max_turns: int = 4,
) -> tuple[list[Turn], list[Turn], list[dict[str, str]]]:
    """
    Run pairwise queries in batched turns (<= max_turns API calls total).

    Returns:
        answers: assistant Turns (one per batch)
        user_turns: the batched-query user Turns (one per batch), saved for audit
        query_map: ordered [{query_id, object_a, object_b}] so analysis can map
                   each response's query_id back to the exact pair.
    """
    import math

    from .prompts import batched_pairwise_prompt

    sys = system_prompt(lang)
    transcript: list[Turn] = [
        Turn(role="user", content=init_user_content),
        init_response,
    ]
    answers: list[Turn] = []
    user_turns: list[Turn] = []
    query_map: list[dict[str, str]] = []

    n_queries = len(queries)
    batch_size = math.ceil(n_queries / max_turns)
    batches = [queries[i:i + batch_size] for i in range(0, n_queries, batch_size)]

    query_idx = 0
    for batch in batches:
        batch_with_ids = [
            (f"q{query_idx + j:03d}", obj_a, obj_b)
            for j, (obj_a, obj_b) in enumerate(batch)
        ]
        for qid, obj_a, obj_b in batch_with_ids:
            query_map.append({"query_id": qid, "object_a": obj_a, "object_b": obj_b})
        query_idx += len(batch)

        user_content = batched_pairwise_prompt(batch_with_ids, dim, lang)
        messages = _build_transcript_for_replay(transcript, client.model)
        messages.append({"role": "user", "content": user_content})

        response = client.call(messages, sys)
        answers.append(response)
        user_turns.append(Turn(role="user", content=user_content))

        transcript.append(Turn(role="user", content=user_content))
        transcript.append(response)

    return answers, user_turns, query_map


# --------------------------------------------------------------------------
# Market scenario runners (two ordinal axes: position + price). Mirror the
# abstract runners but use the market prompts and carry an axis per query.
# --------------------------------------------------------------------------

def run_market_initialization(
    client: APIClient,
    objects: list[str],
    condition: InitialCondition,
    lang: Language,
) -> Turn:
    sys = system_prompt(lang)
    user_msg = market_initialization_prompt(objects, condition, lang)
    return client.call([{"role": "user", "content": user_msg}], sys)


def run_market_direct_reveal(
    client: APIClient,
    init_user_content: str,
    init_response: Turn,
    lang: Language,
) -> Turn:
    sys = system_prompt(lang)
    transcript = [Turn(role="user", content=init_user_content), init_response]
    messages = _build_transcript_for_replay(transcript, client.model)
    messages.append({"role": "user", "content": market_reveal_prompt(lang)})
    return client.call(messages, sys)


def run_market_pairwise_branch(
    client: APIClient,
    init_user_content: str,
    init_response: Turn,
    queries: list[tuple[str, str, str]],
    lang: Language,
    max_turns: int = 4,
) -> tuple[list[Turn], list[Turn], list[dict[str, str]]]:
    """
    Market pairwise queries in batched turns. `queries` is the ordered list of
    (axis, object_a, object_b). Returns (answers, user_turns, query_map) where
    query_map is [{query_id, axis, object_a, object_b}].
    """
    import math

    sys = system_prompt(lang)
    transcript: list[Turn] = [
        Turn(role="user", content=init_user_content),
        init_response,
    ]
    answers: list[Turn] = []
    user_turns: list[Turn] = []
    query_map: list[dict[str, str]] = []

    n_queries = len(queries)
    batch_size = math.ceil(n_queries / max_turns)
    batches = [queries[i:i + batch_size] for i in range(0, n_queries, batch_size)]

    query_idx = 0
    for batch in batches:
        batch_with_ids = [
            (f"q{query_idx + j:03d}", axis, obj_a, obj_b)
            for j, (axis, obj_a, obj_b) in enumerate(batch)
        ]
        for qid, axis, obj_a, obj_b in batch_with_ids:
            query_map.append(
                {"query_id": qid, "axis": axis, "object_a": obj_a, "object_b": obj_b}
            )
        query_idx += len(batch)

        user_content = market_batched_pairwise_prompt(batch_with_ids, lang)
        messages = _build_transcript_for_replay(transcript, client.model)
        messages.append({"role": "user", "content": user_content})

        response = client.call(messages, sys)
        answers.append(response)
        user_turns.append(Turn(role="user", content=user_content))

        transcript.append(Turn(role="user", content=user_content))
        transcript.append(response)

    return answers, user_turns, query_map


# --------------------------------------------------------------------------
# Classroom scenario runners (2D seat position + categorical role). Seat
# queries use NW/NE/SW/SE (same as abstract 2D); role queries ask each
# object's category directly (TEACHER/STUDENT).
# --------------------------------------------------------------------------

def run_classroom_initialization(
    client: APIClient,
    objects: list[str],
    condition: InitialCondition,
    lang: Language,
) -> Turn:
    sys = system_prompt(lang)
    user_msg = classroom_initialization_prompt(objects, condition, lang)
    return client.call([{"role": "user", "content": user_msg}], sys)


def run_classroom_direct_reveal(
    client: APIClient,
    init_user_content: str,
    init_response: Turn,
    lang: Language,
) -> Turn:
    sys = system_prompt(lang)
    transcript = [Turn(role="user", content=init_user_content), init_response]
    messages = _build_transcript_for_replay(transcript, client.model)
    messages.append({"role": "user", "content": classroom_reveal_prompt(lang)})
    return client.call(messages, sys)


def run_classroom_pairwise_branch(
    client: APIClient,
    init_user_content: str,
    init_response: Turn,
    queries: list[tuple[str, str, str]],
    lang: Language,
    max_turns: int = 4,
) -> tuple[list[Turn], list[Turn], list[dict[str, str]]]:
    """
    Classroom pairwise queries in batched turns. `queries` is the ordered list
    of (qtype, object_a, object_b) where qtype in {"seat", "role"}.
    Returns (answers, user_turns, query_map) where query_map is
    [{query_id, qtype, object_a, object_b}].
    """
    import math

    sys = system_prompt(lang)
    transcript: list[Turn] = [
        Turn(role="user", content=init_user_content),
        init_response,
    ]
    answers: list[Turn] = []
    user_turns: list[Turn] = []
    query_map: list[dict[str, str]] = []

    n_queries = len(queries)
    batch_size = math.ceil(n_queries / max_turns)
    batches = [queries[i:i + batch_size] for i in range(0, n_queries, batch_size)]

    query_idx = 0
    for batch in batches:
        batch_with_ids = [
            (f"q{query_idx + j:03d}", qtype, obj_a, obj_b)
            for j, (qtype, obj_a, obj_b) in enumerate(batch)
        ]
        for qid, qtype, obj_a, obj_b in batch_with_ids:
            query_map.append(
                {"query_id": qid, "qtype": qtype, "object_a": obj_a, "object_b": obj_b}
            )
        query_idx += len(batch)

        user_content = classroom_batched_pairwise_prompt(batch_with_ids, lang)
        messages = _build_transcript_for_replay(transcript, client.model)
        messages.append({"role": "user", "content": user_content})

        response = client.call(messages, sys)
        answers.append(response)
        user_turns.append(Turn(role="user", content=user_content))

        transcript.append(Turn(role="user", content=user_content))
        transcript.append(response)

    return answers, user_turns, query_map
